from __future__ import annotations

import io
import wave
from types import SimpleNamespace

import pytest
import torch
from fastapi.testclient import TestClient

from irodori_openai_tts import app as main
from irodori_openai_tts import runtime as runtime_module
from irodori_openai_tts.config import Settings
from irodori_openai_tts.runtime import RuntimeManager


class FakeFastInt8Engine:
    def __init__(
        self,
        *,
        sample_rate: int = 24000,
        allow: bool = True,
        disconnect_on_step: bool = False,
    ) -> None:
        self.sample_rate = sample_rate
        self.allow = allow
        self.disconnect_on_step = disconnect_on_step
        self.watermarker = SimpleNamespace(ready=True)
        self.calls: list[tuple[str, object]] = []
        self.predicted_texts: list[str] = []

    def can_handle_request(self, _req) -> bool:
        return self.allow

    def predict_seconds(self, req, *, log_fn=None) -> float:
        del log_fn
        self.predicted_texts.append(req.text)
        return 1.25

    def synthesize_audio_gpu(self, text: str, req, *, step_callback=None):
        self.calls.append((text, req))
        if step_callback is not None:
            step_callback(0, 40)
            if self.disconnect_on_step:
                raise main._ClientDisconnectedError()
            step_callback(40, 40)
        wav = torch.full((1, max(1, len(text)) * 10), 0.25, dtype=torch.float32)
        return wav, 777, self.sample_rate


class FakeFastRuntimeManager:
    def __init__(self, runtime, engine_mode: str = "fast_int8_rf") -> None:
        self.runtime = runtime
        self.checkpoint_path = "/tmp/model.safetensors"
        self.is_loaded = True
        self.is_loading = False
        self.engine_mode = engine_mode

    def get(self):
        return self.runtime


def test_fast_int8_settings_defaults_and_env(monkeypatch):
    for key in (
        "IRODORI_FAST_INT8_ENGINE",
        "IRODORI_FIXED_LORA_ADAPTER",
        "IRODORI_FIXED_VOICE_CAPTION",
        "IRODORI_FIXED_STYLE_CAPTION",
        "IRODORI_OUTPUT_SAMPLE_RATE",
    ):
        monkeypatch.delenv(key, raising=False)

    defaults = Settings(_env_file=None)
    assert defaults.fast_int8_engine is False
    assert defaults.fixed_lora_adapter is None
    assert defaults.fixed_voice_caption is None
    assert defaults.fixed_style_caption is None
    assert defaults.output_sample_rate is None

    monkeypatch.setenv("IRODORI_FAST_INT8_ENGINE", "true")
    monkeypatch.setenv("IRODORI_FIXED_LORA_ADAPTER", "/tmp/adapter")
    monkeypatch.setenv("IRODORI_FIXED_VOICE_CAPTION", "calm voice")
    monkeypatch.setenv("IRODORI_FIXED_STYLE_CAPTION", "gentle delivery")
    monkeypatch.setenv("IRODORI_OUTPUT_SAMPLE_RATE", "24000")

    configured = Settings(_env_file=None)
    assert configured.fast_int8_engine is True
    assert configured.fixed_lora_adapter == "/tmp/adapter"
    assert configured.fixed_voice_caption == "calm voice"
    assert configured.fixed_style_caption == "gentle delivery"
    assert configured.output_sample_rate == 24000


def test_runtime_manager_loads_fast_int8_engine_when_supported(tmp_path, monkeypatch):
    checkpoint = tmp_path / "model.safetensors"
    checkpoint.write_bytes(b"test")
    settings = Settings(
        checkpoint=str(checkpoint),
        model_device="cuda:0",
        codec_device="cuda:0",
        fast_int8_engine=True,
        fixed_voice_caption="calm speaker",
        fixed_style_caption="soft pace",
        output_sample_rate=24000,
        default_cfg_guidance_mode="alternating",
        _env_file=None,
    )
    manager = RuntimeManager(settings)
    captured_kwargs: dict = {}
    sentinel = SimpleNamespace(model_device=torch.device("cpu"), codec_device=torch.device("cpu"))

    def fake_fast_engine(**kwargs):
        captured_kwargs.update(kwargs)
        return sentinel

    monkeypatch.setattr(runtime_module, "supports_fast_int8_rf", lambda _dev: True)
    monkeypatch.setattr(runtime_module, "FastInt8RFEngine", fake_fast_engine)

    loaded = manager.get()
    assert loaded is sentinel
    assert manager.engine_mode == "fast_int8_rf"
    assert captured_kwargs["voice_caption"] == "calm speaker"
    assert captured_kwargs["style_caption"] == "soft pace"
    assert captured_kwargs["output_sample_rate"] == 24000
    assert captured_kwargs["default_request"].cfg_guidance_mode == "alternating"


def test_runtime_manager_falls_back_to_standard_when_fast_engine_unsupported(tmp_path, monkeypatch):
    checkpoint = tmp_path / "model.safetensors"
    checkpoint.write_bytes(b"test")
    settings = Settings(
        checkpoint=str(checkpoint),
        model_device="cpu",
        codec_device="cpu",
        fast_int8_engine=True,
        _env_file=None,
    )
    manager = RuntimeManager(settings)
    standard = SimpleNamespace(model_device=torch.device("cpu"), codec_device=torch.device("cpu"))

    monkeypatch.setattr(runtime_module, "supports_fast_int8_rf", lambda _dev: False)
    monkeypatch.setattr(
        runtime_module.InferenceRuntime,
        "from_key",
        staticmethod(lambda _key: standard),
    )

    assert manager.get() is standard
    assert manager.engine_mode == "standard"


def test_speech_endpoint_uses_fast_int8_gpu_wav_and_pcm_paths(monkeypatch):
    engine = FakeFastInt8Engine(sample_rate=24000)
    monkeypatch.setattr(main, "runtime_manager", FakeFastRuntimeManager(engine))
    monkeypatch.setattr(main.settings, "fast_int8_engine", True)
    monkeypatch.setattr(main.settings, "fixed_voice_caption", "fixed narrator")
    monkeypatch.setattr(main.settings, "max_batch_size", 1)

    client = TestClient(main.app)

    health = client.get("/health").json()
    assert health["runtime"]["fast_int8_engine"] is True
    assert health["runtime"]["engine_mode"] == "fast_int8_rf"

    wav_resp = client.post(
        "/v1/audio/speech",
        json={"model": main.settings.model_name, "input": "こんにちは。", "response_format": "wav"},
    )
    assert wav_resp.status_code == 200
    assert wav_resp.headers["X-Irodori-Seed"] == "777"
    with wave.open(io.BytesIO(wav_resp.content), "rb") as wf:
        assert wf.getnchannels() == 1
        assert wf.getsampwidth() == 2
        assert wf.getframerate() == 24000
        assert wf.getnframes() == len("こんにちは。") * 10
    assert engine.calls[0][1].voice_caption == "fixed narrator"

    pcm_resp = client.post(
        "/v1/audio/speech",
        json={
            "model": main.settings.model_name,
            "input": "一文目です。二文目です。",
            "response_format": "pcm",
            "irodori": {"chunk_min_chars": 3},
        },
    )
    assert pcm_resp.status_code == 200
    assert pcm_resp.headers["content-type"].startswith("audio/pcm")
    assert len(pcm_resp.content) == (len("一文目です。") + len("二文目です。")) * 10 * 2

    dur_resp = client.post(
        "/v1/audio/speech/duration",
        json={"model": main.settings.model_name, "input": "長さ予測です。"},
    )
    assert dur_resp.status_code == 200
    assert dur_resp.json()["seconds"] == pytest.approx(1.25)


def test_speech_endpoint_rejects_incompatible_request_under_fast_int8_engine(monkeypatch):
    engine = FakeFastInt8Engine(allow=False)
    monkeypatch.setattr(main, "runtime_manager", FakeFastRuntimeManager(engine))
    monkeypatch.setattr(main.settings, "fast_int8_engine", True)

    resp = TestClient(main.app).post(
        "/v1/audio/speech",
        json={"model": main.settings.model_name, "input": "こんにちは。", "response_format": "wav"},
    )
    assert resp.status_code == 400
    assert "IRODORI_FAST_INT8_ENGINE" in resp.json()["error"]["message"]


def test_speech_endpoint_handles_disconnect_abort_cleanly(monkeypatch):
    engine = FakeFastInt8Engine(disconnect_on_step=True)
    monkeypatch.setattr(main, "runtime_manager", FakeFastRuntimeManager(engine))
    monkeypatch.setattr(main.settings, "fast_int8_engine", True)
    monkeypatch.setattr(main.settings, "max_batch_size", 1)

    resp = TestClient(main.app).post(
        "/v1/audio/speech",
        json={"model": main.settings.model_name, "input": "切断テスト", "response_format": "pcm"},
    )
    assert resp.status_code == 499
