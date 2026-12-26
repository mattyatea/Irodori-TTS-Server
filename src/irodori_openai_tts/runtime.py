from __future__ import annotations

import logging
import threading
import time
from pathlib import Path
from typing import Any

import torch

from irodori_tts.fast_int8_engine import FastInt8RFEngine, supports_fast_int8_rf
from irodori_tts.inference_runtime import (
    InferenceRuntime,
    RuntimeKey,
    SamplingRequest,
    default_runtime_device,
    download_hf_checkpoint,
)

from .config import Settings

logger = logging.getLogger(__name__)


class RuntimeLoadTimeoutError(RuntimeError):
    pass


class RuntimeManager:
    def __init__(self, settings: Settings) -> None:
        self.settings = settings
        self._lock = threading.Lock()
        self._runtime: Any | None = None
        self._checkpoint_path: str | None = None
        self._engine_mode: str | None = None

    def get(self) -> Any:
        if self._runtime is not None:
            return self._runtime

        timeout = float(self.settings.model_load_timeout)
        acquired = self._lock.acquire(timeout=max(timeout, 0.0))
        if not acquired:
            raise RuntimeLoadTimeoutError(
                f"Model is still loading. Retry after a moment. timeout={timeout:.1f}s"
            )

        try:
            if self._runtime is None:
                logger.info("loading runtime")
                t0 = time.perf_counter()
                self._checkpoint_path = self._resolve_checkpoint_path()
                logger.info("checkpoint resolved: %s", self._checkpoint_path)
                model_device = self._resolve_device(self.settings.model_device)
                codec_device = self._resolve_device(self.settings.codec_device)
                runtime = self._load_runtime(model_device=model_device, codec_device=codec_device)
                _release_cuda_load_cache(runtime)
                self._runtime = runtime
                elapsed = time.perf_counter() - t0
                logger.info(
                    "runtime loaded in %.2fs (engine=%s)",
                    elapsed,
                    self._engine_mode,
                )
            return self._runtime
        finally:
            self._lock.release()

    def _load_runtime(self, *, model_device: str, codec_device: str) -> Any:
        if self.settings.fast_int8_engine:
            if supports_fast_int8_rf(model_device):
                try:
                    engine = FastInt8RFEngine(
                        checkpoint_path=str(self._checkpoint_path),
                        codec_repo=str(self.settings.codec_repo),
                        lora_adapter_path=self.settings.fixed_lora_adapter,
                        voice_caption=self.settings.fixed_voice_caption,
                        style_caption=self.settings.fixed_style_caption,
                        default_request=self._default_fast_sampling_request(),
                        model_device=model_device,
                        codec_device=codec_device,
                        codec_deterministic_encode=bool(self.settings.codec_deterministic_encode),
                        codec_deterministic_decode=bool(self.settings.codec_deterministic_decode),
                        output_sample_rate=self.settings.output_sample_rate,
                    )
                    self._engine_mode = "fast_int8_rf"
                    return engine
                except Exception as exc:
                    logger.warning(
                        "FastInt8RFEngine could not be initialized (%s); "
                        "falling back to standard InferenceRuntime.",
                        exc,
                    )
            else:
                logger.warning(
                    "IRODORI_FAST_INT8_ENGINE is enabled, but device=%r does not support "
                    "CUDA sm_75+ INT8 DP4A; falling back to standard InferenceRuntime.",
                    model_device,
                )

        runtime = InferenceRuntime.from_key(
            RuntimeKey(
                checkpoint=str(self._checkpoint_path),
                model_device=model_device,
                codec_repo=str(self.settings.codec_repo),
                model_precision=str(self.settings.model_precision),
                codec_device=codec_device,
                codec_precision=str(self.settings.codec_precision),
                codec_deterministic_encode=bool(self.settings.codec_deterministic_encode),
                codec_deterministic_decode=bool(self.settings.codec_deterministic_decode),
            )
        )
        self._engine_mode = "standard"
        return runtime

    def _default_fast_sampling_request(self) -> SamplingRequest:
        return SamplingRequest(
            text="",
            voice_caption=self.settings.fixed_voice_caption,
            style_caption=self.settings.fixed_style_caption,
            num_steps=self.settings.default_num_steps,
            t_schedule_mode=str(self.settings.default_t_schedule_mode),
            sway_coeff=float(self.settings.default_sway_coeff),
            duration_scale=float(self.settings.default_duration_scale),
            min_seconds=float(self.settings.default_min_seconds),
            max_seconds=self.settings.default_max_seconds,
            cfg_scale_text=float(self.settings.default_cfg_scale_text),
            cfg_scale_speaker=float(self.settings.default_cfg_scale_speaker),
            cfg_scale_voice=float(self.settings.default_cfg_scale_voice),
            cfg_scale_style=float(self.settings.default_cfg_scale_style),
            cfg_scale_tag=float(self.settings.default_cfg_scale_tag),
            cfg_guidance_mode=str(self.settings.default_cfg_guidance_mode),
            cfg_min_t=float(self.settings.default_cfg_min_t),
            cfg_max_t=float(self.settings.default_cfg_max_t),
            trim_tail=bool(self.settings.default_trim_tail),
            tail_window_size=int(self.settings.default_tail_window_size),
            tail_std_threshold=float(self.settings.default_tail_std_threshold),
            tail_mean_threshold=float(self.settings.default_tail_mean_threshold),
        )

    @property
    def checkpoint_path(self) -> str | None:
        return self._checkpoint_path

    @property
    def engine_mode(self) -> str | None:
        return self._engine_mode

    @property
    def is_loaded(self) -> bool:
        return self._runtime is not None

    @property
    def is_loading(self) -> bool:
        return self._runtime is None and self._lock.locked()

    def _resolve_checkpoint_path(self) -> str:
        if self.settings.checkpoint is not None and str(self.settings.checkpoint).strip() != "":
            path = Path(str(self.settings.checkpoint)).expanduser()
            if not path.is_file():
                raise FileNotFoundError(f"Checkpoint not found: {path}")
            return str(path)

        repo_id = str(self.settings.hf_checkpoint).strip()
        if repo_id == "":
            raise ValueError("Set IRODORI_CHECKPOINT or IRODORI_HF_CHECKPOINT.")
        logger.info("downloading checkpoint assets from hf://%s", repo_id)
        t0 = time.perf_counter()
        path = download_hf_checkpoint(repo_id)
        elapsed = time.perf_counter() - t0
        logger.info("checkpoint download/cache lookup completed in %.2fs", elapsed)
        return path

    @staticmethod
    def _resolve_device(value: str) -> str:
        raw = str(value).strip().lower()
        if raw in {"", "auto"}:
            return default_runtime_device()
        return str(value)


def _release_cuda_load_cache(runtime: Any) -> None:
    # Loading fp32 weights and then casting them to bf16 can leave large unused
    # allocations. Release them before inference,
    # rather than waiting for the post-synthesis cache release interval.
    devices = {
        getattr(runtime, "model_device", None),
        getattr(runtime, "codec_device", None),
    }
    for device in devices:
        if getattr(device, "type", None) != "cuda":
            continue
        with torch.cuda.device(device):
            before = torch.cuda.memory_reserved()
            torch.cuda.empty_cache()
            logger.info(
                "released CUDA load cache: device=%s reserved_before=%d "
                "reserved_after=%d allocated=%d",
                device,
                before,
                torch.cuda.memory_reserved(),
                torch.cuda.memory_allocated(),
            )
