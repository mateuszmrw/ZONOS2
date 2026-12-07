from __future__ import annotations

import asyncio
import base64
import hashlib
import io
import math
import os
import time
import uuid
from collections.abc import AsyncGenerator, AsyncIterator, Coroutine, Mapping
from contextlib import asynccontextmanager
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import TYPE_CHECKING, Any, Callable, Dict, List, Literal, Tuple, TypeVar

import numpy as np
import torch
import uvicorn
from fastapi import FastAPI, Header, HTTPException, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, JSONResponse, Response, StreamingResponse
from pydantic import BaseModel, Field
from starlette.requests import ClientDisconnect
from starlette.types import Receive, Scope, Send
from zonos2.message import (
    BaseFrontendMsg,
    BaseTokenizerMsg,
    BatchTTSFrontendMsg,
    TTSAudioReply,
    TTSSamplingParams,
    TTSTokenizeMsg,
)
from zonos2.message.tokenizer import AbortMsg
from zonos2.message.tts import TTSContinuationContext, TTSFinishAudioMsg, TTSFinishReason
from zonos2.tts.audio import (
    _decode_audio_bytes,
    _decode_wav_bytes,
    _transcode_audio_bytes_to_wav,
)
from zonos2.tts.conditioning import (
    _DEFAULT_QUALITY_BUCKETS,
    _model_quality_buckets,
    _model_quality_features,
    _model_quality_num_buckets,
    _model_speaking_rate_buckets,
    _model_speaking_rate_num_buckets,
    _model_tts_max_tokens,
    _resolve_quality_buckets,
    _resolve_speaking_rate_bucket,
    _resolve_tts_max_tokens,
)
from zonos2.tts.emotion import (
    EmotionCalibration,
    EmotionDirections,
    apply_emotion,
    emotion_hidden_delta,
)
from zonos2.utils import ZmqAsyncPullQueue, ZmqAsyncPushQueue, init_logger

from .continuation import (
    AudioTailStatus,
    ContinuationCache,
    ContinuationCacheConfig,
    ContinuationStatus,
    ContinuationUnavailable,
)
from .fixed_references import FixedReference, load_fixed_references, select_fixed_reference

if TYPE_CHECKING:
    from zonos2.models.speaker_cloning import Qwen3SpeakerEmbedding

    from .args import ServerArgs

_UI_HTML = Path(__file__).resolve().parent.parent.parent.parent / "tts_ui.html"

logger = init_logger(__name__, "FrontendAPI")

_GLOBAL_STATE: FrontendManager | None = None
_SPEAKER_EMBEDDERS: Dict[str, Qwen3SpeakerEmbedding] = {}
_SPEAKER_EMBEDDER_LOCK = asyncio.Lock()
_SPEAKER_EMBEDDER_DEVICE = os.getenv("ZONOS2_SPEAKER_EMBEDDER_DEVICE", "cpu")
_SESSION_SPEAKER_CACHE: Dict[str, Dict[str, "CachedSpeakerReference"]] = {}
_SESSION_SPEAKER_CACHE_LOCK = asyncio.Lock()
_DEFAULT_SPEAKER_CACHE: Dict[Tuple[str, int], Dict[str, "DefaultSpeakerReference"]] = {}
_DEFAULT_SPEAKER_CACHE_LOCK = asyncio.Lock()
# Loaded emotion directions, keyed by directory. Value is None when no directions
# are available so we only attempt to load each directory once.
_EMOTION_DIRECTIONS_CACHE: Dict[str, "EmotionDirections | None"] = {}
# Loaded per-speaker emotion strength calibration, keyed by directory.
_EMOTION_CALIBRATION_CACHE: Dict[str, "EmotionCalibration | None"] = {}
_DEFAULT_VOICE_AUDIO_EXTENSIONS = {
    ".aac",
    ".flac",
    ".m4a",
    ".mp3",
    ".ogg",
    ".opus",
    ".wav",
    ".webm",
}
_DEFAULT_VOICE_EMBEDDING_EXTENSIONS = {".npy", ".npz"}


@dataclass
class CachedSpeakerReference:
    speaker_id: str
    label: str
    source_type: Literal["audio", "embedding_file"]
    embedding: torch.Tensor
    created_at: float
    original_name: str | None = None
    audio_bytes: bytes | None = None
    audio_media_type: str | None = None


@dataclass
class DefaultSpeakerReference:
    speaker_id: str
    label: str
    source_type: Literal["audio", "embedding_file"]
    path: Path
    mtime: float
    original_name: str
    embedding: torch.Tensor | None = None
    audio_bytes: bytes | None = None
    audio_media_type: str | None = None


def get_global_state() -> FrontendManager:
    global _GLOBAL_STATE
    assert _GLOBAL_STATE is not None, "Global state is not initialized"
    return _GLOBAL_STATE


def _unwrap_msg(msg: BaseFrontendMsg) -> List[TTSAudioReply]:
    if isinstance(msg, BatchTTSFrontendMsg):
        result = []
        for reply in msg.data:
            assert isinstance(reply, TTSAudioReply)
            result.append(reply)
        return result
    if isinstance(msg, TTSAudioReply):
        return [msg]
    raise TypeError(f"Unexpected frontend message type: {type(msg).__name__}")


def _model_supports_speaker(config: ServerArgs) -> bool:
    return bool(getattr(config.model_config, "speaker_enabled", False))


def _model_speaker_dim(config: ServerArgs) -> int:
    return int(getattr(config.model_config, "speaker_embedding_dim", 128))


def _field_was_set(model: BaseModel, field_name: str) -> bool:
    fields_set = getattr(model, "model_fields_set", None)
    if fields_set is None:
        fields_set = getattr(model, "__fields_set__", set())
    return field_name in (fields_set or set())


def _normalize_tts_request_language(language: str) -> str:
    from zonos2.tokenizer.textnorm import SERVER_TO_NEMO_LANG

    normalized = str(language or "").strip().lower().replace("-", "_")
    if normalized not in SERVER_TO_NEMO_LANG:
        supported = ", ".join(SERVER_TO_NEMO_LANG)
        raise ValueError(
            f"Unsupported language code: {language!r}. Supported: {supported}."
        )
    return normalized


def _model_speaker_background_token_enabled(config: ServerArgs) -> bool:
    return bool(
        getattr(config.model_config, "speaker_background_token_enabled", False)
        or getattr(config, "tts_speaker_background_token_enabled", False)
    )


def _model_accurate_mode_token_enabled(config: ServerArgs) -> bool:
    return _model_speaker_background_token_enabled(config) and bool(
        getattr(config.model_config, "accurate_mode_token_enabled", False)
        or getattr(config, "tts_accurate_mode_token_enabled", False)
    )


def _model_quality_dropout(config: ServerArgs) -> float | dict[str, float] | None:
    raw = getattr(config.model_config, "quality_dropout", None)
    if raw is None:
        raw = getattr(config, "tts_quality_dropout", None)
    if raw is None:
        return None
    if isinstance(raw, Mapping) or hasattr(raw, "items"):
        return {str(feature): float(dropout) for feature, dropout in raw.items()}
    return float(raw)


def _model_quality_dropout_by_feature(config: ServerArgs) -> dict[str, float]:
    raw = _model_quality_dropout(config)
    features = _model_quality_features(config)
    if raw is None:
        return dict.fromkeys(features, 0.0)
    if isinstance(raw, dict):
        default = float(raw.get("default", 0.0))
        return {feature: float(raw.get(feature, default)) for feature in features}
    return {feature: float(raw) for feature in features}


def _default_quality_buckets(config: ServerArgs) -> list[int | None] | None:
    """Resolve the default quality conditioning for models that support it."""
    if _model_quality_num_buckets(config) <= 0:
        return None
    try:
        return _resolve_quality_buckets(
            config, quality_buckets=dict(_DEFAULT_QUALITY_BUCKETS), quality_enabled=True
        )
    except ValueError:
        return None


def _apply_fade_out_pcm(
    audio_bytes: bytes, fade_out_ms: float, sample_rate: int = 44100
) -> bytes:
    """Apply a cosine fade-out to the tail of float32 PCM bytes."""
    if fade_out_ms <= 0 or not audio_bytes:
        return audio_bytes
    samples = np.frombuffer(audio_bytes, dtype=np.float32).copy()
    n = min(len(samples), int(sample_rate * fade_out_ms / 1000.0))
    if n <= 0:
        return audio_bytes
    fade = 0.5 * (1.0 + np.cos(np.linspace(0.0, np.pi, n, dtype=np.float32)))
    samples[-n:] *= fade
    return samples.tobytes()


def _normalize_session_id(session_id: str | None) -> str | None:
    if session_id is None:
        return None
    normalized = session_id.strip()
    return normalized or None


def _require_session_id(session_id: str | None) -> str:
    normalized = _normalize_session_id(session_id)
    if normalized is None:
        raise ValueError("Cached speaker operations require the X-TTS-Session-ID header.")
    return normalized


def _default_speaker_label(
    explicit_label: str | None,
    file_name: str | None,
    *,
    fallback: str,
) -> str:
    if explicit_label and explicit_label.strip():
        return explicit_label.strip()
    if file_name:
        stem = Path(file_name).stem.strip()
        if stem:
            return stem
    return fallback


def _slerp_embeddings(v0: torch.Tensor, v1: torch.Tensor, t: float) -> torch.Tensor:
    v0 = v0.detach().to(dtype=torch.float32, device="cpu").contiguous().view(-1)
    v1 = v1.detach().to(dtype=torch.float32, device="cpu").contiguous().view(-1)
    if v0.shape != v1.shape:
        raise ValueError(
            f"Cannot blend speaker embeddings with different shapes {tuple(v0.shape)} and {tuple(v1.shape)}."
        )

    blend = float(t)
    if blend < 0.0 or blend > 1.0:
        raise ValueError("speaker_blend_t must be between 0.0 and 1.0.")

    v0_norm = torch.linalg.vector_norm(v0) + 1e-8
    v1_norm = torch.linalg.vector_norm(v1) + 1e-8
    v0_n = v0 / v0_norm
    v1_n = v1 / v1_norm
    omega = torch.acos(torch.clamp(torch.dot(v0_n, v1_n), -1.0, 1.0))
    if float(omega) < 1e-6:
        return ((1.0 - blend) * v0 + blend * v1).contiguous()

    sin_omega = torch.sin(omega)
    mixed = (
        (torch.sin((1.0 - blend) * omega) / sin_omega) * v0
        + (torch.sin(blend * omega) / sin_omega) * v1
    )
    return mixed.to(dtype=torch.float32, device="cpu").contiguous()


def _emotion_directions_root(config: ServerArgs) -> Path | None:
    raw = getattr(config, "tts_emotion_directions_dir", None)
    if not raw:
        return None
    return Path(str(raw)).expanduser()


def _get_emotion_directions(config: ServerArgs) -> "EmotionDirections | None":
    """Load (and cache) the emotion directions for the configured directory."""
    root = _emotion_directions_root(config)
    if root is None:
        return None
    key = str(root)
    if key not in _EMOTION_DIRECTIONS_CACHE:
        try:
            directions = EmotionDirections.load(root)
        except Exception as exc:  # noqa: BLE001
            logger.warning("Failed to load emotion directions from %s: %s", root, exc)
            directions = None
        if directions is None:
            logger.info("No emotion directions found at %s; emotion control disabled.", root)
        else:
            logger.info(
                "Loaded emotion directions from %s (emotions=%s, axes=%s).",
                root, directions.emotion_names, directions.axis_names,
            )
        _EMOTION_DIRECTIONS_CACHE[key] = directions
    return _EMOTION_DIRECTIONS_CACHE[key]


def _get_emotion_calibration(config: ServerArgs) -> "EmotionCalibration | None":
    """Load (and cache) the per-speaker strength calibration, if present."""
    root = _emotion_directions_root(config)
    if root is None:
        return None
    key = str(root)
    if key not in _EMOTION_CALIBRATION_CACHE:
        try:
            cal = EmotionCalibration.load(root)
        except Exception as exc:  # noqa: BLE001
            logger.warning("Failed to load emotion calibration from %s: %s", root, exc)
            cal = None
        if cal is not None:
            logger.info("Loaded emotion strength calibration for %d speakers from %s.",
                        len(cal.by_speaker), root)
        _EMOTION_CALIBRATION_CACHE[key] = cal
    return _EMOTION_CALIBRATION_CACHE[key]


def _apply_request_emotion(
    config: ServerArgs,
    speaker_embedding: torch.Tensor | None,
    *,
    speaker_id: str | None = None,
    emotion_enabled: bool,
    sliders: Dict[str, float] | None,
    valence: float,
    arousal: float,
    strength: float,
) -> tuple[torch.Tensor | None, torch.Tensor | None]:
    """Resolve emotion control into a (speaker_embedding, hidden_delta) pair.

    For ``raw``/``lda`` directions the embedding itself is nudged and the hidden
    delta is ``None``. For ``proj`` directions the embedding is left unchanged
    and the returned hidden delta is added to the projected speaker vector
    inside the model. No-op when emotion is disabled / nothing requested.
    Raises ValueError on bad input (mapped to HTTP 400).
    """
    if speaker_embedding is None or not emotion_enabled:
        return speaker_embedding, None
    has_request = bool(sliders) or float(valence) != 0.0 or float(arousal) != 0.0
    if not has_request:
        return speaker_embedding, None
    directions = _get_emotion_directions(config)
    if directions is None or directions.is_empty():
        raise ValueError(
            "Emotion control requested but no emotion directions are configured. "
            "Build them with scripts/build_emotion_directions.py and start the server "
            "with --tts-emotion-directions-dir."
        )
    # Fold the per-speaker, per-emotion calibrated strength into the weights so a
    # single global `strength` (user multiplier, default 1.0) drives all emotions
    # at their voice-specific optimum.
    cal = _get_emotion_calibration(config)
    if cal is not None:
        sliders = {e: float(w) * cal.strength(speaker_id, e) for e, w in (sliders or {}).items()}
        valence = float(valence) * cal.strength(speaker_id, "valence")
        arousal = float(arousal) * cal.strength(speaker_id, "arousal")

    if directions.space == "proj":
        delta = emotion_hidden_delta(
            directions, sliders=sliders, valence=valence, arousal=arousal,
            strength=strength, strict=True,
        )
        return speaker_embedding, delta
    emb = apply_emotion(
        speaker_embedding,
        directions=directions,
        sliders=sliders,
        valence=valence,
        arousal=arousal,
        strength=strength,
        strict=True,
    )
    return emb, None


def _serialize_cached_speaker(entry: CachedSpeakerReference) -> dict:
    return {
        "id": entry.speaker_id,
        "label": entry.label,
        "source_type": entry.source_type,
        "original_name": entry.original_name,
        "dimension": int(entry.embedding.numel()),
        "created_at": entry.created_at,
        "has_preview": bool(entry.audio_bytes),
    }


def _serialize_default_speaker(entry: DefaultSpeakerReference, expected_dim: int) -> dict:
    return {
        "id": entry.speaker_id,
        "label": entry.label,
        "source_type": entry.source_type,
        "scope": "default",
        "is_default": True,
        "original_name": entry.original_name,
        "dimension": expected_dim,
        "created_at": entry.mtime,
        "has_preview": entry.source_type == "audio",
    }


def _default_voice_root(config: ServerArgs) -> Path | None:
    raw = getattr(config, "tts_default_voices_dir", None)
    if not raw:
        return None
    return Path(str(raw)).expanduser()


def _default_voice_source_type(path: Path) -> Literal["audio", "embedding_file"] | None:
    suffix = path.suffix.lower()
    if suffix in _DEFAULT_VOICE_EMBEDDING_EXTENSIONS:
        return "embedding_file"
    if suffix in _DEFAULT_VOICE_AUDIO_EXTENSIONS:
        return "audio"
    return None


def _default_voice_id(root: Path, path: Path) -> str:
    rel = path.relative_to(root).as_posix()
    digest = hashlib.sha1(rel.encode("utf-8")).hexdigest()[:16]
    return f"default_{digest}"


def _default_voice_label(path: Path) -> str:
    label = path.stem.replace("_", " ").replace("-", " ").strip()
    return label or path.name


async def _list_default_speakers(config: ServerArgs) -> list[DefaultSpeakerReference]:
    root = _default_voice_root(config)
    if root is None:
        return []
    if not root.exists() or not root.is_dir():
        logger.warning("TTS default voices directory does not exist or is not a directory: %s", root)
        return []

    root = root.resolve()
    expected_dim = _model_speaker_dim(config)
    cache_key = (str(root), expected_dim)

    async with _DEFAULT_SPEAKER_CACHE_LOCK:
        previous = _DEFAULT_SPEAKER_CACHE.get(cache_key, {})
        current: dict[str, DefaultSpeakerReference] = {}
        for path in sorted((p for p in root.rglob("*") if p.is_file()), key=lambda p: p.as_posix()):
            source_type = _default_voice_source_type(path)
            if source_type is None:
                continue

            resolved_path = path.resolve()
            try:
                stat = resolved_path.stat()
            except OSError:
                continue

            speaker_id = _default_voice_id(root, path)
            existing = previous.get(speaker_id)
            if (
                existing is not None
                and existing.path == resolved_path
                and existing.mtime == stat.st_mtime
                and existing.source_type == source_type
            ):
                current[speaker_id] = existing
                continue

            current[speaker_id] = DefaultSpeakerReference(
                speaker_id=speaker_id,
                label=_default_voice_label(resolved_path),
                source_type=source_type,
                path=resolved_path,
                mtime=stat.st_mtime,
                original_name=resolved_path.name,
            )

        _DEFAULT_SPEAKER_CACHE[cache_key] = current
        return sorted(current.values(), key=lambda entry: entry.label.lower())


async def _get_default_speaker(
    config: ServerArgs,
    speaker_id: str,
) -> DefaultSpeakerReference | None:
    speakers = await _list_default_speakers(config)
    return next((entry for entry in speakers if entry.speaker_id == speaker_id), None)


def _read_default_voice_file(entry: DefaultSpeakerReference) -> bytes:
    try:
        return entry.path.read_bytes()
    except OSError as exc:
        raise ValueError(f"Failed to read default voice '{entry.label}'.") from exc


async def _default_speaker_preview(entry: DefaultSpeakerReference) -> tuple[bytes, str]:
    if entry.source_type != "audio":
        raise ValueError("Default embedding speakers do not include preview audio.")
    if entry.audio_bytes is None:
        entry.audio_bytes = _transcode_audio_bytes_to_wav(_read_default_voice_file(entry))
        entry.audio_media_type = "audio/wav"
    return entry.audio_bytes, entry.audio_media_type or "audio/wav"


async def _load_default_speaker_embedding(
    config: ServerArgs,
    entry: DefaultSpeakerReference,
) -> torch.Tensor:
    expected_dim = _model_speaker_dim(config)
    if entry.embedding is None:
        if entry.source_type == "embedding_file":
            entry.embedding = _load_embedding_vector(
                _read_default_voice_file(entry),
                expected_dim=expected_dim,
                file_name=entry.original_name,
            )
        else:
            wav_bytes, _ = await _default_speaker_preview(entry)
            wav, sample_rate = _decode_wav_bytes(wav_bytes)
            entry.embedding = await _compute_speaker_embedding_from_waveform(
                wav,
                sample_rate,
                expected_dim=expected_dim,
            )

    return entry.embedding.detach().to(dtype=torch.float32, device="cpu").contiguous().clone()


async def _cache_speaker_reference(
    *,
    session_id: str,
    label: str,
    source_type: Literal["audio", "embedding_file"],
    embedding: torch.Tensor,
    original_name: str | None = None,
    audio_bytes: bytes | None = None,
    audio_media_type: str | None = None,
) -> CachedSpeakerReference:
    entry = CachedSpeakerReference(
        speaker_id=f"spk_{uuid.uuid4().hex[:12]}",
        label=label,
        source_type=source_type,
        embedding=embedding.detach().to(dtype=torch.float32, device="cpu").contiguous().clone(),
        created_at=time.time(),
        original_name=original_name,
        audio_bytes=audio_bytes,
        audio_media_type=audio_media_type,
    )
    async with _SESSION_SPEAKER_CACHE_LOCK:
        session_cache = _SESSION_SPEAKER_CACHE.setdefault(session_id, {})
        session_cache[entry.speaker_id] = entry
    return entry


async def _list_cached_speakers(session_id: str) -> list[CachedSpeakerReference]:
    async with _SESSION_SPEAKER_CACHE_LOCK:
        session_cache = _SESSION_SPEAKER_CACHE.get(session_id, {})
        return sorted(
            session_cache.values(),
            key=lambda item: item.created_at,
            reverse=True,
        )


async def _get_cached_speaker(session_id: str, speaker_id: str) -> CachedSpeakerReference:
    async with _SESSION_SPEAKER_CACHE_LOCK:
        session_cache = _SESSION_SPEAKER_CACHE.get(session_id, {})
        entry = session_cache.get(speaker_id)
    if entry is None:
        raise ValueError(f"Unknown cached speaker id '{speaker_id}'.")
    return entry


def _decode_base64_blob(data: str, field_name: str) -> bytes:
    payload = data.strip()
    if payload.startswith("data:"):
        if "," not in payload:
            raise ValueError(f"Invalid data URL for {field_name}.")
        payload = payload.split(",", 1)[1]
    try:
        return base64.b64decode(payload, validate=True)
    except Exception as exc:  # pragma: no cover - branch depends on invalid user payload
        raise ValueError(f"{field_name} must be valid base64-encoded data.") from exc


def _load_embedding_vector(
    embedding_bytes: bytes,
    *,
    expected_dim: int,
    file_name: str | None = None,
) -> torch.Tensor:
    try:
        loaded = np.load(io.BytesIO(embedding_bytes), allow_pickle=False)
    except Exception as exc:
        file_desc = file_name or "Speaker embedding file"
        raise ValueError(
            f"{file_desc} must be a valid .npy or .npz file saved without pickle."
        ) from exc

    arr = None
    if isinstance(loaded, np.lib.npyio.NpzFile):
        try:
            if "emb" in loaded.files:
                arr = loaded["emb"]
            elif len(loaded.files) == 1:
                arr = loaded[loaded.files[0]]
            else:
                raise ValueError(
                    "Embedding archive must contain an 'emb' array or exactly one array."
                )
        finally:
            loaded.close()
    else:
        arr = loaded

    if isinstance(arr, np.ndarray) and arr.dtype.names:
        if "emb" in arr.dtype.names:
            arr = arr["emb"]
        elif len(arr.dtype.names) == 1:
            arr = arr[arr.dtype.names[0]]
        else:
            raise ValueError("Structured embedding arrays must contain an 'emb' field.")

    arr = np.asarray(arr, dtype=np.float32)
    arr = np.squeeze(arr)

    if arr.ndim == 1:
        vector = arr
    elif arr.ndim == 2:
        if arr.shape[0] == 0:
            raise ValueError("Speaker embedding file is empty.")
        # Multi-row embedding files come from segmented exports; average them into one speaker vector.
        vector = arr[0] if arr.shape[0] == 1 else arr.mean(axis=0)
    else:
        raise ValueError(
            f"Unsupported embedding array shape {tuple(arr.shape)}. Expected (D,) or (N, D)."
        )

    vector = np.ascontiguousarray(vector, dtype=np.float32)
    if vector.shape[-1] != expected_dim:
        raise ValueError(
            f"Reference embedding dimension mismatch. Model expects {expected_dim}, "
            f"but loaded file has {vector.shape[-1]}."
        )

    return torch.from_numpy(vector).to(dtype=torch.float32, device="cpu")


async def _get_speaker_embedder(expected_dim: int):
    global _SPEAKER_EMBEDDERS
    if expected_dim != 2048:
        raise RuntimeError(
            f"The release speaker encoder only supports 2048D embeddings; model expects {expected_dim}D."
        )
    backend_key = "qwen3"
    if backend_key in _SPEAKER_EMBEDDERS:
        return _SPEAKER_EMBEDDERS[backend_key]

    async with _SPEAKER_EMBEDDER_LOCK:
        if backend_key in _SPEAKER_EMBEDDERS:
            return _SPEAKER_EMBEDDERS[backend_key]
        try:
            from zonos2.models.speaker_cloning import Qwen3SpeakerEmbedding

            embedder = Qwen3SpeakerEmbedding(device=_SPEAKER_EMBEDDER_DEVICE)
        except Exception as exc:  # pragma: no cover - depends on environment deps
            raise RuntimeError(
                "Speaker embedding backend failed to load. Ensure torchaudio, "
                "transformers, and huggingface_hub are installed and that the "
                f"Qwen3 speaker model is accessible. Original error: {type(exc).__name__}: {exc}"
            ) from exc
        _SPEAKER_EMBEDDERS[backend_key] = embedder
    return _SPEAKER_EMBEDDERS[backend_key]


async def _compute_speaker_embedding_from_audio(
    speaker_audio_base64: str,
    expected_dim: int,
) -> torch.Tensor:
    audio_bytes = _decode_base64_blob(speaker_audio_base64, "speaker_audio_base64")
    wav, sample_rate = _decode_audio_bytes(audio_bytes)
    return await _compute_speaker_embedding_from_waveform(
        wav,
        sample_rate,
        expected_dim=expected_dim,
    )


async def _compute_speaker_embedding_from_waveform(
    wav: torch.Tensor,
    sample_rate: int,
    *,
    expected_dim: int,
) -> torch.Tensor:
    embedder = await _get_speaker_embedder(expected_dim)
    with torch.inference_mode():
        output = embedder(wav, sample_rate)

    if isinstance(output, tuple):
        candidates = [
            tensor.squeeze(0).to(dtype=torch.float32, device="cpu")
            for tensor in output
        ]
    else:
        candidates = [output.squeeze(0).to(dtype=torch.float32, device="cpu")]

    for candidate in candidates:
        if candidate.numel() == expected_dim:
            return candidate

    raise ValueError(
        f"Reference embedding dimension mismatch. Model expects {expected_dim}, "
        f"but speaker encoder produced {', '.join(str(c.numel()) for c in candidates)}."
    )


def _compute_speaker_embedding_from_file(
    speaker_embedding_base64: str,
    expected_dim: int,
    speaker_embedding_name: str | None = None,
) -> torch.Tensor:
    embedding_bytes = _decode_base64_blob(
        speaker_embedding_base64,
        "speaker_embedding_base64",
    )
    return _load_embedding_vector(
        embedding_bytes,
        expected_dim=expected_dim,
        file_name=speaker_embedding_name,
    )


async def _resolve_cached_speaker_embedding(
    *,
    config: ServerArgs,
    session_id: str | None,
    speaker_id: str,
) -> torch.Tensor | None:
    if not _model_supports_speaker(config):
        logger.info(
            "Cached speaker reference provided, but current model does not support speaker embeddings; ignoring."
        )
        return None

    default_entry = await _get_default_speaker(config, speaker_id)
    if default_entry is not None:
        return await _load_default_speaker_embedding(config, default_entry)

    resolved_session_id = _require_session_id(session_id)
    entry = await _get_cached_speaker(resolved_session_id, speaker_id)
    expected_dim = _model_speaker_dim(config)
    actual_dim = int(entry.embedding.numel())
    if actual_dim != expected_dim:
        raise ValueError(
            f"Cached speaker '{entry.label}' has {actual_dim} dimensions, but the current model expects {expected_dim}."
        )
    return entry.embedding.detach().to(dtype=torch.float32, device="cpu").contiguous().clone()


async def _resolve_speaker_embedding(
    *,
    config: ServerArgs,
    session_id: str | None = None,
    speaker_audio_base64: str | None = None,
    speaker_audio_name: str | None = None,
    speaker_embedding_base64: str | None = None,
    speaker_embedding_name: str | None = None,
    speaker_embedding_id: str | None = None,
    speaker_blend_embedding_id_a: str | None = None,
    speaker_blend_embedding_id_b: str | None = None,
    speaker_blend_t: float | None = None,
    legacy_speaker_wav_base64: str | None = None,
) -> torch.Tensor | None:
    speaker_audio_base64 = speaker_audio_base64 or legacy_speaker_wav_base64
    direct_source_count = sum(
        bool(value) for value in (speaker_audio_base64, speaker_embedding_base64)
    )
    if direct_source_count > 1:
        raise ValueError(
            "Provide either a reference audio file or a saved embedding file, not both."
        )

    has_direct_source = direct_source_count == 1
    has_cached_source = bool(speaker_embedding_id)
    has_blended_source = bool(speaker_blend_embedding_id_a or speaker_blend_embedding_id_b)
    selected_modes = sum(bool(mode) for mode in (has_direct_source, has_cached_source, has_blended_source))
    if selected_modes == 0:
        return None
    if selected_modes > 1:
        raise ValueError(
            "Provide speaker conditioning via upload, one cached speaker id, or two cached ids for blending."
        )

    if has_blended_source:
        if not speaker_blend_embedding_id_a or not speaker_blend_embedding_id_b:
            raise ValueError("Provide both cached speaker ids to blend between two speakers.")
        speaker_a = await _resolve_cached_speaker_embedding(
            config=config,
            session_id=session_id,
            speaker_id=speaker_blend_embedding_id_a,
        )
        speaker_b = await _resolve_cached_speaker_embedding(
            config=config,
            session_id=session_id,
            speaker_id=speaker_blend_embedding_id_b,
        )
        if speaker_a is None or speaker_b is None:
            return None
        return _slerp_embeddings(
            speaker_a,
            speaker_b,
            0.5 if speaker_blend_t is None else speaker_blend_t,
        )

    if has_cached_source:
        assert speaker_embedding_id is not None
        return await _resolve_cached_speaker_embedding(
            config=config,
            session_id=session_id,
            speaker_id=speaker_embedding_id,
        )

    if not _model_supports_speaker(config):
        logger.info(
            "Speaker reference provided, but current model does not support speaker embeddings; ignoring."
        )
        return None

    expected_dim = _model_speaker_dim(config)
    if speaker_embedding_base64:
        return _compute_speaker_embedding_from_file(
            speaker_embedding_base64,
            expected_dim=expected_dim,
            speaker_embedding_name=speaker_embedding_name,
        )
    assert speaker_audio_base64 is not None
    return await _compute_speaker_embedding_from_audio(
        speaker_audio_base64,
        expected_dim=expected_dim,
    )


class ModelCard(BaseModel):
    id: str
    object: str = "model"
    created: int = Field(default_factory=lambda: int(time.time()))
    owned_by: str = "mini-sglang"
    root: str


class ModelList(BaseModel):
    object: str = "list"
    data: List[ModelCard] = Field(default_factory=list)


# TTS Request Models
class TTSGenerateRequest(BaseModel):
    """Request model for TTS generation."""

    text: str
    # Opt in on the first request; continuation_of implicitly retains the next
    # context unless retain_continuation is explicitly false (the final request).
    retain_continuation: bool = False
    # Save this response as a reference for separate clips. It is one chunk and
    # ends like a complete utterance. A request that uses its ID as
    # continuation_of continues the reference alone and starts after a short
    # silence, so no sound of the reference is carried into the clip.
    retain_as_reference: bool = False
    continuation_of: str | None = Field(default=None, min_length=1, max_length=128)
    defer_audio_tail: bool = False
    audio_tail_of: str | None = Field(default=None, pattern=r"^[0-9a-f]{32}$")
    # Saved speech prompt of a registered speaker: "auto" uses it when the seed
    # matches the seed it was saved with, "required" uses it with any seed and
    # rejects the request when none is loaded, and "off" never uses it.
    fixed_reference: Literal["auto", "required", "off"] = "auto"
    language: str = "en_us"
    text_normalization: bool = True
    temperature: float = 1.15
    topk: int = 106
    top_p: float = 0.0
    min_p: float = 0.18
    max_tokens: int | None = None
    fade_out_ms: float = 0.0
    repetition_window: int = 50
    repetition_penalty: float = 1.2
    repetition_codebooks: int = 8
    seed: int | None = None
    # Speaker-embedding classifier-free guidance scale (1.0 = disabled).
    cfg_scale: float = 1.0
    # Acoustic-prefix CFG scale for long-form continuation chunks (1.0 = disabled;
    # <1 / negative downweights the prefix).
    prefix_cfg_scale: float = 1.0
    speaking_rate_enabled: bool = False
    speed: float | None = None
    speaking_rate: float | None = None
    speaking_rate_bucket: int | None = None
    quality_enabled: bool = True
    # Per-feature quality bucket indices (dict keyed by feature or list in
    # feature order). quality_values takes raw metric values instead.
    quality_buckets: Dict[str, int | None] | List[int | None] | None = Field(
        default_factory=lambda: dict(_DEFAULT_QUALITY_BUCKETS)
    )
    quality_values: Dict[str, float | None] | List[float | None] | None = None
    # Mark the speaker embedding as having a clean background.
    clean_speaker_background: bool = False
    # Accurate mode (on) vs expressive mode (off).
    accurate_mode: bool = True
    # Long-form generation: None = auto (engage when text exceeds chunk size),
    # True/False to force on/off. Text is split into word-bounded chunks of
    # long_form_chunk_chars (new text per step); long_form_window_chunks is the
    # total number of chunks fed per step, so window-1 previous chunks are
    # teacher-forced. window_chunks=2 keeps one chunk of context; =1 disables it.
    long_form: bool | None = None
    long_form_chunk_chars: int = Field(default=150, ge=1)
    long_form_window_chunks: int = Field(default=2, ge=1)
    # Pin the whole first chunk into every prefix (alongside the rolling
    # window_chunks-1 recent chunks), evicting the middle. Prevents timbre drift
    # over long passages.
    long_form_pin_anchor: bool = True
    # Chunk splitting: "word" (greedy word packing) or "sentence" (prefer
    # sentence boundaries, falling back to words for over-long sentences).
    long_form_split_mode: Literal["word", "sentence"] = "word"
    # Chunks chain in groups of this size, so that a change in the voice cannot
    # build up over a long passage. The first chunk (or the saved reference) is a
    # reference. The first chunk of each group continues the reference alone and
    # starts after a short silence; the other chunks of the group also continue
    # the chunk before them. 1 makes every chunk continue the reference alone.
    long_form_chain_chunks: int | None = Field(default=None, ge=1)
    # Experimental saved-reference controls for groups of three.
    long_form_chain_strength: float | None = Field(default=None, gt=0, lt=1)
    long_form_retry_final_chunk: bool = False
    # Allow one reference-only recovery before a streamed chunk's decoder join.
    long_form_retry_uncommitted_chunks: bool = False
    long_form_group_end_fallback: bool = False
    # Optional non-stream diagnostic: cumulative PCM samples emitted at each
    # internal long-form chunk boundary. Does not change audio generation.
    report_chunk_boundaries: bool = False
    stream: bool = True
    speaker_audio_base64: str | None = None
    speaker_audio_name: str | None = None
    speaker_embedding_base64: str | None = None
    speaker_embedding_name: str | None = None
    speaker_embedding_id: str | None = None
    speaker_blend_embedding_id_a: str | None = None
    speaker_blend_embedding_id_b: str | None = None
    speaker_blend_t: float | None = None
    speaker_wav_base64: str | None = None
    # Emotion control: nudges the speaker embedding along precomputed emotion
    # directions. emotion_sliders maps emotion name -> weight (typically -1..1).
    emotion_enabled: bool = False
    emotion_sliders: Dict[str, float] | None = None
    emotion_valence: float = 0.0
    emotion_arousal: float = 0.0
    emotion_strength: float = 1.0
    # Classifier-free guidance on the emotion injection. 1.0 = off. >1 amplifies
    # the emotion in output space via a paired unconditional (no-emotion) twin.
    emotion_cfg_scale: float = 1.0


class OpenAISpeechRequest(BaseModel):
    """OpenAI-compatible TTS request."""

    model: str
    input: str
    voice: str = "alloy"
    response_format: str = "pcm"
    speaking_rate_enabled: bool = False
    speed: float = 1.0
    speaking_rate: float | None = None
    speaking_rate_bucket: int | None = None
    repetition_window: int = 0
    repetition_penalty: float = 1.0
    repetition_codebooks: int = -1
    speaker_audio_base64: str | None = None
    speaker_audio_name: str | None = None
    speaker_embedding_base64: str | None = None
    speaker_embedding_name: str | None = None
    speaker_embedding_id: str | None = None
    speaker_blend_embedding_id_a: str | None = None
    speaker_blend_embedding_id_b: str | None = None
    speaker_blend_t: float | None = None
    speaker_wav_base64: str | None = None
    emotion_enabled: bool = False
    emotion_sliders: Dict[str, float] | None = None
    emotion_valence: float = 0.0
    emotion_arousal: float = 0.0
    emotion_strength: float = 1.0
    # Classifier-free guidance on the emotion injection. 1.0 = off. >1 amplifies
    # the emotion in output space via a paired unconditional (no-emotion) twin.
    emotion_cfg_scale: float = 1.0


class TTSSpeakerCacheRequest(BaseModel):
    label: str | None = None
    speaker_audio_base64: str | None = None
    speaker_audio_name: str | None = None
    speaker_embedding_base64: str | None = None
    speaker_embedding_name: str | None = None
    speaker_wav_base64: str | None = None


def _worker_timeout() -> float:
    value = float(os.getenv("ZONOS2_TTS_WORKER_TIMEOUT_SECONDS", "60"))
    if not math.isfinite(value) or value <= 0:
        raise ValueError("ZONOS2_TTS_WORKER_TIMEOUT_SECONDS must be positive and finite.")
    return value


@dataclass
class FrontendManager:
    config: ServerArgs
    send_tokenizer: ZmqAsyncPushQueue[BaseTokenizerMsg]
    recv_tokenizer: ZmqAsyncPullQueue[BaseFrontendMsg]
    uid_counter: int = 0
    initialized: bool = False
    ack_map: Dict[int, List[TTSAudioReply]] = field(default_factory=dict)
    event_map: Dict[int, asyncio.Event] = field(default_factory=dict)
    start_time_map: Dict[int, float] = field(default_factory=dict)
    worker_timeout: float = field(default_factory=_worker_timeout)
    active_workers: set[int] = field(default_factory=set)
    fixed_references: Mapping[tuple[str, str], FixedReference] = field(default_factory=dict)
    cancel_tasks: set[asyncio.Task[None]] = field(default_factory=set)
    continuations: ContinuationCache = field(
        default_factory=lambda: ContinuationCache(ContinuationCacheConfig.from_env())
    )

    def new_user(self) -> int:
        uid = self.uid_counter
        self.uid_counter += 1
        self.ack_map[uid] = []
        self.event_map[uid] = asyncio.Event()
        self.start_time_map[uid] = time.perf_counter()
        return uid

    async def listen(self):
        while True:
            msg = await self.recv_tokenizer.get()
            for msg in _unwrap_msg(msg):
                if msg.uid not in self.active_workers:
                    # Replies can keep arriving after a client abort; drop them.
                    continue
                if msg.finished:
                    self.active_workers.discard(msg.uid)
                    self.continuations.complete(
                        msg.uid, msg.continuation_context, msg.error or msg.continuation_error,
                        finish_reason=msg.finish_reason or "failed",
                        audio_tail=msg.audio_tail,
                    )
                self.ack_map[msg.uid].append(msg)
                self.event_map[msg.uid].set()

    def _create_listener_once(self):
        if not self.initialized:
            asyncio.create_task(self.listen())
            self.initialized = True

    async def send_one(self, msg: TTSTokenizeMsg | TTSFinishAudioMsg) -> None:
        self._create_listener_once()
        self.active_workers.add(msg.uid)
        try:
            await asyncio.wait_for(self.send_tokenizer.put(msg), self.worker_timeout)
        except asyncio.TimeoutError as exc:
            raise self._timed_out(msg.uid) from exc

    def _timed_out(self, uid: int) -> HTTPException:
        detail = "Timed out waiting for the TTS worker."
        self.continuations.complete(uid, None, detail, finish_reason="failed")
        self._stop_worker(uid)
        return HTTPException(504, detail, headers={"X-TTS-Generation-Status": "failed"})

    async def _wait_for_reply(self, uid: int, event: asyncio.Event) -> None:
        try:
            await asyncio.wait_for(event.wait(), self.worker_timeout)
        except asyncio.TimeoutError as exc:
            raise self._timed_out(uid) from exc

    @staticmethod
    def _worker_rejected(error: str) -> HTTPException:
        return HTTPException(400, error, headers={"X-TTS-Generation-Status": "failed"})

    @staticmethod
    def _check_tts_finish(reason: TTSFinishReason | None) -> None:
        if reason != "complete":
            status = reason or "failed"
            raise HTTPException(
                502,
                f"TTS generation did not complete ({status}).",
                headers={"X-TTS-Generation-Status": status},
            )

    async def wait_for_tts_start(self, uid: int, *, allow_incomplete: bool) -> None:
        """Reject worker failures already queued before opening the stream."""
        await self._wait_for_reply(uid, self.event_map[uid])
        for ack in self.ack_map[uid]:
            if ack.error:
                raise self._worker_rejected(ack.error)
            if ack.finished and not allow_incomplete:
                self._check_tts_finish(ack.finish_reason)

    async def wait_for_ack(self, uid: int):
        event = self.event_map[uid]

        while True:
            await self._wait_for_reply(uid, event)
            event.clear()

            pending = self.ack_map.get(uid)
            if pending is None:
                # The request was aborted while we were waiting.
                return
            self.ack_map[uid] = []
            ack = None
            for ack in pending:
                if ack.finished:
                    self.ack_map.pop(uid, None)
                    self.event_map.pop(uid, None)
                if ack.error:
                    raise self._worker_rejected(ack.error)
                yield ack
            if ack and ack.finished:
                break

        self.ack_map.pop(uid, None)
        self.event_map.pop(uid, None)

    def abort_user(self, uid: int) -> None:
        self.continuations.abort(uid)
        self.ack_map.pop(uid, None)
        if (event := self.event_map.pop(uid, None)) is not None:
            event.set()
        self.start_time_map.pop(uid, None)
        self._stop_worker(uid)

    def _stop_worker(self, uid: int) -> None:
        if uid in self.active_workers:
            self.active_workers.discard(uid)
            if self.config.num_tokenizer == 0:
                task = asyncio.create_task(self._cancel_worker(uid))
                self.cancel_tasks.add(task)
                task.add_done_callback(self.cancel_tasks.discard)

    async def _cancel_worker(self, uid: int) -> None:
        try:
            await asyncio.wait_for(self.send_tokenizer.put(AbortMsg(uid)), self.worker_timeout)
        except Exception:
            logger.warning("Could not send cancellation to TTS worker for uid=%d", uid)

    async def stream_tts_audio(
        self, uid: int, fade_out_ms: float = 0.0
    ) -> AsyncGenerator[bytes, None]:
        """Stream raw PCM and raise if generation does not complete.

        When fade_out_ms > 0, the last fade_out_ms of audio is withheld until
        the stream finishes so a cosine fade-out can be applied to the tail.
        """
        t_start = self.start_time_map.pop(uid, None)
        first_byte = True
        total_audio_bytes = 0
        chunk_count = 0
        fade_bytes = int(44100 * max(0.0, fade_out_ms) / 1000.0) * 4
        held = b""
        finish_reason: TTSFinishReason | None = None
        async for ack in self.wait_for_ack(uid):
            if isinstance(ack, TTSAudioReply):
                if ack.audio_data:
                    if first_byte and t_start is not None:
                        logger.info(
                            "uid=%d TTS TTFB=%.3fms", uid,
                            (time.perf_counter() - t_start) * 1000,
                        )
                        first_byte = False
                    total_audio_bytes += len(ack.audio_data)
                    chunk_count += 1
                    if fade_bytes > 0:
                        held += ack.audio_data
                        if len(held) > fade_bytes:
                            yield held[:-fade_bytes]
                            held = held[-fade_bytes:]
                    else:
                        yield ack.audio_data
                if ack.finished:
                    finish_reason = ack.finish_reason
                    break
        if held:
            yield _apply_fade_out_pcm(held, fade_out_ms)
        self._check_tts_finish(finish_reason)
        if t_start is not None:
            e2e_s = time.perf_counter() - t_start
            audio_s = total_audio_bytes / (44100 * 4)  # float32 @ 44.1kHz
            logger.info(
                "uid=%d TTS completed: E2E=%.3fms, audio=%.2fs, chunks=%d, RTF=%.2fx",
                uid, e2e_s * 1000, audio_s, chunk_count,
                audio_s / e2e_s if e2e_s > 0 else 0,
            )

    async def wait_for_tts_audio(
        self, uid: int, fade_out_ms: float = 0.0,
        chunk_ends: List[int] | None = None,
    ) -> tuple[bytes, TTSFinishReason]:
        """Collect TTS audio and the terminal generation reason."""
        t_start = self.start_time_map.pop(uid, None)
        chunks = []
        finish_reason: TTSFinishReason = "failed"
        async for ack in self.wait_for_ack(uid):
            if isinstance(ack, TTSAudioReply):
                if ack.audio_data:
                    chunks.append(ack.audio_data)
                if chunk_ends is not None and ack.chunk_end_samples is not None:
                    chunk_ends.append(ack.chunk_end_samples)
                if ack.finished:
                    finish_reason = ack.finish_reason or "failed"
                    break
        audio_data = _apply_fade_out_pcm(b"".join(chunks), fade_out_ms)
        if t_start is not None:
            e2e_s = time.perf_counter() - t_start
            audio_s = len(audio_data) / (44100 * 4)
            logger.info(
                "uid=%d TTS completed (non-stream): E2E=%.3fms, audio=%.2fs, RTF=%.2fx",
                uid, e2e_s * 1000, audio_s,
                audio_s / e2e_s if e2e_s > 0 else 0,
            )
        return audio_data, finish_reason

    def shutdown(self):
        for task in self.cancel_tasks:
            task.cancel()
        self.send_tokenizer.stop()
        self.recv_tokenizer.stop()


_T = TypeVar("_T")


async def _until_disconnect(work: Coroutine[Any, Any, _T], receive: Receive) -> _T:
    async def watch() -> None:
        while (await receive())["type"] != "http.disconnect":
            pass

    task = asyncio.create_task(work)
    watcher = asyncio.create_task(watch())
    try:
        await asyncio.wait((task, watcher), return_when=asyncio.FIRST_COMPLETED)
        if task.done():
            return task.result()
        watcher.result()
        raise ClientDisconnect()
    finally:
        for pending in (task, watcher):
            pending.cancel()
        await asyncio.gather(task, watcher, return_exceptions=True)


class _TTSStreamingResponse(StreamingResponse):
    def __init__(
        self,
        state: FrontendManager,
        uid: int,
        headers: Mapping[str, str],
        *,
        fade_out_ms: float = 0.0,
    ) -> None:
        self._state = state
        self._uid = uid
        self._has_status = (
            "X-TTS-Continuation-Status-URL" in headers or "X-TTS-Audio-Status-URL" in headers
        )
        self._status_headers = {
            key: value for key, value in headers.items()
            if key.startswith(("X-TTS-Continuation-", "X-TTS-Audio-"))
        }
        self._audio = state.stream_tts_audio(uid, fade_out_ms=fade_out_ms)
        super().__init__(
            self._stream_with_status(),
            media_type="audio/pcm",
            headers=headers,
        )

    async def _stream_with_status(self) -> AsyncIterator[bytes]:
        try:
            async for chunk in self._audio:
                yield chunk
        except HTTPException as exc:
            if not self._has_status:
                # The status code can't change once PCM has started. With no
                # status URL, break the HTTP body rather than signal success.
                raise RuntimeError(f"TTS stream failed: {exc.detail}") from exc

    async def stream_response(self, send: Send) -> None:
        # Convert a worker error before headers to an ordinary JSON error response.
        try:
            await self._state.wait_for_tts_start(self._uid, allow_incomplete=self._has_status)
        except HTTPException as exc:
            response = JSONResponse(
                {"detail": exc.detail}, status_code=exc.status_code,
                headers={**self._status_headers, **(exc.headers or {})},
            )
            await send({"type": "http.response.start", "status": response.status_code,
                        "headers": response.raw_headers})
            await send({"type": "http.response.body", "body": response.body})
            return
        await super().stream_response(send)

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        try:
            # Also watch receive on ASGI 2.4+: there may not be another write
            # to notice a disconnect while we wait on a worker.
            await _until_disconnect(self.stream_response(send), receive)
        except ClientDisconnect:
            pass
        except OSError as exc:
            raise ClientDisconnect() from exc
        finally:
            # The body iterator can be suspended or never started on disconnect.
            self._state.abort_user(self._uid)
            await self._audio.aclose()


async def _load_configured_fixed_references(state: FrontendManager, path: Path) -> None:
    from zonos2.tokenizer.textnorm import SERVER_TO_NEMO_LANG

    if state.config.num_tokenizer != 0:
        raise ValueError("Fixed references require --num-tokenizer 0.")
    model_revision = os.getenv("ZONOS2_MODEL_REVISION")
    if not model_revision:
        raise ValueError("Set ZONOS2_MODEL_REVISION when loading fixed references.")
    speakers = await _list_default_speakers(state.config)
    state.fixed_references = load_fixed_references(
        path,
        model_dir=Path(state.config.model_path),
        model_revision=model_revision,
        n_codebooks=state.config.tts_n_codebooks,
        max_seq_len=state.config.max_seq_len,
        languages=SERVER_TO_NEMO_LANG,
        voices=[
            (speaker.speaker_id, speaker.path)
            for speaker in speakers
            if speaker.source_type == "embedding_file"
        ],
    )
    logger.info("Loaded %d fixed TTS references.", len(state.fixed_references))


@asynccontextmanager
async def lifespan(_: FastAPI) -> AsyncIterator[None]:
    try:
        reference_file = os.getenv("ZONOS2_FIXED_REFERENCE_FILE")
        if reference_file:
            await _load_configured_fixed_references(get_global_state(), Path(reference_file))
        yield
    finally:
        if _GLOBAL_STATE is not None:
            _GLOBAL_STATE.shutdown()


app = FastAPI(title="Zonos2 API Server", version="0.0.1", lifespan=lifespan)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
    # A browser on another origin can read only the response headers listed here.
    expose_headers=[
        "X-TTS-Continuation-ID",
        "X-TTS-Continuation-Status-URL",
        "X-TTS-Generation-Status",
        "X-TTS-Audio-Tail-ID",
        "X-TTS-Audio-Status-URL",
        "X-TTS-Fixed-Reference",
    ],
)


@app.get("/")
async def serve_ui():
    """Serve the TTS web UI."""
    if _UI_HTML.exists():
        return FileResponse(
            _UI_HTML,
            media_type="text/html",
            headers={"Cache-Control": "no-store, max-age=0"},
        )
    return {"error": "tts_ui.html not found"}


@app.api_route("/v1", methods=["GET", "POST", "HEAD", "OPTIONS"])
async def v1_root():
    return {"status": "ok"}


@app.get("/v1/models")
async def available_models():
    state = get_global_state()
    return ModelList(data=[ModelCard(id=state.config.model_path, root=state.config.model_path)])


# =============================================================================
# TTS Endpoints
# =============================================================================


@app.post("/v1/audio/speech")
async def create_speech(
    req: OpenAISpeechRequest,
    x_tts_session_id: str | None = Header(default=None, alias="X-TTS-Session-ID"),
):
    """OpenAI-compatible speech endpoint."""
    logger.debug("Received TTS speech request: %s", req.input[:50])
    state = get_global_state()
    try:
        speaker_embedding = await _resolve_speaker_embedding(
            config=state.config,
            session_id=x_tts_session_id,
            speaker_audio_base64=req.speaker_audio_base64,
            speaker_audio_name=req.speaker_audio_name,
            speaker_embedding_base64=req.speaker_embedding_base64,
            speaker_embedding_name=req.speaker_embedding_name,
            speaker_embedding_id=req.speaker_embedding_id,
            speaker_blend_embedding_id_a=req.speaker_blend_embedding_id_a,
            speaker_blend_embedding_id_b=req.speaker_blend_embedding_id_b,
            speaker_blend_t=req.speaker_blend_t,
            legacy_speaker_wav_base64=req.speaker_wav_base64,
        )
        speaker_embedding, speaker_emotion_delta = _apply_request_emotion(
            state.config,
            speaker_embedding,
            speaker_id=req.speaker_embedding_id,
            emotion_enabled=req.emotion_enabled,
            sliders=req.emotion_sliders,
            valence=req.emotion_valence,
            arousal=req.emotion_arousal,
            strength=req.emotion_strength,
        )
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except RuntimeError as exc:
        raise HTTPException(status_code=500, detail=str(exc)) from exc
    try:
        speaking_rate_bucket = _resolve_speaking_rate_bucket(
            state.config,
            speaking_rate_bucket=req.speaking_rate_bucket,
            speaking_rate=req.speaking_rate,
            speed=req.speed if _field_was_set(req, "speed") else None,
            speaking_rate_enabled=req.speaking_rate_enabled,
        )
        max_tokens = _model_tts_max_tokens(state.config)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    uid = state.new_user()

    try:
        await state.send_one(
            TTSTokenizeMsg(
                uid=uid,
                text=req.input,
                sampling_params=TTSSamplingParams(
                    max_tokens=max_tokens,
                    repetition_window=req.repetition_window,
                    repetition_penalty=req.repetition_penalty,
                    repetition_codebooks=req.repetition_codebooks,
                    emotion_cfg_scale=req.emotion_cfg_scale,
                ),
                speaker_embedding=speaker_embedding,
                speaker_emotion_delta=speaker_emotion_delta,
                speaking_rate_bucket=speaking_rate_bucket,
                quality_buckets=_default_quality_buckets(state.config),
            )
        )
    except BaseException:
        state.abort_user(uid)
        raise

    return _TTSStreamingResponse(
        state,
        uid,
        headers={
            "X-Audio-Sample-Rate": "44100",
            "X-Audio-Channels": "1",
            "X-Audio-Format": "float32",
        },
    )


async def _submit_tts_generation(
    state: FrontendManager,
    msg: TTSTokenizeMsg,
    req: TTSGenerateRequest,
    session_id: str | None,
) -> Response:
    headers = {
        "X-Audio-Sample-Rate": "44100",
        "X-Audio-Channels": "1",
        "X-Audio-Format": "float32",
    }
    track_audio = req.defer_audio_tail or req.audio_tail_of is not None
    try:
        if req.continuation_of is not None:
            assert session_id is not None
            state.continuations.hold_parent(msg.uid, req.continuation_of, session_id)
        if req.audio_tail_of is not None:
            assert session_id is not None
            tail = state.continuations.hold_audio_tail(msg.uid, req.audio_tail_of, session_id)
            msg = replace(msg, audio_tail=tail)
        if msg.retain_continuation or track_audio:
            assert session_id is not None
            key = state.continuations.reserve(
                session_id, msg, retain_model=msg.retain_continuation, track_audio=track_audio,
            )
            headers = {
                **headers,
                **(
                    {
                        "X-TTS-Continuation-ID": key,
                        "X-TTS-Continuation-Status-URL": f"/tts/continuations/{key}",
                    }
                    if msg.retain_continuation else {}
                ),
                **({"X-TTS-Audio-Status-URL": f"/tts/audio-tails/{key}"} if track_audio else {}),
                **({"X-TTS-Audio-Tail-ID": key} if req.defer_audio_tail else {}),
            }
        await state.send_one(msg)
    except ContinuationUnavailable as exc:
        state.abort_user(msg.uid)
        raise HTTPException(status_code=exc.status_code, detail=str(exc)) from exc
    except BaseException:
        state.abort_user(msg.uid)
        raise

    if req.stream:
        return _TTSStreamingResponse(
            state,
            msg.uid,
            headers,
            fade_out_ms=req.fade_out_ms,
        )
    try:
        chunk_ends: List[int] | None = [] if req.report_chunk_boundaries else None
        audio_data, finish_reason = await state.wait_for_tts_audio(
            msg.uid, fade_out_ms=req.fade_out_ms, chunk_ends=chunk_ends,
        )
        return Response(
            content=audio_data, media_type="audio/pcm",
            headers={
                **headers, "X-TTS-Generation-Status": finish_reason,
                **(
                    {"X-TTS-Chunk-End-Samples": ",".join(map(str, chunk_ends))}
                    if chunk_ends else {}
                ),
            },
        )
    finally:
        state.abort_user(msg.uid)


@app.get("/tts/continuations/{continuation_id}")
async def tts_continuation_status(
    continuation_id: str,
    response: Response,
    x_tts_session_id: str | None = Header(default=None, alias="X-TTS-Session-ID"),
) -> ContinuationStatus:
    session_id = _normalize_session_id(x_tts_session_id)
    if not session_id:
        raise HTTPException(status_code=400, detail="Continuation requires the X-TTS-Session-ID header.")
    try:
        status = get_global_state().continuations.status(continuation_id, session_id)
    except ContinuationUnavailable as exc:
        raise HTTPException(status_code=exc.status_code, detail=str(exc)) from exc
    response.headers["Cache-Control"] = "no-store"
    return status


def _audio_tail_session(header: str | None) -> str:
    if not (session_id := _normalize_session_id(header)):
        raise HTTPException(400, "Audio tails require the X-TTS-Session-ID header.")
    return session_id


@app.get("/tts/audio-tails/{tail_id}")
async def tts_audio_tail_status(
    tail_id: str,
    response: Response,
    x_tts_session_id: str | None = Header(default=None, alias="X-TTS-Session-ID"),
) -> AudioTailStatus:
    session_id = _audio_tail_session(x_tts_session_id)
    try:
        status = get_global_state().continuations.audio_status(tail_id, session_id)
    except ContinuationUnavailable as exc:
        raise HTTPException(exc.status_code, str(exc)) from exc
    response.headers["Cache-Control"] = "no-store"
    return status


@app.delete("/tts/audio-tails/{tail_id}", status_code=204)
async def tts_discard_audio_tail(
    tail_id: str,
    x_tts_session_id: str | None = Header(default=None, alias="X-TTS-Session-ID"),
) -> Response:
    session_id = _audio_tail_session(x_tts_session_id)
    try:
        get_global_state().continuations.release_audio_tail(tail_id, session_id)
    except ContinuationUnavailable as exc:
        raise HTTPException(exc.status_code, str(exc)) from exc
    return Response(status_code=204)


@app.post("/tts/audio-tails/{tail_id}/finish")
async def tts_finish_audio_tail(
    tail_id: str,
    request: Request,
    x_tts_session_id: str | None = Header(default=None, alias="X-TTS-Session-ID"),
) -> Response:
    session_id = _audio_tail_session(x_tts_session_id)
    state = get_global_state()
    uid = state.new_user()

    async def flush() -> Response:
        tail = state.continuations.hold_audio_tail(uid, tail_id, session_id)
        await state.send_one(TTSFinishAudioMsg(uid, tail))
        pcm, reason = await state.wait_for_tts_audio(uid)
        return Response(pcm, media_type="audio/pcm", headers={
            "X-Audio-Sample-Rate": "44100", "X-Audio-Channels": "1",
            "X-Audio-Format": "float32", "X-TTS-Generation-Status": reason,
            "Cache-Control": "no-store",
        })

    try:
        return await _until_disconnect(flush(), request.receive)
    except ContinuationUnavailable as exc:
        raise HTTPException(exc.status_code, str(exc)) from exc
    except ClientDisconnect:
        return Response(status_code=499)
    finally:
        state.abort_user(uid)


@app.post("/tts/generate")
async def _tts_generate_http(
    req: TTSGenerateRequest,
    request: Request,
    x_tts_session_id: str | None = Header(default=None, alias="X-TTS-Session-ID"),
) -> Response:
    if req.stream:
        return await tts_generate(req, x_tts_session_id)
    try:
        return await _until_disconnect(tts_generate(req, x_tts_session_id), request.receive)
    except ClientDisconnect:
        return Response(status_code=499)  # No client is left to receive it.


async def tts_generate(
    req: TTSGenerateRequest,
    x_tts_session_id: str | None = None,
) -> Response:
    """Simple TTS generation endpoint."""
    logger.debug("Received TTS generate request: %s", req.text[:50])
    state = get_global_state()
    session_id = _normalize_session_id(x_tts_session_id)
    track_audio = req.defer_audio_tail or req.audio_tail_of is not None
    if req.report_chunk_boundaries and req.stream:
        raise HTTPException(400, "report_chunk_boundaries needs stream=false.")
    if (
        req.long_form_chain_strength is not None
        or req.long_form_retry_final_chunk
        or req.long_form_retry_uncommitted_chunks
        or req.long_form_group_end_fallback
    ):
        if req.fixed_reference != "required" or req.long_form_chain_chunks != 3:
            raise HTTPException(400, "Experimental chain controls need a required reference and groups of three.")
        if req.long_form_chain_strength is not None and (
            req.prefix_cfg_scale != 1.0 or req.cfg_scale != 1.0 or req.emotion_cfg_scale != 1.0
        ):
            raise HTTPException(400, "long_form_chain_strength cannot be combined with other guidance.")
    retains = req.retain_continuation or req.retain_as_reference
    if track_audio and req.fade_out_ms != 0:
        raise HTTPException(400, "Audio tail requests do not support fade_out_ms.")
    if req.retain_as_reference and req.continuation_of is not None:
        raise HTTPException(400, "A reference starts a new context. Remove continuation_of.")
    if req.fixed_reference == "required" and (retains or track_audio):
        raise HTTPException(
            400, "A required fixed reference cannot save context or use an audio tail."
        )
    if req.long_form_chain_chunks is not None and req.continuation_of is None:
        if track_audio:
            raise HTTPException(400, "long_form_chain_chunks does not support audio tails.")
        if req.long_form_chain_chunks > 1 and req.long_form_window_chunks < 2:
            raise HTTPException(
                400,
                "long_form_chain_chunks above 1 needs long_form_window_chunks of at least 2.",
            )
    if retains or req.continuation_of is not None or track_audio:
        if not session_id:
            raise HTTPException(
                status_code=400, detail="Continuation requires the X-TTS-Session-ID header."
            )
        if state.config.num_tokenizer != 0:
            raise HTTPException(
                status_code=400,
                detail="Continuation requires --num-tokenizer 0 (shared tokenizer).",
            )
        if not req.text.strip():
            raise HTTPException(status_code=400, detail="Continuation text must not be empty.")
        if (
            # A reference always keeps its one chunk.
            req.retain_continuation and not req.retain_as_reference
            and req.continuation_of is None
            and req.long_form_window_chunks == 1 and not req.long_form_pin_anchor
        ):
            raise HTTPException(
                status_code=400,
                detail=(
                    "To retain continuation context, enable long_form_pin_anchor "
                    "or set long_form_window_chunks to at least 2."
                ),
            )
    if req.continuation_of is not None:
        assert session_id is not None
        try:
            parent = state.continuations.get(req.continuation_of, session_id)
        except ContinuationUnavailable as exc:
            raise HTTPException(status_code=exc.status_code, detail=str(exc)) from exc
        supplied = req.model_dump(exclude_unset=True)
        sampling_fields = set(TTSSamplingParams.__dataclass_fields__) & set(supplied)
        allowed = sampling_fields | {
            "text", "stream", "continuation_of", "retain_continuation", "fade_out_ms",
            "report_chunk_boundaries",
            "audio_tail_of", "defer_audio_tail",
        }
        unsupported = set(supplied) - allowed
        if unsupported:
            raise HTTPException(
                status_code=400,
                detail=(
                    "Continuation inherits voice, language, conditioning, and chunk configuration. "
                    f"Remove these overrides: {', '.join(sorted(unsupported))}."
                ),
            )
        from_reference = (
            parent.continuation_context is not None and parent.continuation_context.reference
        )
        chains = (parent.long_form_chain_chunks or 0) > 1
        if from_reference and req.retain_continuation and not chains:
            # Each clip continues the reference alone, so a clip has no context to pass on.
            raise HTTPException(
                400, "A clip made from a reference cannot save context. Use the reference ID again."
            )
        if parent.long_form_chain_chunks is not None and track_audio:
            raise HTTPException(400, "long_form_chain_chunks does not support audio tails.")
        sampling_updates = {name: supplied[name] for name in sampling_fields}
        if "max_tokens" in sampling_updates:
            try:
                sampling_updates = {
                    **sampling_updates,
                    "max_tokens": _resolve_tts_max_tokens(state.config, req.max_tokens),
                }
            except ValueError as exc:
                raise HTTPException(status_code=400, detail=str(exc)) from exc
        uid = state.new_user()
        msg = replace(
            parent,
            uid=uid,
            text=req.text,
            sampling_params=replace(parent.sampling_params, **sampling_updates),
            retain_continuation=(
                req.retain_continuation if "retain_continuation" in supplied else not from_reference
            ),
            retain_as_reference=False,
            max_prompt_frames=state.config.max_seq_len - 1,
            defer_audio_tail=req.defer_audio_tail,
        )
        return await _submit_tts_generation(state, msg, req, session_id)
    try:
        speaker_embedding = await _resolve_speaker_embedding(
            config=state.config,
            session_id=x_tts_session_id,
            speaker_audio_base64=req.speaker_audio_base64,
            speaker_audio_name=req.speaker_audio_name,
            speaker_embedding_base64=req.speaker_embedding_base64,
            speaker_embedding_name=req.speaker_embedding_name,
            speaker_embedding_id=req.speaker_embedding_id,
            speaker_blend_embedding_id_a=req.speaker_blend_embedding_id_a,
            speaker_blend_embedding_id_b=req.speaker_blend_embedding_id_b,
            speaker_blend_t=req.speaker_blend_t,
            legacy_speaker_wav_base64=req.speaker_wav_base64,
        )
        speaker_embedding, speaker_emotion_delta = _apply_request_emotion(
            state.config,
            speaker_embedding,
            speaker_id=req.speaker_embedding_id,
            emotion_enabled=req.emotion_enabled,
            sliders=req.emotion_sliders,
            valence=req.emotion_valence,
            arousal=req.emotion_arousal,
            strength=req.emotion_strength,
        )
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except RuntimeError as exc:
        raise HTTPException(status_code=500, detail=str(exc)) from exc
    try:
        language = _normalize_tts_request_language(req.language)
        speaking_rate_bucket = _resolve_speaking_rate_bucket(
            state.config,
            speaking_rate_bucket=req.speaking_rate_bucket,
            speaking_rate=req.speaking_rate,
            speed=req.speed,
            speaking_rate_enabled=req.speaking_rate_enabled,
        )
        quality_buckets = _resolve_quality_buckets(
            state.config,
            quality_buckets=req.quality_buckets,
            quality_values=req.quality_values,
            quality_enabled=req.quality_enabled and _model_quality_num_buckets(state.config) > 0,
        )
        max_tokens = _resolve_tts_max_tokens(state.config, req.max_tokens)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    # A request that saves context or uses an audio tail starts its own chain.
    reference = (
        None
        if req.fixed_reference == "off" or retains or track_audio
        else select_fixed_reference(
            state.fixed_references,
            language=language,
            speaker_id=req.speaker_embedding_id,
            seed=req.seed,
            any_seed=req.fixed_reference == "required",
        )
    )
    if req.fixed_reference == "required" and reference is None:
        raise HTTPException(400, "No fixed reference is loaded for this speaker and language.")
    uid = state.new_user()

    msg = TTSTokenizeMsg(
        uid=uid,
        text=req.text,
        language=language,
        text_normalization=req.text_normalization,
        sampling_params=TTSSamplingParams(
            temperature=req.temperature,
            topk=req.topk,
            top_p=req.top_p,
            min_p=req.min_p,
            max_tokens=max_tokens,
            repetition_window=req.repetition_window,
            repetition_penalty=req.repetition_penalty,
            repetition_codebooks=req.repetition_codebooks,
            seed=req.seed,
            emotion_cfg_scale=req.emotion_cfg_scale,
            cfg_scale=req.cfg_scale,
            prefix_cfg_scale=req.prefix_cfg_scale,
        ),
        speaker_embedding=speaker_embedding,
        speaker_emotion_delta=speaker_emotion_delta,
        clean_speaker_background=req.clean_speaker_background,
        accurate_mode=req.accurate_mode,
        speaking_rate_bucket=speaking_rate_bucket,
        quality_buckets=quality_buckets,
        long_form=req.long_form,
        long_form_chunk_chars=req.long_form_chunk_chars,
        long_form_window_chunks=req.long_form_window_chunks,
        long_form_pin_anchor=req.long_form_pin_anchor,
        # Clips made from a reference inherit this. A reference, a clip made from
        # one and the last chunk of a group are complete utterances, so a chunk
        # that stops inside a sentence sounds cut off.
        long_form_split_mode=(
            "sentence"
            if (req.retain_as_reference or req.long_form_chain_chunks is not None)
            and not _field_was_set(req, "long_form_split_mode")
            else req.long_form_split_mode
        ),
        long_form_chain_chunks=req.long_form_chain_chunks,
        long_form_chain_strength=req.long_form_chain_strength,
        long_form_retry_final_chunk=req.long_form_retry_final_chunk,
        long_form_retry_uncommitted_chunks=req.long_form_retry_uncommitted_chunks,
        long_form_group_end_fallback=req.long_form_group_end_fallback,
        retain_continuation=retains,
        retain_as_reference=req.retain_as_reference,
        max_prompt_frames=state.config.max_seq_len - 1 if retains or track_audio else None,
        defer_audio_tail=req.defer_audio_tail,
    )
    if reference is not None:
        msg = replace(
            msg,
            # Without chains each chunk continues the reference alone.
            long_form_window_chunks=(
                max(2, req.long_form_window_chunks)
                if (req.long_form_chain_chunks or 1) > 1
                else 1
            ),
            long_form_pin_anchor=True,
            # A chunk that no later chunk continues ends like a whole utterance,
            # so a chunk that stops inside a sentence sounds cut off.
            long_form_split_mode=(
                req.long_form_split_mode
                if _field_was_set(req, "long_form_split_mode")
                else "sentence"
            ),
            max_prompt_frames=state.config.max_seq_len - 1,
            continuation_context=TTSContinuationContext(
                completed_chunks=1,
                anchor_text=reference.text,
                anchor_codes=[list(row) for row in reference.prompt_codes],
                history_text=[],
                history_codes=[],
                reference=True,
            ),
        )
    response = await _submit_tts_generation(state, msg, req, session_id)
    # A different seed drops an "auto" reference, so tell the client what it got.
    response.headers["X-TTS-Fixed-Reference"] = "applied" if reference is not None else "none"
    return response


@app.post("/tts/speakers")
async def tts_cache_speaker(
    req: TTSSpeakerCacheRequest,
    x_tts_session_id: str | None = Header(default=None, alias="X-TTS-Session-ID"),
):
    """Cache a speaker embedding for later selection in the current session."""
    state = get_global_state()
    try:
        session_id = _require_session_id(x_tts_session_id)
        if not _model_supports_speaker(state.config):
            raise ValueError("Current model does not support speaker embeddings.")

        speaker_audio_base64 = req.speaker_audio_base64 or req.speaker_wav_base64
        direct_source_count = sum(
            bool(value)
            for value in (speaker_audio_base64, req.speaker_embedding_base64)
        )
        if direct_source_count == 0:
            raise ValueError("Provide an audio file or saved embedding file to cache.")
        if direct_source_count > 1:
            raise ValueError(
                "Provide either a reference audio file or a saved embedding file, not both."
            )

        expected_dim = _model_speaker_dim(state.config)
        if speaker_audio_base64:
            audio_name = req.speaker_audio_name
            audio_bytes = _decode_base64_blob(speaker_audio_base64, "speaker_audio_base64")
            preview_wav_bytes = _transcode_audio_bytes_to_wav(audio_bytes)
            wav, sample_rate = _decode_wav_bytes(preview_wav_bytes)
            embedding = await _compute_speaker_embedding_from_waveform(
                wav,
                sample_rate,
                expected_dim=expected_dim,
            )
            entry = await _cache_speaker_reference(
                session_id=session_id,
                label=_default_speaker_label(req.label, audio_name, fallback="Speaker audio"),
                source_type="audio",
                embedding=embedding,
                original_name=audio_name,
                audio_bytes=preview_wav_bytes,
                audio_media_type="audio/wav",
            )
        else:
            embedding_name = req.speaker_embedding_name
            assert req.speaker_embedding_base64 is not None
            embedding = _compute_speaker_embedding_from_file(
                req.speaker_embedding_base64,
                expected_dim=expected_dim,
                speaker_embedding_name=embedding_name,
            )
            entry = await _cache_speaker_reference(
                session_id=session_id,
                label=_default_speaker_label(req.label, embedding_name, fallback="Speaker embedding"),
                source_type="embedding_file",
                embedding=embedding,
                original_name=embedding_name,
            )
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except RuntimeError as exc:
        raise HTTPException(status_code=500, detail=str(exc)) from exc

    return _serialize_cached_speaker(entry)


@app.get("/tts/speakers")
async def tts_list_speakers(
    x_tts_session_id: str | None = Header(default=None, alias="X-TTS-Session-ID"),
):
    """List default disk speakers and cached speakers for the current session."""
    state = get_global_state()
    expected_dim = _model_speaker_dim(state.config)
    default_entries = await _list_default_speakers(state.config)

    entries: list[CachedSpeakerReference] = []
    session_id = _normalize_session_id(x_tts_session_id)
    if session_id is not None:
        entries = await _list_cached_speakers(session_id)

    return {
        "speakers": [
            *[_serialize_default_speaker(entry, expected_dim) for entry in default_entries],
            *[_serialize_cached_speaker(entry) for entry in entries],
        ]
    }


@app.get("/tts/speakers/{speaker_id}/preview")
async def tts_preview_speaker(
    speaker_id: str,
    x_tts_session_id: str | None = Header(default=None, alias="X-TTS-Session-ID"),
):
    """Return the cached reference audio for a speaker, when available."""
    state = get_global_state()
    try:
        default_entry = await _get_default_speaker(state.config, speaker_id)
        if default_entry is not None:
            audio_bytes, media_type = await _default_speaker_preview(default_entry)
            return Response(content=audio_bytes, media_type=media_type)

        session_id = _require_session_id(x_tts_session_id)
        entry = await _get_cached_speaker(session_id, speaker_id)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except RuntimeError as exc:
        raise HTTPException(status_code=500, detail=str(exc)) from exc

    if not entry.audio_bytes:
        raise HTTPException(status_code=404, detail="Cached speaker preview audio is not available.")

    return Response(
        content=entry.audio_bytes,
        media_type=entry.audio_media_type or "audio/wav",
    )


@app.get("/tts/capabilities")
async def tts_capabilities():
    """Return TTS feature flags for the currently loaded model."""
    from zonos2.tokenizer.textnorm import SERVER_TO_NEMO_LANG, normalization_enabled

    state = get_global_state()
    speaking_rate_num_buckets = _model_speaking_rate_num_buckets(state.config)
    quality_num_buckets = _model_quality_num_buckets(state.config)
    fixed_references: dict[str, dict[str, int]] = {}
    for (language, speaker_id), reference in state.fixed_references.items():
        fixed_references.setdefault(language, {})[speaker_id] = reference.seed
    return {
        "text_normalization_enabled": normalization_enabled(),
        "text_norm_languages": list(SERVER_TO_NEMO_LANG),
        "audio_tail_continuation": state.config.num_tokenizer == 0,
        "reference_clips": state.config.num_tokenizer == 0,
        "chain_chunks": state.config.num_tokenizer == 0,
        "fixed_references": fixed_references,
        "speaker_enabled": _model_supports_speaker(state.config),
        "speaker_embedding_dim": _model_speaker_dim(state.config),
        "n_codebooks": int(getattr(state.config.model_config, "n_codebooks", 9)),
        "max_tokens": _model_tts_max_tokens(state.config),
        "speaking_rate_enabled": speaking_rate_num_buckets > 0,
        "speaking_rate_num_buckets": speaking_rate_num_buckets,
        "speaking_rate_buckets": _model_speaking_rate_buckets(state.config),
        "quality_enabled": quality_num_buckets > 0,
        "quality_num_buckets": quality_num_buckets,
        "quality_features": _model_quality_features(state.config),
        "quality_buckets": _model_quality_buckets(state.config),
        "quality_dropout_by_feature": _model_quality_dropout_by_feature(state.config),
        "default_quality_buckets": dict(_DEFAULT_QUALITY_BUCKETS),
        "speaker_background_token_enabled": _model_speaker_background_token_enabled(
            state.config
        ),
        "accurate_mode_token_enabled": _model_accurate_mode_token_enabled(state.config),
        "speaker_audio_upload": True,
        "speaker_embedding_upload": True,
        "speaker_embedding_cache": True,
        "speaker_embedding_blend": True,
        "default_voices_enabled": bool(_default_voice_root(state.config)),
        **_emotion_capabilities(state.config),
    }


def _emotion_capabilities(config: ServerArgs) -> dict:
    """Report which emotion sliders/axes the loaded model exposes."""
    directions = _get_emotion_directions(config) if _model_supports_speaker(config) else None
    if directions is None or directions.is_empty():
        return {"emotion_enabled": False, "emotion_names": [], "emotion_axes": [], "emotion_calibrated": False}
    return {
        "emotion_enabled": True,
        "emotion_names": directions.emotion_names,
        "emotion_axes": directions.axis_names,
        "emotion_calibrated": _get_emotion_calibration(config) is not None,
    }


async def tts_shell():
    """Interactive TTS shell for generating and playing audio."""
    from prompt_toolkit import PromptSession
    from prompt_toolkit.completion import WordCompleter

    commands = [
        "/exit",
        "/save",
        "/play",
        "/temperature",
        "/topk",
        "/repwindow",
        "/reppenalty",
        "/repcodebooks",
    ]
    completer = WordCompleter(commands)
    session = PromptSession("TTS> ", completer=completer)

    # TTS settings
    temperature = 1.15
    topk = 106
    repetition_window = 50
    repetition_penalty = 1.2
    repetition_codebooks = 8
    last_audio: bytes | None = None

    # Try to import sounddevice for audio playback
    try:
        import numpy as np
        import sounddevice as sd

        can_play_audio = True
    except ImportError:
        can_play_audio = False
        print("Note: Install 'sounddevice' to enable audio playback")

    print("TTS Shell - Enter text to generate speech")
    print(
        "Commands: /exit, /save <filename>, /play, /temperature <val>, "
        "/topk <val>, /repwindow <frames>, /reppenalty <val>, "
        "/repcodebooks <count>"
    )
    print()

    try:
        while True:
            cmd = (await session.prompt_async()).strip()
            if cmd == "":
                continue

            if cmd.startswith("/"):
                if cmd == "/exit":
                    return
                elif cmd.startswith("/save"):
                    parts = cmd.split(maxsplit=1)
                    if len(parts) < 2:
                        print("Usage: /save <filename.wav>")
                        continue
                    filename = parts[1]
                    if last_audio is None:
                        print("No audio to save. Generate some speech first.")
                        continue
                    _save_wav(last_audio, filename)
                    print(f"Saved to {filename}")
                    continue
                elif cmd == "/play":
                    if not can_play_audio:
                        print("Audio playback not available. Install 'sounddevice'.")
                        continue
                    if last_audio is None:
                        print("No audio to play. Generate some speech first.")
                        continue
                    audio = np.frombuffer(last_audio, dtype=np.float32)
                    sd.play(audio, samplerate=44100)
                    sd.wait()
                    continue
                elif cmd.startswith("/temperature"):
                    parts = cmd.split()
                    if len(parts) < 2:
                        print(f"Current temperature: {temperature}")
                        continue
                    temperature = float(parts[1])
                    print(f"Temperature set to {temperature}")
                    continue
                elif cmd.startswith("/topk"):
                    parts = cmd.split()
                    if len(parts) < 2:
                        print(f"Current topk: {topk}")
                        continue
                    topk = int(parts[1])
                    print(f"Top-k set to {topk}")
                    continue
                elif cmd.startswith("/repwindow"):
                    parts = cmd.split()
                    if len(parts) < 2:
                        print(f"Current repetition window: {repetition_window}")
                        continue
                    repetition_window = max(int(parts[1]), 0)
                    print(f"Repetition window set to {repetition_window}")
                    continue
                elif cmd.startswith("/reppenalty"):
                    parts = cmd.split()
                    if len(parts) < 2:
                        print(f"Current repetition penalty: {repetition_penalty}")
                        continue
                    repetition_penalty = max(float(parts[1]), 1.0)
                    print(f"Repetition penalty set to {repetition_penalty}")
                    continue
                elif cmd.startswith("/repcodebooks"):
                    parts = cmd.split()
                    if len(parts) < 2:
                        print(f"Current repetition codebooks: {repetition_codebooks}")
                        continue
                    repetition_codebooks = int(parts[1])
                    print(f"Repetition codebooks set to {repetition_codebooks}")
                    continue
                else:
                    print(f"Unknown command: {cmd}")
                    continue

            # Generate TTS
            state = get_global_state()
            uid = state.new_user()

            await state.send_one(
                TTSTokenizeMsg(
                    uid=uid,
                    text=cmd,
                    sampling_params=TTSSamplingParams(
                        temperature=temperature,
                        topk=topk,
                        repetition_window=repetition_window,
                        repetition_penalty=repetition_penalty,
                        repetition_codebooks=repetition_codebooks,
                    ),
                )
            )

            # Collect audio
            print("Generating...", end="", flush=True)
            audio_chunks = []
            async for ack in state.wait_for_ack(uid):
                if isinstance(ack, TTSAudioReply):
                    if ack.audio_data:
                        audio_chunks.append(ack.audio_data)
                        print(".", end="", flush=True)
                    if ack.finished:
                        break

            if audio_chunks:
                last_audio = b"".join(audio_chunks)
                duration = len(last_audio) / (44100 * 4)  # float32 = 4 bytes
                print(f" Done! ({duration:.2f}s)")

                # Auto-play if sounddevice is available
                if can_play_audio:
                    audio = np.frombuffer(last_audio, dtype=np.float32)
                    sd.play(audio, samplerate=44100)
                    sd.wait()
            else:
                print(" No audio generated")

    except EOFError:
        # user pressed Ctrl-D
        pass
    finally:
        print("Exiting TTS shell...")
        await asyncio.sleep(0.1)
        get_global_state().shutdown()
        # then kill all the subprocesses
        import psutil

        parent = psutil.Process()
        for child in parent.children(recursive=True):
            child.kill()


def _save_wav(audio_bytes: bytes, path: str, sample_rate: int = 44100) -> None:
    """Save PCM audio bytes to a WAV file."""
    import wave

    import numpy as np

    audio = np.frombuffer(audio_bytes, dtype=np.float32)
    # Convert to int16 for WAV
    audio_int16 = (audio * 32767).astype(np.int16)

    with wave.open(path, "wb") as f:
        f.setnchannels(1)
        f.setsampwidth(2)  # 16-bit
        f.setframerate(sample_rate)
        f.writeframes(audio_int16.tobytes())


def run_api_server(config: ServerArgs, start_backend: Callable[[], None], run_shell: bool) -> None:
    """
    Run the frontend API server (FastAPI + uvicorn) and wire it to the tokenizer process via ZMQ.

    Args:
        config: Server configuration (host/port, ZMQ IPC addresses, etc).
        start_backend: Callback that launches the backend worker processes (TP schedulers +
            tokenizer/detokenizer).
        run_shell: If True, run an interactive terminal shell instead of starting uvicorn.
    """

    global _GLOBAL_STATE

    if run_shell:
        assert not config.use_dummy_weight, "Shell mode does not support dummy weights."

    host = config.server_host
    port = config.server_port

    assert _GLOBAL_STATE is None, "Global state is already initialized"
    _GLOBAL_STATE = FrontendManager(
        config=config,
        recv_tokenizer=ZmqAsyncPullQueue(
            config.zmq_frontend_addr,
            create=True,
            decoder=BaseFrontendMsg.decoder,
        ),
        send_tokenizer=ZmqAsyncPushQueue(
            config.zmq_tokenizer_addr,
            create=config.frontend_create_tokenizer_link,
            encoder=BaseTokenizerMsg.encoder,
        ),
    )

    # start the backend here
    start_backend()

    logger.info(f"API server is ready to serve on {host}:{port}")
    if not run_shell:
        uvicorn.run(app, host=host, port=port)
    else:
        asyncio.run(tts_shell())
