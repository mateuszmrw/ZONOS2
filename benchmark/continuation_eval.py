"""Repeatable listening experiment against the Python /tts/generate server.

Run with the project environment, or just Python >=3.10 and Pydantic >=2.
No loudness normalization, crossfade, or silence insertion is applied to the audio.

Modes:
  independent  each sentence on its own, with no shared context
  rolling      each response is the context for the next request
  pinned       like rolling, and the first sentence stays in every context
  single       one long-form request for the whole passage
  fixed        the first response is the context for every later sentence
  reference    like fixed, but the first response is saved as a reference: it ends
               like a complete utterance, and every later sentence starts after silence
  reference-chain
               the first response is saved as a reference and each response is the
               context for the next request; with --server-chain N the server goes
               back to the reference alone after every N sentences
  pinned-tail  pinned, and the server carries each ending into the next response
  fixed-tail   fixed, and the server carries each ending into the next response

By default the server's trailing-silence control is off for every request, as in the
earlier runs. Then the model ends a sentence before its last sound has died away, and
independent requests retain (but never reuse) context so that every mode ends the same way.
With --quality-conditioning the control is on, as it is for an ordinary request. Then
the server decides which sentences end like a complete utterance, and independent
requests are ordinary requests.

Options that change what a linked request continues or how it is guided:
  --anchor-sentences N   the first response holds N sentences, not one
  --chain-length N       a chained mode goes back to the first response after N linked
                         sentences, so that a change in the voice cannot build up
  --server-chain N       the server does the same by itself (long_form_chain_chunks):
                         the request only ever continues the response before it
  --fixed-reference X    how the server uses a saved speech reference of the speaker
  --prefix-cfg-scale X   guidance on linked requests relative to the earlier audio;
                         below 1 the earlier audio counts for less
  --speaker-cfg-scale X  guidance on linked requests toward the speaker embedding
  --speed X, --quality-bucket FEATURE=INDEX
                         conditioning that the first request sets and every linked
                         request inherits
  --temperature, --topk, --min-p, --repetition-penalty
                         sampling of the first request, which linked requests inherit
Guidance is never sent with the first request, so the first response stays the same.

Each run also records where the speech pauses, how loud each sentence is, how long
each sentence takes for its length, how the samples step where sentences meet, whether
a sentence starts with sound, and whether a sentence ends while it still sounds.
"""

from __future__ import annotations

import argparse
import base64
import hashlib
import json
import math
import random
import statistics
import sys
import time
import uuid
import wave
from array import array
from collections.abc import Sequence
from itertools import groupby
from pathlib import Path
from typing import Any, Literal
from urllib.error import HTTPError
from urllib.request import Request, urlopen

from pydantic import BaseModel, ConfigDict, Field, HttpUrl, field_validator

Mode = Literal[
    "independent",
    "rolling",
    "pinned",
    "single",
    "fixed",
    "reference",
    "reference-chain",
    "pinned-tail",
    "fixed-tail",
]
MODES: tuple[Mode, ...] = (
    "independent",
    "rolling",
    "pinned",
    "single",
    "fixed",
    "reference",
    "reference-chain",
    "pinned-tail",
    "fixed-tail",
)
# Each response is the model context for the next request.
CHAINED: frozenset[Mode] = frozenset({"rolling", "pinned", "pinned-tail", "reference-chain"})
# The first response is the model context for every later request.
FIXED: frozenset[Mode] = frozenset({"fixed", "reference", "fixed-tail"})
# The first response is saved as a reference, so it ends like a complete utterance.
REFERENCE: frozenset[Mode] = frozenset({"reference", "reference-chain"})
# The server holds each ending and plays it at the start of the next response.
TAILED: frozenset[Mode] = frozenset({"pinned-tail", "fixed-tail"})
# The first request pins its sentence.
PINNED: frozenset[Mode] = frozenset(
    {"pinned", "single", "fixed", "reference", "reference-chain", "pinned-tail", "fixed-tail"}
)
# These pairs should produce the same audio tokens. Any difference comes from decoding.
COMPARISONS: tuple[tuple[Mode, Mode], ...] = (
    ("pinned", "single"),
    ("pinned-tail", "single"),
    ("pinned", "pinned-tail"),
    ("fixed", "fixed-tail"),
    # With the same --server-chain, one long-form request groups its sentences the same way.
    ("reference-chain", "single"),
)
SAMPLE_RATE = 44100
FRAME_SECONDS = 0.02  # resolution of the pause and level measurements
JOIN_SECONDS = 0.01  # audio on each side of a join that sets the typical sample step
EDGE_SECONDS = 0.01  # resolution of the measurements at the start and end of a sentence
EDGE_LIMIT_SECONDS = 1.0  # how far after a join the start of a sentence is examined
START_SECONDS = 0.05  # audio after a join that is compared with the first join


class Corpus(BaseModel):
    model_config = ConfigDict(frozen=True)

    sentences: tuple[str, ...] = Field(min_length=2, max_length=64)

    @field_validator("sentences")
    @classmethod
    def validate_sentences(cls, sentences: tuple[str, ...]) -> tuple[str, ...]:
        if any(not text.strip() or text != text.strip() for text in sentences):
            raise ValueError("Each corpus line must contain one nonempty, stripped sentence.")
        maximum = max(map(len, sentences))
        if any(len(a) + len(b) + 1 <= maximum for a, b in zip(sentences, sentences[1:])):
            raise ValueError("Adjacent sentences would merge in the single-request comparison.")
        return sentences

    @property
    def chunk_chars(self) -> int:
        return max(map(len, self.sentences))


class Settings(BaseModel):
    model_config = ConfigDict(frozen=True)

    base_url: HttpUrl = HttpUrl("http://127.0.0.1:1919")
    seeds: tuple[int, ...] = (42, 123, 2026)
    modes: tuple[Mode, ...] = MODES
    language: str = "en_us"
    text_normalization: bool = False
    temperature: float = Field(default=1.15, gt=0, allow_inf_nan=False)
    topk: int = Field(default=106, ge=1)
    min_p: float = Field(default=0.18, ge=0, le=1, allow_inf_nan=False)
    # 1.0 turns the penalty for repeated audio tokens off.
    repetition_penalty: float = Field(default=1.2, gt=0, allow_inf_nan=False)
    max_tokens: int = Field(default=1200, ge=1)
    request_timeout: float = Field(default=300, gt=0, allow_inf_nan=False)
    # A frame quieter than this counts as silence.
    silence_gate_dbfs: float = Field(default=-45.0, lt=0, allow_inf_nan=False)
    # Shorter gaps inside speech are stops between sounds, not pauses.
    min_pause_seconds: float = Field(default=0.2, gt=0, allow_inf_nan=False)
    # A sentence is slow when it takes this many times the median time per character.
    slow_clip_ratio: float = Field(default=1.5, gt=1, allow_inf_nan=False)
    # A sentence whose final 10 ms is louder than this ends while it still sounds.
    sounding_end_dbfs: float = Field(default=-40.0, lt=0, allow_inf_nan=False)
    # Keep the server's trailing-silence control on, as an ordinary request does.
    quality_conditioning: bool = False
    # Guidance on linked requests. 1.0 is off. Any other value makes the server run a
    # second, paired generation for the sentence.
    prefix_cfg_scale: float = Field(default=1.0, allow_inf_nan=False)
    speaker_cfg_scale: float = Field(default=1.0, allow_inf_nan=False)
    # Conditioning that the first request sets and every linked request inherits.
    # The speed is a multiple of the model's neutral speaking rate.
    speed: float | None = Field(default=None, gt=0, allow_inf_nan=False)
    quality_buckets: dict[str, int] = Field(default_factory=dict)
    # Sentences in the first response. Linked requests keep that response in context.
    anchor_sentences: int = Field(default=1, ge=1)
    # A chained mode goes back to the first response after this many linked sentences.
    # 0 never goes back.
    chain_length: int = Field(default=0, ge=0)
    # The server goes back by itself: the first request sends this as
    # long_form_chain_chunks, and a linked request continues the response before it.
    # 0 leaves the setting out.
    server_chain: int = Field(default=0, ge=0)
    long_form_window_chunks: int = Field(default=2, ge=2)
    chain_strength: float | None = Field(default=None, gt=0, lt=1)
    retry_final_chunk: bool = False
    group_end_fallback: bool = False
    # How the server uses a saved speech reference of the speaker.
    fixed_reference: Literal["auto", "required", "off"] = "auto"

    @field_validator("quality_buckets")
    @classmethod
    def validate_quality_buckets(cls, buckets: dict[str, int]) -> dict[str, int]:
        if any(not name or index < 0 for name, index in buckets.items()):
            raise ValueError("Each quality bucket needs a feature name and an index of 0 or more.")
        return buckets


class SpeakerReply(BaseModel):
    id: str = Field(min_length=1)


class AudioTailReply(BaseModel):
    finish_reason: str | None = None
    audio_tail_pending: bool = False


class Speech(BaseModel):
    """Where audio is louder than the silence gate. Times are whole frames."""

    model_config = ConfigDict(frozen=True)

    speech_seconds: float
    speech_level_dbfs: float | None
    leading_silence_seconds: float
    trailing_silence_seconds: float
    pause_count: int
    pause_seconds: float
    longest_pause_seconds: float
    pauses_at_least_1s: int
    pauses_at_least_2s: int


class Clip(BaseModel):
    """One sentence cut from the joined track."""

    model_config = ConfigDict(frozen=True)

    text_chars: int
    duration_seconds: float
    seconds_per_char: float
    speech: Speech


class RenderFailure(RuntimeError):
    """An expected generation failure with its partial audio preserved."""

    def __init__(self, result: dict[str, Any]) -> None:
        super().__init__(str(result["error"]))
        self.result = result


def read_corpus(path: Path) -> Corpus:
    return Corpus(sentences=tuple(path.read_text(encoding="utf-8").splitlines()))


def response_texts(corpus: Corpus, settings: Settings, mode: Mode) -> tuple[str, ...]:
    """The text of each request. The first one can hold more than one sentence."""
    if mode == "single":
        return (" ".join(corpus.sentences),)
    anchor = settings.anchor_sentences
    return (" ".join(corpus.sentences[:anchor]), *corpus.sentences[anchor:])


def continues_first(settings: Settings, mode: Mode, index: int) -> bool:
    """Tell whether a request continues the first response and not the previous one."""
    if index == 0:
        return False
    if mode in FIXED:
        return True
    return (
        mode in CHAINED and settings.chain_length > 0 and (index - 1) % settings.chain_length == 0
    )


def request_body(
    settings: Settings,
    corpus: Corpus,
    mode: Mode,
    seed: int,
    index: int,
    speaker_id: str,
    continuation_id: str | None,
    audio_tail_id: str | None = None,
) -> dict[str, Any]:
    texts = response_texts(corpus, settings, mode)
    final = index == len(texts) - 1
    tail: dict[str, Any] = {}
    if mode in TAILED:
        if index > 0 and not audio_tail_id:
            raise ValueError("The previous response did not return an audio tail ID.")
        tail = {
            **({"audio_tail_of": audio_tail_id} if index > 0 else {}),
            "defer_audio_tail": not final,
        }
    if mode in CHAINED | FIXED and index > 0:
        if not continuation_id:
            raise ValueError("The previous response did not return a continuation ID.")
        return {
            "text": texts[index],
            "stream": False,
            "continuation_of": continuation_id,
            # The server saves a response only when the next request continues it.
            "retain_continuation": (
                mode in CHAINED and not final and not continues_first(settings, mode, index + 1)
            ),
            **(
                {"prefix_cfg_scale": settings.prefix_cfg_scale}
                if settings.prefix_cfg_scale != 1.0
                else {}
            ),
            **(
                {"cfg_scale": settings.speaker_cfg_scale}
                if settings.speaker_cfg_scale != 1.0
                else {}
            ),
            **tail,
        }
    return {
        "text": texts[index],
        "stream": False,
        **({"report_chunk_boundaries": True} if mode == "single" else {}),
        "retain_continuation": (
            mode != "single"
            and not final
            # With the trailing-silence control on, an independent request is an ordinary one.
            and not (mode == "independent" and settings.quality_conditioning)
        ),
        **({"retain_as_reference": True} if mode in REFERENCE else {}),
        **({"long_form_chain_chunks": settings.server_chain} if settings.server_chain else {}),
        **(
            {"long_form_chain_strength": settings.chain_strength}
            if settings.chain_strength is not None
            else {}
        ),
        **({"long_form_retry_final_chunk": True} if settings.retry_final_chunk else {}),
        **({"long_form_group_end_fallback": True} if settings.group_end_fallback else {}),
        **(
            {"fixed_reference": settings.fixed_reference}
            if settings.fixed_reference != "auto"
            else {}
        ),
        "speaker_embedding_id": speaker_id,
        "language": settings.language,
        "text_normalization": settings.text_normalization,
        "quality_enabled": settings.quality_conditioning,
        **(
            {"speaking_rate_enabled": True, "speed": settings.speed}
            if settings.speed is not None
            else {}
        ),
        **(
            # An explicit set replaces the server's default, so keep that default in it.
            {"quality_buckets": {"trailing_silence_s": 3, **settings.quality_buckets}}
            if settings.quality_buckets
            else {}
        ),
        "temperature": settings.temperature,
        "topk": settings.topk,
        "top_p": 0.0,
        "min_p": settings.min_p,
        "max_tokens": settings.max_tokens,
        "repetition_window": 50,
        "repetition_penalty": settings.repetition_penalty,
        "repetition_codebooks": 8,
        "seed": seed,
        "cfg_scale": 1.0,
        "emotion_cfg_scale": 1.0,
        "prefix_cfg_scale": 1.0,
        "fade_out_ms": 0.0,
        "long_form": mode == "single",
        "long_form_chunk_chars": corpus.chunk_chars,
        "long_form_split_mode": "sentence",
        "long_form_window_chunks": settings.long_form_window_chunks,
        "long_form_pin_anchor": mode in PINNED,
        **tail,
    }


def _checked_key(key: str, name: str) -> str:
    # Server-issued keys are 32 lowercase hex digits. Do not follow arbitrary URLs.
    if len(key) != 32 or any(ch not in "0123456789abcdef" for ch in key):
        raise ValueError(f"Invalid {name} ID.")
    return key


class Client:
    def __init__(self, settings: Settings) -> None:
        self.settings = settings
        self.session_id = uuid.uuid4().hex

    def _url(self, path: str) -> str:
        return f"{str(self.settings.base_url).rstrip('/')}{path}"

    def post(self, path: str, body: dict[str, Any]) -> tuple[bytes, dict[str, str]]:
        request = Request(
            self._url(path),
            data=json.dumps(body).encode(),
            headers={"Content-Type": "application/json", "X-TTS-Session-ID": self.session_id},
        )
        try:
            with urlopen(request, timeout=self.settings.request_timeout) as response:
                return response.read(), {
                    key.lower(): value for key, value in response.headers.items()
                }
        except HTTPError as exc:
            raise RuntimeError(
                f"HTTP {exc.code}: {exc.read(2048).decode(errors='replace')}"
            ) from exc

    def _get_status(self, path: str, name: str) -> dict[str, Any]:
        request = Request(self._url(path), headers={"X-TTS-Session-ID": self.session_id})
        try:
            with urlopen(request, timeout=self.settings.request_timeout) as response:
                value = json.load(response)
        except HTTPError as exc:
            raise RuntimeError(f"{name.capitalize()} status HTTP {exc.code}.") from exc
        if not isinstance(value, dict):
            raise ValueError(f"Missing {name} status.")
        return value

    def cache_voice(self, voice: Path) -> str:
        if voice.is_symlink() or voice.suffix.lower() not in (".mp3", ".wav", ".flac"):
            raise ValueError("Use a regular MP3, WAV, or FLAC reference file.")
        data, _ = self.post(
            "/tts/speakers",
            {
                "label": voice.stem,
                "speaker_audio_name": voice.name,
                "speaker_audio_base64": base64.b64encode(voice.read_bytes()).decode("ascii"),
            },
        )
        return SpeakerReply.model_validate_json(data).id

    def continuation_status(self, key: str) -> dict[str, Any]:
        return self._get_status(
            f"/tts/continuations/{_checked_key(key, 'continuation')}", "continuation"
        )

    def audio_tail_status(self, key: str) -> AudioTailReply:
        return AudioTailReply.model_validate(
            self._get_status(f"/tts/audio-tails/{_checked_key(key, 'audio tail')}", "audio tail")
        )

    def finish_audio_tail(self, key: str) -> bytes:
        """Return the ending that the server holds. The server keeps the tail."""
        pcm, headers = self.post(f"/tts/audio-tails/{_checked_key(key, 'audio tail')}/finish", {})
        if headers.get("x-tts-generation-status") != "complete":
            raise ValueError("The server did not finish the audio tail.")
        validate_audio(pcm, headers, allow_empty=True)
        return pcm

    def delete_audio_tail(self, key: str) -> None:
        request = Request(
            self._url(f"/tts/audio-tails/{_checked_key(key, 'audio tail')}"),
            headers={"X-TTS-Session-ID": self.session_id},
            method="DELETE",
        )
        try:
            with urlopen(request, timeout=self.settings.request_timeout):
                pass
        except HTTPError as exc:
            raise RuntimeError(f"Audio tail delete HTTP {exc.code}.") from exc


def release_audio_tails(client: Client, *keys: str | None) -> None:
    """Free the tails that the track no longer needs. An unreleased tail expires on its own."""
    for key in keys:
        if key is not None:
            try:
                client.delete_audio_tail(key)
            except (RuntimeError, ValueError, OSError):
                pass


def samples(pcm: bytes) -> array[float]:
    if sys.byteorder != "little":
        raise ValueError("This experiment expects a little-endian machine.")
    if not pcm or len(pcm) % 4:
        raise ValueError("Expected nonempty float32 PCM.")
    values: array[float] = array("f", pcm)
    if any(not math.isfinite(value) for value in values):
        raise ValueError("Audio contains NaN or infinite samples.")
    return values


def validate_audio(pcm: bytes, headers: dict[str, str], *, allow_empty: bool = False) -> None:
    expected = {
        "x-audio-sample-rate": "44100",
        "x-audio-channels": "1",
        "x-audio-format": "float32",
    }
    if any(headers.get(key) != value for key, value in expected.items()):
        raise ValueError(f"Unexpected PCM format: {headers}")
    # The server can hold a whole short response in the audio tail.
    if pcm or not allow_empty:
        samples(pcm)


def internal_chunk_ends(header: str | None, sample_count: int) -> tuple[int, ...]:
    """Validate opt-in long-form markers against the actual PCM length."""
    if header is None:
        return ()
    try:
        ends = tuple(int(value) for value in header.split(","))
    except ValueError as exc:
        raise ValueError("Invalid internal chunk boundaries.") from exc
    if (
        not ends
        or ends[-1] != sample_count
        or any(start >= end for start, end in zip((0, *ends), ends))
    ):
        raise ValueError("Invalid internal chunk boundaries for this PCM.")
    return ends


def write_wav(path: Path, pcm: bytes) -> None:
    values = samples(pcm)
    encoded = array("h", (round(max(-1.0, min(1.0, value)) * 32767) for value in values))
    path.parent.mkdir(parents=True, exist_ok=True)
    with wave.open(str(path), "wb") as output:
        output.setnchannels(1)
        output.setsampwidth(2)
        output.setframerate(SAMPLE_RATE)
        output.writeframes(encoded.tobytes())


def audio_metrics(pcm: bytes) -> dict[str, float | int]:
    values = samples(pcm)
    rms = math.sqrt(math.fsum(value * value for value in values) / len(values))
    return {
        "duration_seconds": len(values) / SAMPLE_RATE,
        "rms_dbfs": 20 * math.log10(max(rms, 1e-12)),
        "peak": max(map(abs, values)),
        "clipped_samples": sum(abs(value) > 1 for value in values),
    }


def _frames(seconds: float) -> int:
    return math.ceil(seconds / FRAME_SECONDS - 1e-9)


def frame_levels(values: Sequence[float]) -> tuple[float, ...]:
    """Level of each whole frame in dBFS. A shorter last frame is left out."""
    size = round(SAMPLE_RATE * FRAME_SECONDS)
    return tuple(
        10 * math.log10(max(sum(v * v for v in values[start : start + size]) / size, 1e-24))
        for start in range(0, len(values) - size + 1, size)
    )


def speech_metrics(values: Sequence[float], settings: Settings) -> Speech:
    levels = frame_levels(values)
    voiced = [level > settings.silence_gate_dbfs for level in levels]
    if not any(voiced):
        silence = round(len(levels) * FRAME_SECONDS, 2)
        return Speech(
            speech_seconds=0.0,
            speech_level_dbfs=None,
            leading_silence_seconds=silence,
            trailing_silence_seconds=silence,
            pause_count=0,
            pause_seconds=0.0,
            longest_pause_seconds=0.0,
            pauses_at_least_1s=0,
            pauses_at_least_2s=0,
        )
    first = voiced.index(True)
    last = len(voiced) - 1 - voiced[::-1].index(True)
    gaps = [sum(1 for _ in run) for flag, run in groupby(voiced[first : last + 1]) if not flag]
    pauses = [gap for gap in gaps if gap >= _frames(settings.min_pause_seconds)]
    power = statistics.fmean(10 ** (level / 10) for level, flag in zip(levels, voiced) if flag)
    return Speech(
        speech_seconds=round(sum(voiced) * FRAME_SECONDS, 2),
        speech_level_dbfs=round(10 * math.log10(power), 2),
        leading_silence_seconds=round(first * FRAME_SECONDS, 2),
        trailing_silence_seconds=round((len(voiced) - 1 - last) * FRAME_SECONDS, 2),
        pause_count=len(pauses),
        pause_seconds=round(sum(pauses) * FRAME_SECONDS, 2),
        longest_pause_seconds=round(max(pauses, default=0) * FRAME_SECONDS, 2),
        pauses_at_least_1s=sum(gap >= _frames(1.0) for gap in pauses),
        pauses_at_least_2s=sum(gap >= _frames(2.0) for gap in pauses),
    )


def join_metrics(values: Sequence[float], cut: int) -> dict[str, float | None]:
    """Compare the sample step where two sentences meet with the steps around it."""
    if not 0 < cut < len(values):
        raise ValueError("A join must lie inside the audio.")
    span = round(SAMPLE_RATE * JOIN_SECONDS)
    start = max(0, cut - span)
    near = values[start : cut + span]
    steps = [abs(after - before) for before, after in zip(near, near[1:])]
    at_join = cut - start - 1
    others = [*steps[:at_join], *steps[at_join + 1 :]]
    typical = math.sqrt(sum(step * step for step in others) / len(others)) if others else 0.0
    rms = math.sqrt(sum(value * value for value in near) / len(near))
    return {
        "time_seconds": cut / SAMPLE_RATE,
        "sample_jump": steps[at_join],
        # Near 1 the join steps like the audio around it. A click steps much further.
        "click_ratio": steps[at_join] / typical if typical > 0 else None,
        # A low level means that the sentences meet in silence.
        "level_dbfs": 20 * math.log10(max(rms, 1e-12)),
    }


def _level_dbfs(block: Sequence[float]) -> float:
    if not block:
        return -240.0
    return 10 * math.log10(max(sum(value * value for value in block) / len(block), 1e-24))


def edge_metrics(values: Sequence[float], cut: int, settings: Settings) -> dict[str, float]:
    """Describe how one sentence ends and how the next one starts.

    A sentence that the model generates as a continuation of other audio can start by
    finishing the last sound of that audio: a short sound, a pause, then the sentence.
    A sentence can also end at the model's end signal before its last sound has died away.
    """
    step = round(SAMPLE_RATE * EDGE_SECONDS)
    count = min(round(EDGE_LIMIT_SECONDS / EDGE_SECONDS), (len(values) - cut) // step)
    loud = [
        _level_dbfs(values[cut + index * step : cut + (index + 1) * step])
        > settings.silence_gate_dbfs
        for index in range(count)
    ]
    sound = next((index for index, flag in enumerate(loud) if not flag), len(loud))
    quiet = next((index for index, flag in enumerate(loud[sound:]) if flag), len(loud) - sound)
    return {
        # Level of the final 10 ms of the sentence.
        "end_level_dbfs": _level_dbfs(values[max(0, cut - step) : cut]),
        # Sound that the next sentence starts with, and the quiet that follows that sound.
        "sound_after_seconds": round(sound * EDGE_SECONDS, 2),
        "quiet_after_seconds": round(quiet * EDGE_SECONDS, 2),
    }


def start_similarity(
    values: Sequence[float], cuts: Sequence[int], settings: Settings
) -> list[float | None]:
    """Compare the sound that follows each join with the first such sound.

    Near 1 the same sound follows every join. That happens when every sentence starts
    by finishing the same earlier audio. Near 0 the starts are unrelated.

    A start below the silence gate has no sound to compare and gets no value. Two
    silences always look alike, so they would count as the same sound.
    """
    width = round(SAMPLE_RATE * START_SECONDS)
    starts = [values[cut : cut + width] for cut in cuts]
    sounding = [_level_dbfs(start) > settings.silence_gate_dbfs for start in starts]
    if True not in sounding:
        return [None] * len(cuts)
    base = sounding.index(True)
    first = starts[base]

    def compare(other: Sequence[float]) -> float | None:
        size = min(len(first), len(other))
        scale = math.sqrt(sum(a * a for a in first[:size]) * sum(b * b for b in other[:size]))
        product = sum(a * b for a, b in zip(first[:size], other[:size]))
        return product / scale if scale > 0 else None

    return [
        compare(start) if index > base and loud else None
        for index, (start, loud) in enumerate(zip(starts, sounding))
    ]


def join_summary(boundaries: Sequence[dict[str, Any]], settings: Settings) -> dict[str, Any]:
    """Count the joins where a sentence starts with sound or ends while it still sounds.

    Both are faults where each sentence is its own clip. In the chained modes the next
    response carries the previous sentence on, so sound across a join is expected there.
    """
    similar = [b["start_similarity"] for b in boundaries if b["start_similarity"] is not None]
    return {
        "count": len(boundaries),
        "starts_with_sound": sum(b["sound_after_seconds"] > 0 for b in boundaries),
        "ends_while_sounding": sum(
            b["end_level_dbfs"] > settings.sounding_end_dbfs for b in boundaries
        ),
        "median_start_similarity": statistics.median(similar) if similar else None,
    }


def clip_metrics(
    values: Sequence[float], cuts: Sequence[int], texts: Sequence[str], settings: Settings
) -> tuple[Clip, ...]:
    return tuple(
        Clip(
            text_chars=len(text),
            duration_seconds=(end - start) / SAMPLE_RATE,
            seconds_per_char=(end - start) / SAMPLE_RATE / len(text),
            speech=speech_metrics(values[start:end], settings),
        )
        for start, end, text in zip((0, *cuts), cuts, texts)
    )


def consistency_metrics(clips: Sequence[Clip], settings: Settings) -> dict[str, Any]:
    """Compare the sentences of one run with each other."""
    rates = [clip.seconds_per_char for clip in clips]
    typical = statistics.median(rates)
    levels = [clip.speech.speech_level_dbfs for clip in clips]
    known = [level for level in levels if level is not None]
    later = [level for level in levels[1:] if level is not None]
    first = levels[0]
    return {
        "median_seconds_per_char": typical,
        # Numbered from one, like the chunk files.
        "slow_clips": [
            number
            for number, rate in enumerate(rates, start=1)
            if rate > settings.slow_clip_ratio * typical
        ],
        "longest_pause_in_a_clip_seconds": max(clip.speech.longest_pause_seconds for clip in clips),
        "clip_level_range_db": round(max(known) - min(known), 2) if known else None,
        # Only the first sentence starts without earlier audio in the linked modes.
        "first_clip_level_offset_db": (
            round(first - statistics.median(later), 2) if first is not None and later else None
        ),
    }


def difference_metrics(left: bytes, right: bytes) -> dict[str, Any]:
    """Compare two tracks that should hold the same audio tokens."""
    a, b = samples(left), samples(right)
    if len(a) != len(b):
        return {"same_length": False, "length_difference_samples": len(a) - len(b)}
    differences = array("f", (abs(x - y) for x, y in zip(a, b)))
    largest = max(differences)
    rms = math.sqrt(sum(value * value for value in differences) / len(differences))
    return {
        "same_length": True,
        "identical": largest == 0,
        "max_difference": largest,
        "max_difference_time_seconds": differences.index(largest) / SAMPLE_RATE,
        "rms_difference_dbfs": 20 * math.log10(max(rms, 1e-12)),
    }


def record_failure(
    directory: Path,
    *,
    seed: int,
    mode: Mode,
    expected: int,
    records: Sequence[dict[str, Any]],
    partial: bytes,
    error: str,
    finish: str | None,
    body: dict[str, Any],
) -> RenderFailure:
    if partial:
        (directory / "partial.f32").write_bytes(partial)
        write_wav(directory / "partial.wav", partial)
    failure = {
        "seed": seed,
        "mode": mode,
        "status": "failed",
        "completed_chunks": len(records),
        "expected_chunks": expected,
        "error": error,
        "finish_reason": finish,
        "failed_request": body,
        "first_response_sha256": records[0]["sha256"] if records else None,
        "partial_audio": audio_metrics(partial) if partial else None,
    }
    (directory / "failure.json").write_text(json.dumps(failure, indent=2), encoding="utf-8")
    return RenderFailure(failure)


def render(
    client: Client,
    settings: Settings,
    corpus: Corpus,
    mode: Mode,
    seed: int,
    speaker_id: str,
    output: Path,
) -> dict[str, Any]:
    directory = output / f"seed-{seed}" / mode
    directory.mkdir(parents=True, exist_ok=True)
    texts = response_texts(corpus, settings, mode)
    count = len(texts)
    tailed = mode in TAILED
    segments: tuple[bytes, ...] = ()
    records: tuple[dict[str, Any], ...] = ()
    cuts: tuple[int, ...] = ()  # sample where each response ends in the joined track
    first_id: str | None = None  # the context that the first response saved
    continuation_id: str | None = None  # the context that the previous response saved
    tail_id = None
    held = b""  # the ending that the server still holds for the last accepted response
    internal_cuts: tuple[int, ...] = ()
    for index in range(count):
        deferred = tailed and index < count - 1
        context_id = first_id if continues_first(settings, mode, index) else continuation_id
        body = request_body(settings, corpus, mode, seed, index, speaker_id, context_id, tail_id)
        started = time.perf_counter()
        failed_pcm = b""
        finish = None
        new_tail = None
        new_held = b""
        try:
            pcm, headers = client.post("/tts/generate", body)
            elapsed = time.perf_counter() - started
            finish = headers.get("x-tts-generation-status")
            if pcm or finish == "complete":
                validate_audio(pcm, headers, allow_empty=deferred)
            if finish != "complete":
                failed_pcm = pcm
                raise ValueError(f"Chunk {index + 1}: {finish or 'missing generation status'}.")
            if mode == "single":
                internal_cuts = internal_chunk_ends(
                    headers.get("x-tts-chunk-end-samples"),
                    len(pcm) // 4,
                )
            new_context = headers.get("x-tts-continuation-id")
            if body["retain_continuation"] and not new_context:
                raise ValueError("Missing retained-context ID; refusing an invalid comparison.")
            if new_context and mode in CHAINED | FIXED:
                state = client.continuation_status(new_context)
                if state.get("usable") is not True:
                    failed_pcm = pcm
                    raise ValueError(
                        f"Chunk {index + 1}: {state.get('error') or 'unusable context'}."
                    )
            if deferred:
                new_tail = headers.get("x-tts-audio-tail-id")
                if not new_tail:
                    failed_pcm = pcm
                    raise ValueError("Missing audio tail ID; refusing an invalid comparison.")
                tail = client.audio_tail_status(new_tail)
                if tail.finish_reason != "complete" or not tail.audio_tail_pending:
                    failed_pcm = pcm
                    raise ValueError(f"Chunk {index + 1}: the server kept no audio tail.")
                # The sentence ends after the held ending. The next response plays it.
                new_held = client.finish_audio_tail(new_tail)
        except (RuntimeError, ValueError, OSError) as exc:
            release_audio_tails(client, tail_id, new_tail)
            # A failed tail response starts with the held ending, so do not add it twice.
            partial = b"".join((*segments, failed_pcm or held))
            if failed_pcm:
                write_wav(directory / "chunks" / f"{index + 1:02}-INCOMPLETE.wav", failed_pcm)
            raise record_failure(
                directory,
                seed=seed,
                mode=mode,
                expected=count,
                records=records,
                partial=partial,
                error=str(exc),
                finish=finish,
                body=body,
            ) from exc
        release_audio_tails(client, tail_id)
        if index == 0:
            first_id = new_context
        if mode in CHAINED:
            continuation_id = new_context
        tail_id, held = new_tail, new_held
        segments = (*segments, pcm)
        cuts = (*cuts, (sum(map(len, segments)) + len(held)) // 4)
        records = (
            *records,
            {
                "request": body,
                "elapsed_seconds": elapsed,
                "sha256": hashlib.sha256(pcm).hexdigest(),
                "audio": audio_metrics(pcm) if pcm else None,
                **({"held_samples": len(held) // 4} if tailed else {}),
            },
        )
        if pcm:
            # A tail response is not one sentence. Its sentence files are cut below.
            folder = "responses" if tailed else "chunks"
            write_wav(directory / folder / f"{index + 1:02}.wav", pcm)
        (directory / "requests.json").write_text(json.dumps(records, indent=2), encoding="utf-8")
        print(
            f"seed={seed} mode={mode} chunk={index + 1}/{count} seconds={elapsed:.2f}", flush=True
        )
    full = b"".join(segments)
    values = samples(full)
    (directory / "full.f32").write_bytes(full)
    write_wav(directory / "full.wav", full)
    # Each held ending must fit in the audio that follows it.
    cuts_fit = cuts[-1] == len(values) and all(a <= b for a, b in zip(cuts, cuts[1:]))
    joins = tuple(cut for cut in cuts[:-1] if 0 < cut < len(values)) if cuts_fit else ()
    clips = clip_metrics(values, cuts, texts, settings) if cuts_fit and count > 1 else ()
    if tailed and cuts_fit:
        for index, (start, end) in enumerate(zip((0, *cuts), cuts), start=1):
            if end > start:
                write_wav(directory / "chunks" / f"{index:02}.wav", full[4 * start : 4 * end])
    internal_chunks = []
    for index, (start, end) in enumerate(zip((0, *internal_cuts), internal_cuts), start=1):
        pcm = full[4 * start : 4 * end]
        write_wav(directory / "internal_chunks" / f"{index:02}.wav", pcm)
        internal_chunks.append(
            {
                "end_sample": end,
                "audio": audio_metrics(pcm),
                "speech": speech_metrics(samples(pcm), settings).model_dump(),
            }
        )
    for index, cut in enumerate(joins, start=1):
        width = SAMPLE_RATE * 2
        write_wav(
            directory / "joins" / f"{index:02}.wav",
            full[4 * max(0, cut - width) : 4 * (cut + width)],
        )
    boundaries = [
        {
            **join_metrics(values, cut),
            **edge_metrics(values, cut, settings),
            "start_similarity": same,
        }
        for cut, same in zip(joins, start_similarity(values, joins, settings))
    ]
    result = {
        "seed": seed,
        "mode": mode,
        "status": "complete",
        "completed_chunks": len(records),
        "expected_chunks": count,
        "audio": audio_metrics(full),
        "speech": speech_metrics(values, settings).model_dump(),
        "elapsed_seconds": sum(record["elapsed_seconds"] for record in records),
        "sha256": hashlib.sha256(full).hexdigest(),
        "first_response_sha256": records[0]["sha256"],
        # One long-form response does not say where its sentences end.
        "sentence_ends_known": cuts_fit and count > 1,
        "boundaries": boundaries,
        "joins": join_summary(boundaries, settings) if boundaries else None,
        "clips": [clip.model_dump() for clip in clips],
        "internal_chunks": internal_chunks,
        "consistency": consistency_metrics(clips, settings) if clips else None,
    }
    (directory / "summary.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
    return result


def same_first_response_modes(settings: Settings) -> frozenset[str]:
    """Modes whose first response should be the same audio."""
    different: set[str] = {
        "single",
        # A tail response leaves out the ending that the server holds.
        *TAILED,
        # A reference ends like a complete utterance.
        *REFERENCE,
    }
    if settings.quality_conditioning:
        # An ordinary request also ends like a complete utterance.
        different.add("independent")
    return frozenset(MODES) - different


def first_chunk_matches(
    results: Sequence[dict[str, Any]], seed: int, settings: Settings | None = None
) -> bool | None:
    """Tell whether the modes that send the same first request got the same audio."""
    comparable = same_first_response_modes(settings or Settings())
    hashes = [
        result["first_response_sha256"]
        for result in results
        if result["seed"] == seed
        and result["mode"] in comparable
        and result.get("first_response_sha256") is not None
    ]
    return len(set(hashes)) == 1 if len(hashes) >= 2 else None


def compare_modes(directory: Path, complete: Sequence[str]) -> list[dict[str, Any]]:
    return [
        {
            "left": left,
            "right": right,
            **difference_metrics(
                (directory / left / "full.f32").read_bytes(),
                (directory / right / "full.f32").read_bytes(),
            ),
        }
        for left, right in COMPARISONS
        if left in complete and right in complete
    ]


def summary_line(result: dict[str, Any]) -> str:
    speech = result["speech"]
    consistency = result["consistency"] or {}
    clicks = [
        join["click_ratio"] for join in result["boundaries"] if join["click_ratio"] is not None
    ]
    joins = result.get("joins")
    similar = joins["median_start_similarity"] if joins else None
    return (
        f"seed={result['seed']} mode={result['mode']}"
        f" seconds={result['audio']['duration_seconds']:.1f}"
        f" speech={speech['speech_seconds']:.1f}"
        f" longest_pause={speech['longest_pause_seconds']:.2f}"
        f" pauses_at_least_2s={speech['pauses_at_least_2s']}"
        f" level_dbfs={speech['speech_level_dbfs']}"
        f" slow_clips={consistency.get('slow_clips', 'n/a')}"
        f" worst_click_ratio={f'{max(clicks):.1f}' if clicks else 'n/a'}"
        + (
            f" starts_with_sound={joins['starts_with_sound']}/{joins['count']}"
            f" ends_while_sounding={joins['ends_while_sounding']}/{joins['count']}"
            f" same_start_sound={'n/a' if similar is None else f'{similar:.2f}'}"
            if joins
            else " starts_with_sound=n/a ends_while_sounding=n/a same_start_sound=n/a"
        )
    )


def main() -> None:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--base-url", default="http://127.0.0.1:1919")
    parser.add_argument(
        "--corpus", type=Path, default=Path(__file__).with_name("continuation_english.txt")
    )
    parser.add_argument("--voice", type=Path, help="audio file of the voice to upload")
    parser.add_argument(
        "--speaker-id",
        help="ID of a speaker that the server already has, in place of --voice",
    )
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--seeds", type=int, nargs="+", default=[42, 123, 2026])
    parser.add_argument("--modes", choices=MODES, nargs="+", default=list(MODES))
    parser.add_argument("--language", default="en_us")
    parser.add_argument("--text-normalization", action="store_true")
    parser.add_argument(
        "--quality-conditioning",
        action="store_true",
        help="keep the server's trailing-silence control on, as an ordinary request does",
    )
    parser.add_argument("--max-tokens", type=int, default=1200)
    # Sampling of the first request. Linked requests inherit it.
    parser.add_argument("--temperature", type=float, default=1.15)
    parser.add_argument("--topk", type=int, default=106)
    parser.add_argument("--min-p", type=float, default=0.18)
    parser.add_argument(
        "--repetition-penalty",
        type=float,
        default=1.2,
        help="penalty for repeated audio tokens (1.0 is off)",
    )
    parser.add_argument(
        "--anchor-sentences",
        type=int,
        default=1,
        help="number of sentences in the first response",
    )
    parser.add_argument(
        "--chain-length",
        type=int,
        default=0,
        help="a chained mode goes back to the first response after this many linked sentences",
    )
    parser.add_argument(
        "--server-chain",
        type=int,
        default=0,
        help="group size that the server uses to go back to the first response by itself",
    )
    parser.add_argument(
        "--long-form-window-chunks",
        type=int,
        default=2,
        help="new chunk plus recent context chunks; 3 can keep both earlier chunks in a group",
    )
    parser.add_argument(
        "--fixed-reference",
        choices=("auto", "required", "off"),
        default="auto",
        help="how the server uses a saved speech reference of the speaker",
    )
    parser.add_argument(
        "--chain-strength",
        type=float,
        help="blend in-group conditioning against the saved reference alone",
    )
    parser.add_argument(
        "--retry-final-chunk",
        action="store_true",
        help="buffer the final chained chunk and retry from the reference on a frame-limit failure",
    )
    parser.add_argument(
        "--group-end-fallback",
        action="store_true",
        help="check the third chunk in each group and retry once on a large level change or long pause",
    )
    parser.add_argument(
        "--prefix-cfg-scale",
        type=float,
        default=1.0,
        help="guidance on linked requests relative to the earlier audio (1.0 is off)",
    )
    parser.add_argument(
        "--speaker-cfg-scale",
        type=float,
        default=1.0,
        help="guidance on linked requests toward the speaker embedding (1.0 is off)",
    )
    parser.add_argument(
        "--speed",
        type=float,
        default=None,
        help="speaking-rate conditioning, as a multiple of the model's neutral rate",
    )
    parser.add_argument(
        "--quality-bucket",
        action="append",
        default=[],
        metavar="FEATURE=INDEX",
        help="quality conditioning for one feature; needs --quality-conditioning",
    )
    args = parser.parse_args()
    if any("=" not in item for item in args.quality_bucket):
        parser.error("--quality-bucket takes FEATURE=INDEX")
    try:
        settings = Settings.model_validate(
            {
                "base_url": args.base_url,
                "seeds": args.seeds,
                "modes": args.modes,
                "language": args.language,
                "text_normalization": args.text_normalization,
                "quality_conditioning": args.quality_conditioning,
                "max_tokens": args.max_tokens,
                "temperature": args.temperature,
                "topk": args.topk,
                "min_p": args.min_p,
                "repetition_penalty": args.repetition_penalty,
                "anchor_sentences": args.anchor_sentences,
                "chain_length": args.chain_length,
                "server_chain": args.server_chain,
                "long_form_window_chunks": args.long_form_window_chunks,
                "chain_strength": args.chain_strength,
                "retry_final_chunk": args.retry_final_chunk,
                "group_end_fallback": args.group_end_fallback,
                "fixed_reference": args.fixed_reference,
                "prefix_cfg_scale": args.prefix_cfg_scale,
                "speaker_cfg_scale": args.speaker_cfg_scale,
                "speed": args.speed,
                "quality_buckets": dict(item.split("=", 1) for item in args.quality_bucket),
            }
        )
    except ValueError as exc:
        parser.error(str(exc))
    if len(set(settings.seeds)) != len(settings.seeds) or len(set(settings.modes)) != len(
        settings.modes
    ):
        parser.error("seeds and modes must be distinct")
    if settings.quality_buckets and not settings.quality_conditioning:
        parser.error("--quality-bucket needs --quality-conditioning")
    if (settings.chain_length or settings.anchor_sentences > 1) and any(
        mode == "single" or mode in TAILED for mode in settings.modes
    ):
        parser.error("--chain-length and --anchor-sentences do not apply to single or tail modes")
    if (args.voice is None) == (args.speaker_id is None):
        parser.error("give exactly one of --voice and --speaker-id")
    if settings.server_chain and (
        settings.chain_length or any(mode in TAILED for mode in settings.modes)
    ):
        parser.error("--server-chain does not combine with --chain-length or tail modes")
    if "reference-chain" in settings.modes and settings.server_chain < 2:
        parser.error("reference-chain needs --server-chain of at least 2")
    if (
        settings.chain_strength is not None
        or settings.retry_final_chunk
        or settings.group_end_fallback
    ) and (
        settings.modes != ("single",)
        or settings.server_chain != 3
        or settings.fixed_reference != "required"
    ):
        parser.error(
            "experimental controls need --modes single --server-chain 3 --fixed-reference required"
        )
    corpus = read_corpus(args.corpus)
    if settings.anchor_sentences >= len(corpus.sentences):
        parser.error("--anchor-sentences must leave at least one sentence to continue")
    args.output.mkdir(parents=True, exist_ok=False)
    metadata = {
        "settings": settings.model_dump(mode="json"),
        "corpus": corpus.model_dump(mode="json"),
        "corpus_sha256": hashlib.sha256(args.corpus.read_bytes()).hexdigest(),
        "voice_sha256": (
            hashlib.sha256(args.voice.read_bytes()).hexdigest() if args.voice is not None else None
        ),
        "speaker_id": args.speaker_id,
        "runner_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        "comparison": (
            "The trailing-silence control is on. The server decides which sentences end "
            "like a complete utterance, and independent requests are ordinary requests."
            if settings.quality_conditioning
            else "The trailing-silence control is off. Independent requests retain but "
            "never reuse context, so every mode ends a sentence the same way."
        ),
        "metrics_warning": (
            "Levels, pauses, pace, and sample steps are diagnostics, "
            "not perceptual voice-similarity scores."
        ),
    }
    (args.output / "experiment.json").write_text(json.dumps(metadata, indent=2), encoding="utf-8")
    client = Client(settings)
    speaker_id = args.speaker_id or client.cache_voice(args.voice)
    results: tuple[dict[str, Any], ...] = ()
    for index, seed in enumerate(settings.seeds):
        # Rotate execution order so each mode is not always first/last.
        modes = settings.modes
        order = modes[index % len(modes) :] + modes[: index % len(modes)]
        for mode in order:
            try:
                result = render(client, settings, corpus, mode, seed, speaker_id, args.output)
                print(summary_line(result), flush=True)
            except RenderFailure as exc:
                result = exc.result
                print(f"seed={seed} mode={mode} FAILED: {exc}", flush=True)
            results = (*results, result)
            (args.output / "results.json").write_text(
                json.dumps(results, indent=2), encoding="utf-8"
            )
        (args.output / f"seed-{seed}" / "determinism.json").write_text(
            json.dumps(
                {
                    "same_first_chunk_across_request_modes": first_chunk_matches(
                        results, seed, settings
                    )
                },
                indent=2,
            ),
            encoding="utf-8",
        )
        complete_modes = [
            result["mode"]
            for result in results
            if result["seed"] == seed and result["status"] == "complete"
        ]
        (args.output / f"seed-{seed}" / "comparisons.json").write_text(
            json.dumps(compare_modes(args.output / f"seed-{seed}", complete_modes), indent=2),
            encoding="utf-8",
        )
        blind_modes = random.Random(seed).sample(complete_modes, k=len(complete_modes))
        mapping = {f"sample-{i + 1}": mode for i, mode in enumerate(blind_modes)}
        blind = args.output / f"seed-{seed}" / "blind"
        blind.mkdir(parents=True, exist_ok=True)
        for name, mode in mapping.items():
            (blind / f"{name}.wav").write_bytes((blind.parent / mode / "full.wav").read_bytes())
        (blind / "answer-key.json").write_text(json.dumps(mapping, indent=2), encoding="utf-8")
    complete = sum(result["status"] == "complete" for result in results)
    outcome = {
        "status": "complete" if complete == len(results) else "partial",
        "attempted": len(results),
        "complete": complete,
        "failed": len(results) - complete,
        "all_requested_attempted": len(results) == len(settings.seeds) * len(settings.modes),
    }
    (args.output / "outcome.json").write_text(json.dumps(outcome, indent=2), encoding="utf-8")
    if complete == 0:
        raise RuntimeError("All generation modes failed; inspect the per-mode failure records.")


if __name__ == "__main__":
    main()
