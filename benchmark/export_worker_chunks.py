"""Re-export a worker listening bundle with sentence cuts in the recorded pauses.

    python -m benchmark.export_worker_chunks EXTRACTED_BUNDLE OUTPUT.zip

The input manifest supplies generation boundaries already aligned to the 24 kHz
worker stream. Only the listening cuts move; the recorded PCM is never processed.
"""

from __future__ import annotations

import argparse
import io
import json
import tempfile
import wave
from array import array
from itertools import pairwise
from pathlib import Path
from typing import Annotated
from zipfile import ZIP_DEFLATED, ZipFile

from pydantic import StringConstraints, TypeAdapter

RATE = 24000
FRAME = RATE // 100  # 10 ms of mono PCM16
ACTIVE_POWER = 32768**2 * 10 ** (-45 / 10)
QUIET_POWER = 32768**2 * 10 ** (-55 / 10)
QUIET_FRAMES = 16  # 160 ms; a short stop closure alone is not a sentence pause

Language = Annotated[str, StringConstraints(pattern=r"^[a-zA-Z][a-zA-Z0-9_-]*$")]


def _power(samples: array[int], start: int) -> float:
    return sum(value * value for value in samples[start : start + FRAME]) / FRAME


def _listening_cut(samples: array[int], previous: int, mark: int, end: int) -> int:
    # Require activity on both sides. A burst after an already quiet boundary
    # could be the next word's onset rather than the previous word's release.
    before = range(mark - FRAME, max(previous, mark - 6 * FRAME) - 1, -FRAME)
    if not any(_power(samples, pos) > ACTIVE_POWER for pos in before):
        return mark
    after = [_power(samples, pos) for pos in range(mark, end - FRAME + 1, FRAME)]
    if not any(power > ACTIVE_POWER for power in after[:3]):
        return mark

    # Search forward at most 250 ms. Leave ambiguous joins alone: we want a
    # sustained quiet interval and evidence of the following utterance after it.
    for i in range(min(26, len(after) - QUIET_FRAMES + 1)):
        if max(after[i : i + QUIET_FRAMES]) >= QUIET_POWER:
            continue
        if not any(
            min(after[j : j + 3]) > ACTIVE_POWER for j in range(i + QUIET_FRAMES, len(after) - 2)
        ):
            return mark
        center = mark + (i + QUIET_FRAMES // 2) * FRAME
        crossings = (
            p
            for p in range(center - RATE // 500, center + RATE // 500 + 1)
            if samples[p - 1] * samples[p] <= 0
        )
        return min(
            crossings,
            key=lambda p: (max(abs(samples[p - 1]), abs(samples[p])), abs(p - center)),
            default=center,
        )
    return mark


def sentence_ends(pcm: bytes, aligned_ends: list[int]) -> list[int]:
    samples: array[int] = array("h", pcm)
    boundaries = [0, *aligned_ends]
    if (
        not aligned_ends
        or aligned_ends[-1] != len(samples)
        or any(start >= end for start, end in pairwise(boundaries))
    ):
        raise ValueError("Sentence markers must increase and end at the last worker sample.")
    neighbors = zip(boundaries[:-2], boundaries[1:-1], boundaries[2:], strict=True)
    cuts = [_listening_cut(samples, previous, mark, end) for previous, mark, end in neighbors]
    return [*cuts, aligned_ends[-1]]


def _export_language(
    archive: ZipFile, folder: Path, language: str, info: dict[str, object]
) -> dict[str, object]:
    recording = (folder / "worker-stream-24k.wav").read_bytes()
    with wave.open(io.BytesIO(recording), "rb") as wav:
        if (wav.getframerate(), wav.getnchannels(), wav.getsampwidth()) != (RATE, 1, 2):
            raise ValueError(f"{language}: expected a mono 24 kHz PCM16 worker WAV.")
        pcm = wav.readframes(wav.getnframes())
        if len(pcm) != 2 * wav.getnframes():
            raise ValueError(f"{language}: truncated worker WAV.")
    # Earlier bundles used worker_chunk_end_samples. Keep their public key.
    field = "chunk_end_samples" if "chunk_end_samples" in info else "worker_chunk_end_samples"
    aligned = TypeAdapter(list[int]).validate_python(
        info.get("aligned_chunk_end_samples", info[field]), strict=True
    )
    ends = sentence_ends(pcm, aligned)
    transcript = (folder / "transcript.txt").read_bytes()
    if len(transcript.decode("utf-8").splitlines()) != len(ends):
        raise ValueError(f"{language}: expected one transcript line per chunk.")
    archive.writestr(f"{language}/worker-stream-24k.wav", recording)
    archive.writestr(f"{language}/transcript.txt", transcript)
    for index, (start, end) in enumerate(pairwise([0, *ends]), 1):
        buffer = io.BytesIO()
        with wave.open(buffer, "wb") as wav:
            wav.setparams((1, 2, RATE, 0, "NONE", "not compressed"))
            wav.writeframes(pcm[2 * start : 2 * end])
        archive.writestr(f"{language}/chunks/{index:02}.wav", buffer.getvalue())
    return {**info, "aligned_chunk_end_samples": aligned, field: ends}


def export_bundle(source: Path, destination: Path) -> None:
    manifest = TypeAdapter(dict[str, object]).validate_json((source / "manifest.json").read_bytes())
    languages = TypeAdapter(dict[Language, dict[str, object]]).validate_python(
        manifest["languages"], strict=True
    )
    if not languages:
        raise ValueError("The manifest contains no languages.")
    with tempfile.TemporaryDirectory(dir=destination.parent) as temp:
        staged = Path(temp) / "bundle.zip"
        with ZipFile(staged, "w", ZIP_DEFLATED) as archive:
            updated = {
                name: _export_language(archive, source / name, name, info)
                for name, info in languages.items()
            }
            manifest = {
                **manifest,
                "languages": updated,
                "boundary_method": (
                    "Aligned generation markers are retained in aligned_chunk_end_samples. "
                    "Where a short tail crosses a marker before a sustained pause, the listening "
                    "cut is moved into that pause. All cuts partition the original worker PCM."
                ),
            }
            archive.writestr("manifest.json", json.dumps(manifest, indent=2) + "\n")
        staged.replace(destination)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path, help="Extracted worker listening bundle")
    parser.add_argument("destination", type=Path, help="Output ZIP")
    args = parser.parse_args()
    export_bundle(args.source, args.destination)
