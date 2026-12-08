import io
import json
import wave
from array import array
from pathlib import Path
from zipfile import ZipFile

import pytest

from benchmark.export_worker_chunks import FRAME, RATE, export_bundle, sentence_ends


def audio(frames: int, amplitude: int = 0) -> bytes:
    """Whole 10 ms frames of silence or an audible test signal."""
    return array("h", [amplitude, -amplitude] * (frames * FRAME // 2)).tobytes()


def test_release_after_stop_closure_stays_with_preceding_word() -> None:
    left = audio(10, 3000) + audio(5)
    release = audio(1) + audio(4, 1500)
    pcm = left + release + audio(40) + audio(10, 3000)
    aligned = [len(left) // 2, len(pcm) // 2]
    ends = sentence_ends(pcm, aligned)
    # Center of the first 160 ms of silence after the release.
    assert ends == [(len(left) + len(release)) // 2 + 8 * FRAME, aligned[-1]]
    assert sentence_ends(pcm, ends) == ends


@pytest.mark.parametrize(
    ("left", "right"),
    [
        (audio(10, 2000) + audio(12), audio(4, 2000) + audio(25) + audio(6, 2000)),
        (audio(10, 2000), audio(4) + audio(3, 2000) + audio(25) + audio(6, 2000)),
        (audio(10, 2000), audio(3, 2000) + audio(15) + audio(10, 2000)),
        (audio(10, 2000), audio(10, 2000) + audio(40)),
        (audio(1), audio(1, 2000)),
    ],
)
def test_quiet_or_ambiguous_boundaries_stay_put(left: bytes, right: bytes) -> None:
    aligned = [len(left) // 2, (len(left) + len(right)) // 2]
    assert sentence_ends(left + right, aligned) == aligned


@pytest.mark.parametrize("field", ["chunk_end_samples", "worker_chunk_end_samples"])
def test_export_partitions_exact_worker_pcm_and_preserves_transcript(
    tmp_path: Path, field: str
) -> None:
    folder = tmp_path / "english"
    folder.mkdir()
    pcm = audio(10, 2000) + audio(40) + audio(10, 2000)
    with wave.open(str(folder / "worker-stream-24k.wav"), "wb") as wav:
        wav.setparams((1, 2, RATE, 0, "NONE", "not compressed"))
        wav.writeframes(pcm)
    transcript = b"01. The first sentence.\n02. The next sentence.\n"
    (folder / "transcript.txt").write_bytes(transcript)
    aligned = [8 * FRAME, len(pcm) // 2]
    manifest = {"seed": 42, "languages": {"english": {"voice": "test", field: aligned}}}
    (tmp_path / "manifest.json").write_text(json.dumps(manifest))
    output = tmp_path / "share.zip"
    export_bundle(tmp_path, output)
    with ZipFile(output) as archive:
        assert archive.testzip() is None
        info = json.loads(archive.read("manifest.json"))["languages"]["english"]
        assert info["voice"] == "test"
        assert info["aligned_chunk_end_samples"] == aligned
        cut, end = info[field]
        assert cut == 18 * FRAME and end == len(pcm) // 2
        for index, expected in enumerate((pcm[: 2 * cut], pcm[2 * cut :]), 1):
            with wave.open(io.BytesIO(archive.read(f"english/chunks/{index:02}.wav")), "rb") as wav:
                assert (wav.getframerate(), wav.getsampwidth(), wav.getnchannels()) == (RATE, 2, 1)
                assert wav.readframes(wav.getnframes()) == expected
        assert (
            archive.read("english/worker-stream-24k.wav")
            == (folder / "worker-stream-24k.wav").read_bytes()
        )
        assert archive.read("english/transcript.txt") == transcript

    before = output.read_bytes()
    (folder / "transcript.txt").write_text("Only one sentence.\n")
    with pytest.raises(ValueError, match="one transcript line"):
        export_bundle(tmp_path, output)
    assert output.read_bytes() == before
