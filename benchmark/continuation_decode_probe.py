"""Capture the vocoder's actual playback codes and replay them in one DAC call.

Run the diagnostic server with ZONOS2_CAPTURE_CODES_DIR pointing at an empty
local directory. Captures contain generated audio codes; keep them with the
private listening artifacts. This entry point is only for the benchmark pod.

    python -m benchmark.continuation_decode_probe serve <zonos2 server args>
    python -m benchmark.continuation_decode_probe compare codes.json full.f32 full-decode.wav
"""

from __future__ import annotations

import json
import os
import sys
from collections.abc import Sequence
from pathlib import Path

import torch
from zonos2.tokenizer import vocoder

from benchmark.continuation_eval import difference_metrics, write_wav


class RecordingVocoder(vocoder.TTSVocoderManager):
    """Keep the original streaming decode, saving its complete aligned input."""

    def finish(self, uid: int, *, lookahead: Sequence[Sequence[int]] = ()) -> bytes:
        rows = self._frame_buffers.get(uid)
        if rows:
            delay = self.n_codebooks - 1
            frames = min(len(rows), len(rows) + len(lookahead) - delay)
            frames = min(frames, self._eos_frames.get(uid, frames))
            if frames > 0:
                # Playback rows already contain corrections for every earlier
                # join. Merge the final lookahead just as the live flush does.
                aligned_input = [
                    *rows,
                    *self._merge_lookahead(uid, lookahead),
                ][: frames + delay]
                directory = Path(os.environ["ZONOS2_CAPTURE_CODES_DIR"])
                with (directory / f"uid-{uid}.json").open("x", encoding="utf-8") as file:
                    json.dump(
                        {
                            "frames": frames,
                            "hop_length": self.hop_length,
                            "pad_id": self.audio_pad_id,
                            "rows": aligned_input,
                        },
                        file,
                    )
        return super().finish(uid, lookahead=lookahead)


def compare(capture_path: Path, streaming_path: Path, output: Path) -> None:
    capture = json.loads(capture_path.read_text(encoding="utf-8"))
    streaming = streaming_path.read_bytes()
    frames = capture["frames"]
    expected_bytes = frames * capture["hop_length"] * 4
    if len(streaming) != expected_bytes:
        raise ValueError("This capture does not match the length of the incremental PCM.")
    rows = torch.tensor(capture["rows"], dtype=torch.int64, device="cuda")
    codes = vocoder.shear_up(rows, capture["pad_id"])[:frames]
    decoded = vocoder.decode_dac(codes.unsqueeze(0))[0].numpy().tobytes()
    if len(decoded) != expected_bytes:
        raise ValueError("The complete decode has an unexpected length.")
    write_wav(output, decoded)
    print(json.dumps(difference_metrics(streaming, decoded), indent=2))


def main() -> None:
    if len(sys.argv) >= 2 and sys.argv[1] == "serve":
        from zonos2.server import launch_server

        sys.argv = [sys.argv[0], *sys.argv[2:]]
        directory = Path(os.environ["ZONOS2_CAPTURE_CODES_DIR"])
        directory.mkdir(parents=True, exist_ok=False)
        setattr(vocoder, "TTSVocoderManager", RecordingVocoder)
        launch_server()
    elif len(sys.argv) == 5 and sys.argv[1] == "compare":
        compare(*(Path(argument) for argument in sys.argv[2:]))
    else:
        raise SystemExit(__doc__)


if __name__ == "__main__":
    main()
elif __name__ == "__mp_main__" and "ZONOS2_CAPTURE_CODES_DIR" in os.environ:
    # ZONOS2 launches its tokenizer with multiprocessing spawn.
    setattr(vocoder, "TTSVocoderManager", RecordingVocoder)
