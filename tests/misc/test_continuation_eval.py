"""CPU-only checks for the listening experiment; no model or CUDA imports."""

from __future__ import annotations

import json
import math
import struct
import wave
from array import array
from collections.abc import Iterator, Sequence
from pathlib import Path
from typing import Any

import pytest
from pydantic import ValidationError

from benchmark.continuation_eval import (
    MODES,
    TAILED,
    AudioTailReply,
    Client,
    Clip,
    Corpus,
    Mode,
    RenderFailure,
    Settings,
    Speech,
    audio_metrics,
    clip_metrics,
    compare_modes,
    consistency_metrics,
    continues_first,
    difference_metrics,
    edge_metrics,
    first_chunk_matches,
    join_metrics,
    join_summary,
    read_corpus,
    render,
    request_body,
    response_texts,
    samples,
    speech_metrics,
    start_similarity,
    summary_line,
    validate_audio,
    write_wav,
)

CORPUS = Path(__file__).resolve().parents[2] / "benchmark" / "continuation_english.txt"
HEADERS = {
    "x-audio-sample-rate": "44100",
    "x-audio-channels": "1",
    "x-audio-format": "float32",
    "x-tts-generation-status": "complete",
}
THREE = Corpus(
    sentences=(
        "The first sentence is short.",
        "The second keeps the voice.",
        "The third one does as well.",
    )
)


def _key(number: int) -> str:
    return f"{number:032x}"


def _pcm(values: Sequence[float]) -> bytes:
    return array("f", values).tobytes()


def _tone(seconds: float, amplitude: float) -> list[float]:
    return [
        amplitude * math.sin(2 * math.pi * 220 * index / 44100)
        for index in range(round(seconds * 44100))
    ]


def _frames(path: Path) -> int:
    with wave.open(str(path), "rb") as audio:
        return audio.getnframes()


def test_fixture_is_twelve_separate_sentence_chunks() -> None:
    corpus = read_corpus(CORPUS)
    assert len(corpus.sentences) == 12
    assert corpus.chunk_chars == max(map(len, corpus.sentences))
    assert all(text[-1] in ".?" for text in corpus.sentences)


@pytest.mark.parametrize("mode", MODES)
def test_requests_keep_initial_conditions_fixed(mode: str) -> None:
    corpus = read_corpus(CORPUS)
    settings = Settings()
    body = request_body(settings, corpus, mode, 42, 0, "voice", None)  # type: ignore[arg-type]
    assert body["seed"] == 42
    assert body["speaker_embedding_id"] == "voice"
    assert body["prefix_cfg_scale"] == body["cfg_scale"] == 1.0
    assert body["text_normalization"] is False
    assert body["quality_enabled"] is False
    assert "continuation_of" not in body
    assert body["long_form"] == (mode == "single")


@pytest.mark.parametrize("mode", ["rolling", "pinned"])
def test_linked_request_inherits_every_setting_and_finishes_chain(mode: str) -> None:
    corpus = read_corpus(CORPUS)
    body = request_body(Settings(), corpus, mode, 42, 11, "voice", "parent")  # type: ignore[arg-type]
    assert body == {
        "text": corpus.sentences[-1],
        "stream": False,
        "continuation_of": "parent",
        "retain_continuation": False,
    }
    with pytest.raises(ValueError, match="continuation ID"):
        request_body(Settings(), corpus, mode, 42, 1, "voice", None)  # type: ignore[arg-type]


def test_independent_requests_match_trim_but_never_reuse_prefix() -> None:
    corpus = read_corpus(CORPUS)
    body = request_body(Settings(), corpus, "independent", 42, 1, "voice", "unused")
    assert body["retain_continuation"] is True
    assert "continuation_of" not in body


def test_reject_corpus_that_would_change_chunk_boundaries() -> None:
    with pytest.raises(ValidationError, match="merge"):
        Corpus(sentences=("Short.", "Tiny.", "A much longer sentence would merge the short ones."))
    with pytest.raises(ValidationError):
        Corpus(sentences=(" ", "Other."))


@pytest.mark.parametrize("pcm", [b"", b"bad", struct.pack("<f", float("nan"))])
def test_reject_malformed_pcm(pcm: bytes) -> None:
    with pytest.raises(ValueError):
        samples(pcm)


def test_pcm_format_and_metrics(tmp_path: Path) -> None:
    pcm = struct.pack("<4f", 0.0, 0.5, -0.5, 1.25)
    headers = {
        "x-audio-sample-rate": "44100",
        "x-audio-channels": "1",
        "x-audio-format": "float32",
    }
    validate_audio(pcm, headers)
    with pytest.raises(ValueError, match="PCM format"):
        validate_audio(pcm, {**headers, "x-audio-sample-rate": "24000"})
    # Only a response whose ending the server holds may be empty.
    validate_audio(b"", headers, allow_empty=True)
    with pytest.raises(ValueError, match="nonempty"):
        validate_audio(b"", headers)
    assert audio_metrics(pcm)["clipped_samples"] == 1
    assert join_metrics(samples(pcm + struct.pack("<f", 0.25)), 4)["sample_jump"] == 1
    path = tmp_path / "audio.wav"
    write_wav(path, pcm)
    with wave.open(str(path), "rb") as result:
        assert result.getnframes() == 4
        assert result.getframerate() == 44100
        assert result.getsampwidth() == 2
        assert struct.unpack("<4h", result.readframes(4)) == (0, 16384, -16384, 32767)


def test_generation_failure_preserves_partial_audio(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    settings = Settings()
    client = Client(settings)
    pcm = struct.pack("<4f", 0.0, 0.1, -0.1, 0.0)
    headers = {
        "x-audio-sample-rate": "44100",
        "x-audio-channels": "1",
        "x-audio-format": "float32",
        "x-tts-continuation-id": "parent",
        "x-tts-generation-status": "complete",
    }
    responses: Iterator[tuple[bytes, dict[str, str]] | RuntimeError] = iter(
        [(pcm, headers), RuntimeError("HTTP 409: incomplete generation")]
    )

    def post(path: str, body: dict[str, Any]) -> tuple[bytes, dict[str, str]]:
        value = next(responses)
        if isinstance(value, RuntimeError):
            raise value
        return value

    monkeypatch.setattr(client, "post", post)
    monkeypatch.setattr(client, "continuation_status", lambda key: {"usable": True})
    with pytest.raises(RenderFailure) as error:
        render(client, settings, read_corpus(CORPUS), "rolling", 42, "voice", tmp_path)
    assert error.value.result["status"] == "failed"
    assert error.value.result["completed_chunks"] == 1
    directory = tmp_path / "seed-42" / "rolling"
    assert (directory / "partial.f32").read_bytes() == pcm
    assert (directory / "partial.wav").exists()
    assert (directory / "failure.json").exists()
    assert not (directory / "full.wav").exists()


def test_successful_render_is_marked_complete(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    settings = Settings()
    client = Client(settings)
    pcm = struct.pack("<4f", 0.0, 0.1, -0.1, 0.0)

    def post(path: str, body: dict[str, Any]) -> tuple[bytes, dict[str, str]]:
        return pcm, {
            "x-audio-sample-rate": "44100",
            "x-audio-channels": "1",
            "x-audio-format": "float32",
            "x-tts-continuation-id": "parent",
            "x-tts-generation-status": "complete",
        }

    monkeypatch.setattr(client, "post", post)
    monkeypatch.setattr(client, "continuation_status", lambda key: {"usable": True})
    corpus = Corpus(sentences=("The first sentence is short.", "The second keeps the voice."))
    result = render(client, settings, corpus, "pinned", 42, "voice", tmp_path)
    assert result["status"] == "complete"
    assert result["completed_chunks"] == 2
    assert (tmp_path / "seed-42" / "pinned" / "full.f32").read_bytes() == pcm + pcm


def test_frame_limit_is_preserved_but_not_counted_as_complete(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    settings = Settings(language="ru")
    client = Client(settings)
    pcm = struct.pack("<f", 0.25)

    def post(path: str, body: dict[str, Any]) -> tuple[bytes, dict[str, str]]:
        assert body["language"] == "ru"
        return pcm, {
            "x-audio-sample-rate": "44100",
            "x-audio-channels": "1",
            "x-audio-format": "float32",
            "x-tts-continuation-id": "unusable",
            "x-tts-generation-status": "frame_limit",
        }

    monkeypatch.setattr(client, "post", post)
    with pytest.raises(RenderFailure, match="frame_limit") as error:
        render(client, settings, read_corpus(CORPUS), "rolling", 42, "voice", tmp_path)
    assert error.value.result["completed_chunks"] == 0
    assert (tmp_path / "seed-42/rolling/chunks/01-INCOMPLETE.wav").is_file()
    assert (tmp_path / "seed-42/rolling/partial.f32").read_bytes() == pcm


def test_fixed_requests_always_continue_from_the_reference() -> None:
    corpus = read_corpus(CORPUS)
    for index in (1, 11):
        assert request_body(Settings(), corpus, "fixed", 42, index, "voice", "reference") == {
            "text": corpus.sentences[index],
            "stream": False,
            "continuation_of": "reference",
            "retain_continuation": False,
        }


@pytest.mark.parametrize("mode", sorted(TAILED))
def test_tail_requests_link_audio_apart_from_model_context(mode: Mode) -> None:
    corpus = read_corpus(CORPUS)
    first = request_body(Settings(), corpus, mode, 42, 0, "voice", None)
    assert first["defer_audio_tail"] is True and "audio_tail_of" not in first
    assert first["retain_continuation"] is True and first["fade_out_ms"] == 0.0
    assert request_body(Settings(), corpus, mode, 42, 5, "voice", "context", "tail") == {
        "text": corpus.sentences[5],
        "stream": False,
        "continuation_of": "context",
        "retain_continuation": mode == "pinned-tail",
        "audio_tail_of": "tail",
        "defer_audio_tail": True,
    }
    last = request_body(Settings(), corpus, mode, 42, 11, "voice", "context", "tail")
    assert last["defer_audio_tail"] is False and last["retain_continuation"] is False
    with pytest.raises(ValueError, match="audio tail ID"):
        request_body(Settings(), corpus, mode, 42, 1, "voice", "context")


def test_reference_mode_saves_a_reference_and_reuses_it() -> None:
    corpus = read_corpus(CORPUS)
    first = request_body(Settings(), corpus, "reference", 42, 0, "voice", None)
    assert first["retain_as_reference"] is True and first["retain_continuation"] is True
    assert "retain_as_reference" not in request_body(
        Settings(), corpus, "fixed", 42, 0, "voice", None
    )
    for index in (1, 11):
        assert request_body(Settings(), corpus, "reference", 42, index, "voice", "saved") == {
            "text": corpus.sentences[index],
            "stream": False,
            "continuation_of": "saved",
            "retain_continuation": False,
        }


def test_quality_conditioning_keeps_the_trailing_silence_control_on() -> None:
    corpus = read_corpus(CORPUS)
    off, on = Settings(), Settings(quality_conditioning=True)
    for mode in MODES:
        assert request_body(off, corpus, mode, 42, 0, "voice", None)["quality_enabled"] is False
        assert request_body(on, corpus, mode, 42, 0, "voice", None)["quality_enabled"] is True
    # With the control on, an independent request is an ordinary request and saves nothing.
    assert request_body(off, corpus, "independent", 42, 1, "voice", None)["retain_continuation"]
    assert not request_body(on, corpus, "independent", 42, 1, "voice", None)["retain_continuation"]
    assert request_body(on, corpus, "pinned", 42, 0, "voice", None)["retain_continuation"]


def test_guidance_is_sent_with_linked_requests_only() -> None:
    corpus = read_corpus(CORPUS)
    settings = Settings(prefix_cfg_scale=0.8, speaker_cfg_scale=1.5)
    # The first response has no earlier audio, and it must stay the same take.
    first = request_body(settings, corpus, "pinned", 42, 0, "voice", None)
    assert first["prefix_cfg_scale"] == first["cfg_scale"] == 1.0
    assert request_body(settings, corpus, "pinned", 42, 3, "voice", "parent") == {
        "text": corpus.sentences[3],
        "stream": False,
        "continuation_of": "parent",
        "retain_continuation": True,
        "prefix_cfg_scale": 0.8,
        "cfg_scale": 1.5,
    }
    # A scale that is off is left out.
    only_prefix = Settings(prefix_cfg_scale=0.8)
    linked = request_body(only_prefix, corpus, "fixed", 42, 3, "voice", "parent")
    assert linked["prefix_cfg_scale"] == 0.8 and "cfg_scale" not in linked


def test_delivery_conditioning_is_set_by_the_first_request() -> None:
    corpus = read_corpus(CORPUS)
    settings = Settings(
        quality_conditioning=True,
        speed=1.0,
        quality_buckets={"estimated_bandlimit_hz": 3, "lufs": 7},
    )
    first = request_body(settings, corpus, "pinned", 42, 0, "voice", None)
    assert first["speaking_rate_enabled"] is True and first["speed"] == 1.0
    # An explicit set replaces the server's default, so the default is kept in it.
    assert first["quality_buckets"] == {
        "trailing_silence_s": 3,
        "estimated_bandlimit_hz": 3,
        "lufs": 7,
    }
    # A linked request inherits the conditioning. The server rejects it there.
    linked = request_body(settings, corpus, "pinned", 42, 1, "voice", "parent")
    assert set(linked) == {"text", "stream", "continuation_of", "retain_continuation"}
    plain = request_body(Settings(), corpus, "pinned", 42, 0, "voice", None)
    assert not {"speaking_rate_enabled", "speed", "quality_buckets"} & set(plain)
    with pytest.raises(ValidationError):
        Settings(quality_buckets={"lufs": -1})


def test_sampling_settings_are_set_by_the_first_request() -> None:
    corpus = read_corpus(CORPUS)
    default = request_body(Settings(), corpus, "pinned", 42, 0, "voice", None)
    # Without options the sampling is the server's own default.
    assert (default["temperature"], default["topk"], default["min_p"]) == (1.15, 106, 0.18)
    assert default["repetition_penalty"] == 1.2
    plain = Settings(temperature=1.0, topk=1024, min_p=0.0, repetition_penalty=1.0)
    first = request_body(plain, corpus, "pinned", 42, 0, "voice", None)
    assert (first["temperature"], first["topk"], first["min_p"]) == (1.0, 1024, 0.0)
    assert first["repetition_penalty"] == 1.0
    # A linked request inherits the sampling of the first one.
    linked = request_body(plain, corpus, "pinned", 42, 1, "voice", "parent")
    assert set(linked) == {"text", "stream", "continuation_of", "retain_continuation"}
    with pytest.raises(ValidationError):
        Settings(repetition_penalty=0.0)


def test_anchor_sentences_put_more_text_in_the_first_request() -> None:
    corpus = read_corpus(CORPUS)
    settings = Settings(anchor_sentences=2)
    both = " ".join(corpus.sentences[:2])
    assert response_texts(corpus, settings, "pinned") == (both, *corpus.sentences[2:])
    assert response_texts(corpus, settings, "single") == (" ".join(corpus.sentences),)
    assert response_texts(corpus, Settings(), "pinned") == corpus.sentences
    first = request_body(settings, corpus, "pinned", 42, 0, "voice", None)
    # The server must not split the two sentences into two chunks.
    assert first["text"] == both and first["long_form"] is False
    second = request_body(settings, corpus, "pinned", 42, 1, "voice", "parent")
    assert second["text"] == corpus.sentences[2]
    # Ten requests follow the first one, and the last of them ends the chain.
    assert request_body(settings, corpus, "pinned", 42, 9, "voice", "parent")["retain_continuation"]
    last = request_body(settings, corpus, "pinned", 42, 10, "voice", "parent")
    assert last["text"] == corpus.sentences[11] and last["retain_continuation"] is False


def test_chain_length_decides_which_response_a_request_continues() -> None:
    grouped = Settings(chain_length=3)
    assert [continues_first(grouped, "pinned", index) for index in range(8)] == [
        False,
        True,
        False,
        False,
        True,
        False,
        False,
        True,
    ]
    # Without the option a chained mode never goes back, and a fixed mode always does.
    assert not any(continues_first(Settings(), "pinned", index) for index in range(8))
    assert [continues_first(Settings(), "fixed", index) for index in range(3)] == [
        False,
        True,
        True,
    ]
    assert not continues_first(grouped, "independent", 1)


def test_server_chain_is_sent_with_the_first_request_only() -> None:
    corpus = read_corpus(CORPUS)
    settings = Settings(server_chain=3)
    first = request_body(settings, corpus, "reference-chain", 42, 0, "voice", None)
    assert first["long_form_chain_chunks"] == 3
    assert first["retain_as_reference"] is True and first["retain_continuation"] is True
    # A request continues the response before it. The server goes back by itself.
    assert not any(continues_first(settings, "reference-chain", index) for index in range(12))
    assert request_body(settings, corpus, "reference-chain", 42, 4, "voice", "previous") == {
        "text": corpus.sentences[4],
        "stream": False,
        "continuation_of": "previous",
        "retain_continuation": True,
    }
    last = request_body(settings, corpus, "reference-chain", 42, 11, "voice", "previous")
    assert last["retain_continuation"] is False
    # One long-form request takes the same setting.
    single = request_body(settings, corpus, "single", 42, 0, "voice", None)
    assert single["long_form"] is True and single["long_form_chain_chunks"] == 3
    plain = request_body(Settings(), corpus, "single", 42, 0, "voice", None)
    assert "long_form_chain_chunks" not in plain


def test_fixed_reference_choice_is_sent_when_it_is_not_the_default() -> None:
    corpus = read_corpus(CORPUS)
    required = Settings(fixed_reference="required")
    body = request_body(required, corpus, "single", 42, 0, "voice", None)
    assert body["fixed_reference"] == "required"
    assert "fixed_reference" not in request_body(Settings(), corpus, "single", 42, 0, "voice", None)


def test_server_chain_window_compares_two_histories_without_changing_group_size() -> None:
    corpus = read_corpus(CORPUS)
    settings = Settings(server_chain=3, fixed_reference="required", retry_final_chunk=True)
    original = request_body(settings, corpus, "single", 42, 0, "voice", None)
    longer = request_body(
        Settings(
            server_chain=3,
            fixed_reference="required",
            retry_final_chunk=True,
            long_form_window_chunks=3,
        ),
        corpus,
        "single",
        42,
        0,
        "voice",
        None,
    )
    assert original["long_form_window_chunks"] == 2
    assert longer == {**original, "long_form_window_chunks": 3}


def test_chained_render_goes_back_to_the_first_response(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    settings = Settings(chain_length=3)
    client = Client(settings)
    corpus = read_corpus(CORPUS)
    pcm = struct.pack("<4f", 0.0, 0.1, -0.1, 0.0)
    bodies: list[dict[str, Any]] = []

    def post(path: str, body: dict[str, Any]) -> tuple[bytes, dict[str, str]]:
        bodies.append(body)
        retained = body["retain_continuation"]
        return pcm, {
            **HEADERS,
            **({"x-tts-continuation-id": _key(len(bodies))} if retained else {}),
        }

    monkeypatch.setattr(client, "post", post)
    monkeypatch.setattr(client, "continuation_status", lambda key: {"usable": True})
    result = render(client, settings, corpus, "pinned", 42, "voice", tmp_path)
    assert result["status"] == "complete" and result["completed_chunks"] == 12
    # Three linked sentences, then back to the first response.
    assert [body.get("continuation_of") for body in bodies] == [
        None,
        *(_key(1), _key(2), _key(3)),
        *(_key(1), _key(5), _key(6)),
        *(_key(1), _key(8), _key(9)),
        *(_key(1), _key(11)),
    ]
    # The last sentence of a group saves nothing, so it ends like a complete utterance.
    assert [body["retain_continuation"] for body in bodies] == [
        True,
        *(True, True, False),
        *(True, True, False),
        *(True, True, False),
        *(True, False),
    ]


def test_render_measures_a_longer_first_response_as_one_clip(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    settings = Settings(anchor_sentences=2)
    client = Client(settings)
    pcm = struct.pack("<4f", 0.0, 0.1, -0.1, 0.0)
    bodies: list[dict[str, Any]] = []

    def post(path: str, body: dict[str, Any]) -> tuple[bytes, dict[str, str]]:
        bodies.append(body)
        retained = body["retain_continuation"]
        return pcm, {**HEADERS, **({"x-tts-continuation-id": _key(1)} if retained else {})}

    monkeypatch.setattr(client, "post", post)
    monkeypatch.setattr(client, "continuation_status", lambda key: {"usable": True})
    result = render(client, settings, THREE, "fixed", 42, "voice", tmp_path)
    both = " ".join(THREE.sentences[:2])
    assert result["completed_chunks"] == result["expected_chunks"] == 2
    assert [body["text"] for body in bodies] == [both, THREE.sentences[2]]
    assert bodies[1]["continuation_of"] == _key(1)
    assert [clip["text_chars"] for clip in result["clips"]] == [len(both), len(THREE.sentences[2])]
    assert len(result["boundaries"]) == 1


@pytest.mark.parametrize("mode", ["fixed", "reference"])
def test_fixed_render_uses_the_first_response_for_every_later_sentence(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, mode: Mode
) -> None:
    settings = Settings()
    client = Client(settings)
    pcm = struct.pack("<4f", 0.0, 0.1, -0.1, 0.0)
    bodies: list[dict[str, Any]] = []
    checked: list[str] = []

    def post(path: str, body: dict[str, Any]) -> tuple[bytes, dict[str, str]]:
        bodies.append(body)
        retained = body["retain_continuation"]
        return pcm, {
            **HEADERS,
            **({"x-tts-continuation-id": _key(len(bodies))} if retained else {}),
        }

    def status(key: str) -> dict[str, Any]:
        checked.append(key)
        return {"usable": True}

    monkeypatch.setattr(client, "post", post)
    monkeypatch.setattr(client, "continuation_status", status)
    result = render(client, settings, THREE, mode, 42, "voice", tmp_path)
    assert result["status"] == "complete" and result["completed_chunks"] == 3
    assert [body.get("continuation_of") for body in bodies] == [None, _key(1), _key(1)]
    assert [body["retain_continuation"] for body in bodies] == [True, False, False]
    assert [body.get("retain_as_reference") for body in bodies] == [
        True if mode == "reference" else None,
        None,
        None,
    ]
    assert checked == [_key(1)]
    assert len(result["clips"]) == 3 and len(result["boundaries"]) == 2
    assert result["joins"]["count"] == 2
    assert all(
        {"end_level_dbfs", "sound_after_seconds", "quiet_after_seconds", "start_similarity"}
        <= set(join)
        for join in result["boundaries"]
    )
    assert "starts_with_sound=" in summary_line(result)
    assert (tmp_path / "seed-42" / mode / "full.f32").read_bytes() == pcm * 3


@pytest.mark.parametrize("mode", sorted(TAILED))
def test_tail_render_cuts_at_sentence_ends_and_releases_each_tail(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, mode: Mode
) -> None:
    settings = Settings()
    client = Client(settings)
    bodies: list[dict[str, Any]] = []
    released: list[str] = []

    def post(path: str, body: dict[str, Any]) -> tuple[bytes, dict[str, str]]:
        # Each sentence is eight samples. The server holds the last two of a deferred response.
        bodies.append(body)
        number = len(bodies)
        ending = [] if number == 1 else [(number - 1) / 10] * 2
        sentence = [number / 10] * (6 if body["defer_audio_tail"] else 8)
        return _pcm([*ending, *sentence]), {
            **HEADERS,
            **({"x-tts-audio-tail-id": _key(number)} if body["defer_audio_tail"] else {}),
            **(
                {"x-tts-continuation-id": _key(100 + number)} if body["retain_continuation"] else {}
            ),
        }

    monkeypatch.setattr(client, "post", post)
    monkeypatch.setattr(client, "continuation_status", lambda key: {"usable": True})
    monkeypatch.setattr(
        client,
        "audio_tail_status",
        lambda key: AudioTailReply(finish_reason="complete", audio_tail_pending=True),
    )
    monkeypatch.setattr(client, "finish_audio_tail", lambda key: _pcm([int(key, 16) / 10] * 2))
    monkeypatch.setattr(client, "delete_audio_tail", released.append)
    result = render(client, settings, THREE, mode, 42, "voice", tmp_path)

    directory = tmp_path / "seed-42" / mode
    assert result["status"] == "complete" and result["sentence_ends_known"] is True
    assert (directory / "full.f32").read_bytes() == _pcm([0.1] * 8 + [0.2] * 8 + [0.3] * 8)
    assert [_frames(directory / "responses" / f"{n:02}.wav") for n in (1, 2, 3)] == [6, 8, 10]
    assert [_frames(directory / "chunks" / f"{n:02}.wav") for n in (1, 2, 3)] == [8, 8, 8]
    assert [join["time_seconds"] for join in result["boundaries"]] == [8 / 44100, 16 / 44100]
    assert [body.get("audio_tail_of") for body in bodies] == [None, _key(1), _key(2)]
    assert [body["defer_audio_tail"] for body in bodies] == [True, True, False]
    reference = [None, _key(101), _key(102 if mode == "pinned-tail" else 101)]
    assert [body.get("continuation_of") for body in bodies] == reference
    assert released == [_key(1), _key(2)]
    records = json.loads((directory / "requests.json").read_text(encoding="utf-8"))
    assert [record["held_samples"] for record in records] == [2, 2, 0]


def test_failed_tail_render_releases_the_tail_and_keeps_its_ending_once(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    settings = Settings()
    client = Client(settings)
    released: list[str] = []
    first = _pcm([0.1] * 6)
    responses: Iterator[tuple[bytes, dict[str, str]] | RuntimeError] = iter(
        [
            (first, {**HEADERS, "x-tts-audio-tail-id": _key(1), "x-tts-continuation-id": _key(9)}),
            RuntimeError("HTTP 409: incomplete generation"),
        ]
    )

    def post(path: str, body: dict[str, Any]) -> tuple[bytes, dict[str, str]]:
        value = next(responses)
        if isinstance(value, RuntimeError):
            raise value
        return value

    def refuse(key: str) -> None:
        released.append(key)
        raise RuntimeError(
            "Audio tail delete HTTP 404."
        )  # An expired tail must not hide the failure.

    monkeypatch.setattr(client, "post", post)
    monkeypatch.setattr(client, "continuation_status", lambda key: {"usable": True})
    monkeypatch.setattr(
        client,
        "audio_tail_status",
        lambda key: AudioTailReply(finish_reason="complete", audio_tail_pending=True),
    )
    monkeypatch.setattr(client, "finish_audio_tail", lambda key: _pcm([0.1] * 2))
    monkeypatch.setattr(client, "delete_audio_tail", refuse)
    with pytest.raises(RenderFailure, match="HTTP 409") as error:
        render(client, settings, THREE, "pinned-tail", 42, "voice", tmp_path)
    assert error.value.result["completed_chunks"] == 1
    assert released == [_key(1)]
    partial = tmp_path / "seed-42" / "pinned-tail" / "partial.f32"
    assert partial.read_bytes() == _pcm([0.1] * 8)


def test_tail_render_fails_when_the_server_keeps_no_tail(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    settings = Settings()
    client = Client(settings)
    pcm = _pcm([0.1] * 6)

    def post(path: str, body: dict[str, Any]) -> tuple[bytes, dict[str, str]]:
        return pcm, {**HEADERS, "x-tts-audio-tail-id": _key(1), "x-tts-continuation-id": _key(9)}

    monkeypatch.setattr(client, "post", post)
    monkeypatch.setattr(client, "continuation_status", lambda key: {"usable": True})
    monkeypatch.setattr(client, "audio_tail_status", lambda key: AudioTailReply())
    monkeypatch.setattr(client, "delete_audio_tail", lambda key: None)
    with pytest.raises(RenderFailure, match="kept no audio tail"):
        render(client, settings, THREE, "fixed-tail", 42, "voice", tmp_path)
    assert (tmp_path / "seed-42" / "fixed-tail" / "partial.f32").read_bytes() == pcm


def test_single_render_has_no_sentence_measurements(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    settings = Settings()
    client = Client(settings)
    pcm = struct.pack("<4f", 0.0, 0.1, -0.1, 0.0)
    monkeypatch.setattr(client, "post", lambda path, body: (pcm, HEADERS))
    result = render(client, settings, THREE, "single", 42, "voice", tmp_path)
    assert result["status"] == "complete" and result["completed_chunks"] == 1
    assert result["sentence_ends_known"] is False
    assert result["clips"] == [] and result["boundaries"] == [] and result["consistency"] is None
    line = summary_line(result)
    assert "mode=single" in line and "slow_clips=n/a" in line and "worst_click_ratio=n/a" in line


def test_single_render_measures_exact_reported_internal_chunks(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    client = Client(Settings())
    first = _tone(0.5, 0.1)
    second = _tone(0.5, 0.5)
    pcm = _pcm([*first, *second])
    headers = {
        **HEADERS,
        "x-tts-chunk-end-samples": f"{len(first)},{len(first) + len(second)}",
    }

    def post(path: str, body: dict[str, Any]) -> tuple[bytes, dict[str, str]]:
        assert body["report_chunk_boundaries"] is True
        return pcm, headers

    monkeypatch.setattr(client, "post", post)
    result = render(client, Settings(), THREE, "single", 42, "voice", tmp_path)
    chunks = result["internal_chunks"]
    assert [row["end_sample"] for row in chunks] == [len(first), len(first) + len(second)]
    assert chunks[1]["speech"]["speech_level_dbfs"] > chunks[0]["speech"]["speech_level_dbfs"] + 10
    assert _frames(tmp_path / "seed-42/single/internal_chunks/01.wav") == len(first)
    assert _frames(tmp_path / "seed-42/single/internal_chunks/02.wav") == len(second)


def test_single_render_rejects_misreported_chunk_boundaries(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    client = Client(Settings())
    pcm = _pcm([0.0, 0.1, -0.1, 0.0])
    monkeypatch.setattr(
        client,
        "post",
        lambda path, body: (pcm, {**HEADERS, "x-tts-chunk-end-samples": "3,5"}),
    )
    with pytest.raises(RenderFailure, match="chunk boundaries"):
        render(client, Settings(), THREE, "single", 42, "voice", tmp_path)


def test_speech_metrics_report_pauses_and_level() -> None:
    settings = Settings()
    silence = [0.0] * round(2.5 * 44100)
    speech = speech_metrics(array("f", [*_tone(1.0, 0.5), *silence, *_tone(1.0, 0.25)]), settings)
    assert speech.pause_count == 1
    assert speech.pause_seconds == speech.longest_pause_seconds == 2.5
    assert (speech.pauses_at_least_1s, speech.pauses_at_least_2s) == (1, 1)
    assert speech.speech_seconds == 2.0
    assert speech.leading_silence_seconds == speech.trailing_silence_seconds == 0.0
    # Mean power of the two tones: (0.5**2 / 2 + 0.25**2 / 2) / 2.
    assert speech.speech_level_dbfs == pytest.approx(10 * math.log10(0.078125), abs=0.05)

    # A stop between two sounds is not a pause.
    brief = [*_tone(0.5, 0.5), *([0.0] * round(0.1 * 44100)), *_tone(0.5, 0.5)]
    assert speech_metrics(array("f", brief), settings).pause_count == 0

    quiet = speech_metrics(array("f", [0.0] * 44100), settings)
    assert quiet.speech_seconds == 0.0 and quiet.speech_level_dbfs is None
    assert quiet.leading_silence_seconds == quiet.trailing_silence_seconds == 1.0
    assert speech_metrics(array("f", [0.5] * 4), settings).speech_seconds == 0.0


def test_join_metrics_separate_a_click_from_a_smooth_join() -> None:
    smooth = array("f", _tone(0.1, 0.5))
    cut = len(smooth) // 2
    ratio = join_metrics(smooth, cut)["click_ratio"]
    assert ratio is not None and ratio < 2
    stepped = array("f", [*smooth[:cut], *(value + 0.3 for value in smooth[cut:])])
    click = join_metrics(stepped, cut)
    assert click["sample_jump"] == pytest.approx(0.3, abs=0.03)
    assert click["click_ratio"] is not None and click["click_ratio"] > 10
    assert click["time_seconds"] == cut / 44100
    silent = join_metrics(array("f", [0.0] * 2000), 1000)
    assert silent["click_ratio"] is None and silent["level_dbfs"] == pytest.approx(-240)
    for outside in (0, len(smooth)):
        with pytest.raises(ValueError, match="inside"):
            join_metrics(smooth, outside)


def test_clip_metrics_follow_the_sentence_ends() -> None:
    values = array("f", [*_tone(1.0, 0.5), *_tone(3.0, 0.5)])
    first, second = clip_metrics(
        values, (44100, 4 * 44100), ("Ten chars.", "Ten more.."), Settings()
    )
    assert (first.duration_seconds, second.duration_seconds) == (1.0, 3.0)
    assert first.seconds_per_char == pytest.approx(0.1)
    assert second.seconds_per_char == pytest.approx(0.3)
    assert (first.speech.speech_seconds, second.speech.speech_seconds) == (1.0, 3.0)


def test_consistency_flags_a_slow_sentence_and_a_louder_start() -> None:
    def clip(seconds: float, level: float | None, pause: float = 0.0) -> Clip:
        return Clip(
            text_chars=100,
            duration_seconds=seconds,
            seconds_per_char=seconds / 100,
            speech=Speech(
                speech_seconds=seconds - pause,
                speech_level_dbfs=level,
                leading_silence_seconds=0.0,
                trailing_silence_seconds=0.0,
                pause_count=int(pause > 0),
                pause_seconds=pause,
                longest_pause_seconds=pause,
                pauses_at_least_1s=int(pause >= 1),
                pauses_at_least_2s=int(pause >= 2),
            ),
        )

    clips = [clip(5, -20), clip(5, -23), clip(9, -23, pause=4.0), clip(5, None)]
    assert consistency_metrics(clips, Settings()) == {
        "median_seconds_per_char": 0.05,
        "slow_clips": [3],
        "longest_pause_in_a_clip_seconds": 4.0,
        "clip_level_range_db": 3.0,
        "first_clip_level_offset_db": 3.0,
    }
    silent = consistency_metrics([clip(5, None), clip(5, None)], Settings())
    assert silent["clip_level_range_db"] is None and silent["first_clip_level_offset_db"] is None


def test_difference_metrics_locate_where_two_tracks_differ() -> None:
    left = struct.pack("<4f", 0.0, 0.5, -0.5, 0.25)
    same = difference_metrics(left, left)
    assert same["same_length"] is True and same["identical"] is True
    assert same["rms_difference_dbfs"] == pytest.approx(-240)
    changed = difference_metrics(left, struct.pack("<4f", 0.0, 0.5, -0.25, 0.25))
    assert changed["identical"] is False and changed["max_difference"] == 0.25
    assert changed["max_difference_time_seconds"] == 2 / 44100
    assert difference_metrics(left, left + left) == {
        "same_length": False,
        "length_difference_samples": -4,
    }


def test_compare_modes_only_pairs_complete_runs(tmp_path: Path) -> None:
    for mode in ("pinned", "single", "fixed"):
        (tmp_path / mode).mkdir()
        (tmp_path / mode / "full.f32").write_bytes(struct.pack("<2f", 0.0, 0.5))
    compared = compare_modes(tmp_path, ["pinned", "single", "fixed"])
    assert [(row["left"], row["right"]) for row in compared] == [("pinned", "single")]
    assert compared[0]["identical"] is True


def test_first_chunk_check_skips_modes_with_a_partial_first_response() -> None:
    def result(mode: str, digest: str | None, seed: int = 42) -> dict[str, Any]:
        return {"seed": seed, "mode": mode, "first_response_sha256": digest}

    same = [result("independent", "a"), result("pinned", "a"), result("fixed", "a")]
    assert first_chunk_matches(same, 42) is True
    # The server holds the ending of a tail response, and a single request has no first chunk.
    assert (
        first_chunk_matches([*same, result("fixed-tail", "b"), result("single", "c")], 42) is True
    )
    assert first_chunk_matches([*same, result("rolling", "b")], 42) is False
    assert first_chunk_matches([*same, result("rolling", None)], 42) is True
    assert first_chunk_matches([result("pinned", "a"), result("pinned", "b", seed=7)], 42) is None
    # A reference ends like a complete utterance, so its first response differs by design.
    assert first_chunk_matches([*same, result("reference", "b")], 42) is True
    # So does an ordinary request, which is what an independent request is with the control on.
    ordinary = [result("independent", "b"), result("pinned", "a"), result("fixed", "a")]
    assert first_chunk_matches(ordinary, 42) is False
    assert first_chunk_matches(ordinary, 42, Settings(quality_conditioning=True)) is True


def test_edge_metrics_find_sound_at_a_sentence_start_and_a_sounding_end() -> None:
    settings = Settings()
    quiet = [0.0] * round(0.3 * 44100)
    # The first sentence ends while it still sounds. The next one starts with
    # 50 ms of sound, then a pause, then its own speech.
    track = array("f", [*_tone(0.5, 0.3), *_tone(0.05, 0.2), *quiet, *_tone(0.5, 0.3)])
    edge = edge_metrics(track, round(0.5 * 44100), settings)
    assert edge["sound_after_seconds"] == 0.05 and edge["quiet_after_seconds"] == 0.3
    assert edge["end_level_dbfs"] == pytest.approx(20 * math.log10(0.3 / math.sqrt(2)), abs=1.0)
    assert edge["end_level_dbfs"] > settings.sounding_end_dbfs

    # A sentence that ends in silence, followed by one that starts in silence.
    clean = array("f", [*_tone(0.5, 0.3), *quiet, *quiet, *_tone(0.5, 0.3)])
    edge = edge_metrics(clean, round(0.8 * 44100), settings)
    assert edge["sound_after_seconds"] == 0.0 and edge["quiet_after_seconds"] == 0.3
    assert edge["end_level_dbfs"] == -240

    # Sound that carries on is reported up to the one-second limit, with no quiet after it.
    steady = array("f", _tone(2.0, 0.3))
    edge = edge_metrics(steady, round(0.5 * 44100), settings)
    assert edge["sound_after_seconds"] == 1.0 and edge["quiet_after_seconds"] == 0.0
    # A join close to the end of the audio has little left to examine.
    assert edge_metrics(steady, len(steady) - 100, settings)["sound_after_seconds"] == 0.0


def test_start_similarity_finds_the_same_sound_after_every_join() -> None:
    burst = _tone(0.05, 0.2)
    other = [0.2 * math.sin(2 * math.pi * 733 * index / 44100 + 1.0) for index in range(len(burst))]
    quiet = [0.0] * 4410
    track = array("f", [*quiet, *burst, *quiet, *burst, *quiet, *other, *quiet])
    step = len(quiet) + len(burst)
    settings = Settings()
    cuts = [len(quiet), len(quiet) + step, len(quiet) + 2 * step]
    same = start_similarity(track, cuts, settings)
    assert same[0] is None
    assert same[1] == pytest.approx(1.0)
    assert same[2] is not None and abs(same[2]) < 0.3
    assert start_similarity(track, [], settings) == []
    # Silence has no shape to compare.
    assert start_similarity(array("f", [0.0] * 20000), [100, 9000], settings) == [None, None]


def test_start_similarity_leaves_out_starts_that_are_quiet() -> None:
    settings = Settings()
    burst = _tone(0.05, 0.2)
    # The same noise far below the silence gate, as a decoder gives for the same silent
    # frames. It correlates perfectly with itself, but nobody hears it.
    faint = [value * 1e-3 for value in burst]
    assert 20 * math.log10(0.2e-3 / math.sqrt(2)) < settings.silence_gate_dbfs
    quiet = [0.0] * 4410
    step = len(quiet) + len(burst)
    cuts = [len(quiet), len(quiet) + step, len(quiet) + 2 * step]

    # Every sentence starts with the same faint noise: no start has a sound to compare.
    silent_starts = array("f", [*quiet, *faint, *quiet, *faint, *quiet, *faint, *quiet])
    assert start_similarity(silent_starts, cuts, settings) == [None, None, None]

    # A quiet start is left out, and the first start that has sound is the one
    # that the later starts are compared with.
    mixed = array("f", [*quiet, *faint, *quiet, *burst, *quiet, *burst, *quiet])
    same = start_similarity(mixed, cuts, settings)
    assert same[:2] == [None, None]
    assert same[2] == pytest.approx(1.0)
    later_quiet = array("f", [*quiet, *burst, *quiet, *faint, *quiet, *burst, *quiet])
    same = start_similarity(later_quiet, cuts, settings)
    assert same[:2] == [None, None]
    assert same[2] == pytest.approx(1.0)


def test_join_summary_counts_sentences_that_start_or_end_with_sound() -> None:
    boundaries: list[dict[str, Any]] = [
        {"sound_after_seconds": 0.05, "end_level_dbfs": -30.0, "start_similarity": None},
        {"sound_after_seconds": 0.0, "end_level_dbfs": -60.0, "start_similarity": 0.9},
        {"sound_after_seconds": 0.07, "end_level_dbfs": -39.0, "start_similarity": 0.5},
    ]
    assert join_summary(boundaries, Settings()) == {
        "count": 3,
        "starts_with_sound": 2,
        "ends_while_sounding": 2,
        "median_start_similarity": 0.7,
    }
    silent: list[dict[str, Any]] = [
        {"sound_after_seconds": 0.0, "end_level_dbfs": -90.0, "start_similarity": None}
    ]
    assert join_summary(silent, Settings())["median_start_similarity"] is None
