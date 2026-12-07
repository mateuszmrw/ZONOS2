"""CPU tests with real prompts, message serialization, and synthetic model/DAC output."""

from __future__ import annotations

import asyncio
import json
from collections import deque
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace
from typing import Any, cast

import msgpack  # type: ignore[import-untyped]
import numpy as np
import pytest
import torch
from fastapi import HTTPException
from fastapi.responses import Response
from fastapi.testclient import TestClient
from httpx import Response as HTTPResponse
from pydantic import ValidationError
from starlette.requests import ClientDisconnect
from starlette.types import Message
from zonos2.core import TTSReq
from zonos2.core import TTSSamplingParams as RuntimeSamplingParams
from zonos2.message import (
    BaseFrontendMsg,
    BaseTokenizerMsg,
    BatchTTSTokenizerMsg,
    TTSAudioReply,
    TTSDetokenizeMsg,
    TTSSamplingParams,
    TTSTokenizeMsg,
)
from zonos2.message.tokenizer import AbortMsg
from zonos2.message.tts import (
    TTSAudioTail,
    TTSCancelMsg,
    TTSContinuationContext,
    TTSFinishAudioMsg,
    TTSFinishReason,
    TTSUserMsg,
)
from zonos2.server import api_server
from zonos2.server.continuation import (
    ContinuationCache,
    ContinuationCacheConfig,
    ContinuationUnavailable,
)
from zonos2.tokenizer import server as tokenizer_server
from zonos2.tokenizer import vocoder
from zonos2.tts.longform import build_continuation_prompt, silence_after_reference
from zonos2.tts.prompt import TTSPromptBuilder, TTSPromptConfig

from benchmark.continuation_decode_probe import RecordingVocoder

# Worker options that give the model a trailing-silence control with eight buckets.
_TRAILING_SILENCE: dict[str, Any] = {
    "quality_features": ["trailing_silence_s"], "quality_bucket_counts": [8],
}
# Text token of trailing-silence bucket 3 with those options: 519 - 8 + 3.
_TRAILING_SILENCE_TOKEN = 514


def _template(uid: int = 1) -> TTSTokenizeMsg:
    return TTSTokenizeMsg(uid=uid, text="First paragraph.", sampling_params=TTSSamplingParams())


def _context(value: int = 7) -> TTSContinuationContext:
    codes = [[value] * 9 for _ in range(4)]
    return TTSContinuationContext(1, "First paragraph.", codes, ["First paragraph."], [codes])


def _roundtrip_request(msg: TTSTokenizeMsg) -> TTSTokenizeMsg:
    decoded: object = BaseTokenizerMsg.decoder(BaseTokenizerMsg.encoder(cast(Any, msg)))
    assert isinstance(decoded, TTSTokenizeMsg)
    return decoded


def _roundtrip_reply(msg: TTSAudioReply) -> TTSAudioReply:
    decoded: object = BaseFrontendMsg.decoder(
        msgpack.unpackb(msgpack.packb(BaseFrontendMsg.encoder(cast(Any, msg))), raw=False)
    )
    assert isinstance(decoded, TTSAudioReply)
    return decoded


def test_cache_not_ready_ownership_expiry_and_abort() -> None:
    now = [0.0]
    cache = ContinuationCache(ContinuationCacheConfig(ttl_seconds=5), clock=lambda: now[0])
    key = cache.reserve("owner", _template())
    with pytest.raises(ContinuationUnavailable) as pending:
        cache.get(key, "owner")
    assert pending.value.status_code == 409
    cache.complete(1, _context(), finish_reason="complete")
    assert cache.get(key, "owner").continuation_context == _context()
    with pytest.raises(ContinuationUnavailable) as other:
        cache.get(key, "other")
    assert other.value.status_code == 404
    cache.abort(1)  # Finishing an HTTP response must not remove accepted context.
    assert cache.get(key, "owner").continuation_context is not None
    now[0] = 6
    with pytest.raises(ContinuationUnavailable):
        cache.get(key, "owner")
    aborted = cache.reserve("owner", _template(2))
    cache.abort(2)
    with pytest.raises(ContinuationUnavailable):
        cache.get(aborted, "owner")


def test_cache_capacity_and_frame_limit() -> None:
    cache = ContinuationCache(ContinuationCacheConfig(max_entries=1, max_frames=7))
    key = cache.reserve("owner", _template())
    with pytest.raises(ContinuationUnavailable) as busy:
        cache.reserve("owner", _template(2))
    assert busy.value.status_code == 503
    cache.complete(1, _context(), finish_reason="complete")  # Anchor + recent exceeds seven frames.
    with pytest.raises(ContinuationUnavailable, match="cache limit"):
        cache.get(key, "owner")
    replacement = cache.reserve("owner", _template(2))
    assert replacement != key
    with pytest.raises(ContinuationUnavailable):
        cache.get(key, "owner")


def test_audio_tail_cache_protects_active_ids_without_extending_expiry() -> None:
    now = [0.0]
    cache = ContinuationCache(
        ContinuationCacheConfig(ttl_seconds=5, max_entries=1), clock=lambda: now[0],
    )
    key = cache.reserve("owner", _template(), retain_model=False, track_audio=True)
    with pytest.raises(ContinuationUnavailable) as pending:
        cache.hold_audio_tail(2, key, "owner")
    assert pending.value.status_code == 409
    tail = TTSAudioTail([[1] * 9], 0, b"", [[2] * 9 for _ in range(8)])
    cache.complete(1, None, finish_reason="complete", audio_tail=tail)
    now[0] = 4.0
    assert cache.hold_audio_tail(2, key, "owner") == tail
    with pytest.raises(ContinuationUnavailable) as busy:
        cache.reserve("other", _template(3))
    assert busy.value.status_code == 503
    now[0] = 6.0
    assert cache.reserve("other", _template(3)) != key
    with pytest.raises(ContinuationUnavailable) as expired:
        cache.audio_status(key, "owner")
    assert expired.value.status_code == 404


def test_discard_pending_tail_before_late_worker_reply() -> None:
    cache = ContinuationCache(ContinuationCacheConfig())
    key = cache.reserve("owner", _template(), track_audio=True)
    cache.release_audio_tail(key, "owner")
    tail = TTSAudioTail([[1] * 9], 0, b"", [[2] * 9 for _ in range(8)])
    cache.complete(1, _context(), finish_reason="complete", audio_tail=tail)
    assert cache.status(key, "owner").usable
    with pytest.raises(ContinuationUnavailable) as discarded:
        cache.hold_audio_tail(2, key, "owner")
    assert discarded.value.status_code == 404


def test_cache_does_not_mark_empty_context_usable() -> None:
    cache = ContinuationCache(ContinuationCacheConfig())
    key = cache.reserve("owner", _template())
    cache.complete(1, TTSContinuationContext(1, "", [], [], []), finish_reason="complete")
    status = cache.status(key, "owner")
    assert status.finish_reason == "complete"
    assert not status.usable
    with pytest.raises(ContinuationUnavailable) as unavailable:
        cache.get(key, "owner")
    assert unavailable.value.status_code == 409


def test_cache_protects_parent_until_both_children_exit() -> None:
    cache = ContinuationCache(ContinuationCacheConfig(max_entries=2))
    parent = cache.reserve("owner", _template())
    cache.complete(1, _context(), finish_reason="complete")
    cache.hold_parent(2, parent, "owner")
    cache.hold_parent(3, parent, "owner")
    child = cache.reserve("owner", _template(2))
    with pytest.raises(ContinuationUnavailable) as busy:
        cache.reserve("other", _template(4))
    assert busy.value.status_code == 503
    cache.complete(2, None, finish_reason="frame_limit")
    cache.abort(2)
    cache.reserve("other", _template(4))
    assert cache.status(parent, "owner").usable
    with pytest.raises(ContinuationUnavailable) as evicted_child:
        cache.status(child, "owner")
    assert evicted_child.value.status_code == 404
    cache.abort(3)
    cache.reserve("other", _template(5))
    with pytest.raises(ContinuationUnavailable) as evicted_parent:
        cache.status(parent, "owner")
    assert evicted_parent.value.status_code == 404


def test_cache_parent_use_restarts_expiry() -> None:
    now = [0.0]
    cache = ContinuationCache(ContinuationCacheConfig(ttl_seconds=5), clock=lambda: now[0])
    parent = cache.reserve("owner", _template())
    cache.complete(1, _context(), finish_reason="complete")
    now[0] = 4.0
    cache.hold_parent(2, parent, "owner")
    child = cache.reserve("owner", _template(2))
    now[0] = 6.0
    # A reference lives for as long as requests keep using it.
    assert cache.get(parent, "owner").continuation_context == _context()
    assert cache.status(child, "owner").status == "pending"
    cache.status(parent, "owner")  # Reading an ID does not count as using it.
    now[0] = 9.5
    with pytest.raises(ContinuationUnavailable) as expired:
        cache.get(parent, "owner")
    assert expired.value.status_code == 404


def test_full_cache_evicts_the_least_recently_used_id() -> None:
    cache = ContinuationCache(ContinuationCacheConfig(max_entries=2))
    reference = cache.reserve("owner", _template(1))
    cache.complete(1, _context(), finish_reason="complete")
    unused = cache.reserve("owner", _template(2))
    cache.complete(2, _context(), finish_reason="complete")
    cache.hold_parent(3, reference, "owner")
    cache.abort(3)
    cache.reserve("other", _template(4))
    # The older reference was used after the other ID, so the other ID goes first.
    assert cache.status(reference, "owner").usable
    with pytest.raises(ContinuationUnavailable) as evicted:
        cache.status(unused, "owner")
    assert evicted.value.status_code == 404


def test_cache_configuration_from_environment(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("ZONOS2_CONTINUATION_MAX_ENTRIES", "2")
    assert ContinuationCacheConfig.from_env().max_entries == 2
    monkeypatch.setenv("ZONOS2_CONTINUATION_TTL_SECONDS", "nan")
    with pytest.raises(ValidationError):
        ContinuationCacheConfig.from_env()


def test_context_survives_actual_message_decoders() -> None:
    request = replace(_template(), continuation_context=_context())
    decoded_request = _roundtrip_request(request)
    assert decoded_request.continuation_context == _context()
    reply = TTSAudioReply(
        1, b"", True, continuation_context=_context(),
        finish_reason="complete", chunk_end_samples=15360,
    )
    decoded_reply = _roundtrip_reply(reply)
    assert decoded_reply.continuation_context == _context()
    assert decoded_reply.finish_reason == "complete"
    assert decoded_reply.chunk_end_samples == 15360


@pytest.mark.parametrize("codebook", range(9))
@pytest.mark.parametrize("capped", [False, True])
def test_scheduler_reason_requires_eos_drain(codebook: int, capped: bool) -> None:
    request = TTSReq(
        torch.zeros((2, 10), dtype=torch.int32),
        table_idx=0, cached_len=0, output_len=17 if capped else 25,
        uid=0, sampling_params=RuntimeSamplingParams(), cache_handle=cast(Any, None),
    )
    reason = None
    for index in range(request.output_len):
        request.complete_one()
        frame = [10] * 9
        if index == 15:
            frame[codebook] = request.eoa_id
        reason = request.update_finish_reason(frame, max_seq_len=200)
        if reason is not None:
            break
    assert request.eos_frame == 15 - codebook
    assert reason == ("frame_limit" if capped else "complete")
    assert (request.eos_countdown > 0) == capped


class _WorkerHarness:
    """Replace only transport, model sampling, and DAC weights, not worker logic."""

    def __init__(self, monkeypatch: pytest.MonkeyPatch) -> None:
        self.pending: deque[Any] = deque()
        self.replies: list[TTSAudioReply] = []
        self.prompts: list[TTSUserMsg] = []
        self.eos_frame: int | None = 30
        self.finish_reason: TTSFinishReason = "complete"
        monkeypatch.setenv("ZONOS2_TTS_NORM", "0")
        monkeypatch.setattr(tokenizer_server, "ZmqPullQueue", lambda *args, **kwargs: self)
        monkeypatch.setattr(
            tokenizer_server, "ZmqPushQueue", lambda addr, **kwargs: SimpleNamespace(
                put=self._backend if addr == "backend" else self._frontend
            )
        )
        monkeypatch.setattr(
            vocoder,
            "decode_dac",
            lambda codes: codes[:, :, 0].float().repeat_interleave(512, dim=1).cpu(),
        )

    def get(self) -> Any:
        if not self.pending:
            raise KeyboardInterrupt
        return self.pending.popleft()

    def empty(self) -> bool:
        return not self.pending

    def _frontend(self, reply: Any) -> None:
        self.replies.extend(reply.data if hasattr(reply, "data") else [reply])

    def _backend(self, msg: TTSUserMsg) -> None:
        self.prompts.append(msg)
        value = 100 + len(self.prompts)
        self.pending.append(BatchTTSTokenizerMsg([
            TTSDetokenizeMsg(
                msg.uid, [value] * 9, finished=i == 39,
                eos_frame=self.eos_frame if i == 39 else None,
                finish_reason=self.finish_reason if i == 39 else None,
            ) for i in range(40)
        ]))

    def run(
        self, msg: TTSTokenizeMsg | TTSFinishAudioMsg, **worker_options: Any,
    ) -> list[TTSAudioReply]:
        self.replies = []
        self.pending.append(msg)
        tokenizer_server.tokenize_worker(
            addr="input", create=False, backend_addr="backend", frontend_addr="frontend",
            local_bs=1, text_vocab=519, **worker_options,
        )
        return self.replies


def test_worker_restores_anchor_and_recent_text_without_replaying_audio(monkeypatch: pytest.MonkeyPatch) -> None:
    worker = _WorkerHarness(monkeypatch)
    first = replace(_template(), retain_continuation=True)
    first_replies = worker.run(first)
    context = first_replies[-1].continuation_context
    assert context is not None
    assert len(context.history_codes[0]) == 30

    second = replace(first, uid=2, text="Second paragraph.", continuation_context=context)
    second_replies = worker.run(second)
    next_context = second_replies[-1].continuation_context
    assert next_context is not None
    assert next_context.anchor_text == "First paragraph."
    assert next_context.history_text == ["Second paragraph."]

    third = replace(second, uid=3, text="Third paragraph.", continuation_context=next_context)
    third_replies = worker.run(third)
    expected = build_continuation_prompt(
        TTSPromptBuilder(TTSPromptConfig(text_vocab=519)),
        "First paragraph. Second paragraph.", "Third paragraph.",
        context.anchor_codes + next_context.history_codes[0], text_vocab=519,
    )
    assert torch.equal(worker.prompts[-1].input_ids, expected)
    for value, replies in zip((101, 102, 103), (first_replies, second_replies, third_replies)):
        pcm = np.frombuffer(b"".join(reply.audio_data for reply in replies), dtype=np.float32)
        assert len(pcm) == 30 * 512
        np.testing.assert_allclose(pcm, value, rtol=0, atol=2e-5)


@pytest.mark.parametrize("retain", [False, True])
@pytest.mark.parametrize("linked", [False, True])
def test_worker_decodes_all_nine_codebooks_at_request_end(
    monkeypatch: pytest.MonkeyPatch, retain: bool, linked: bool
) -> None:
    worker = _WorkerHarness(monkeypatch)
    eos, codebooks = 52, 9
    aligned = [[20 + i * codebooks + j for j in range(codebooks)] for i in range(eos)]
    raw = [
        [aligned[i - j][j] if 0 <= i - j < eos else 1025 for j in range(codebooks)]
        for i in range(eos + codebooks)
    ]

    def send_frames(msg: TTSUserMsg) -> None:
        worker.pending.append(BatchTTSTokenizerMsg([
            TTSDetokenizeMsg(
                uid=msg.uid, audio_codes=row, finished=i == len(raw) - 1,
                eos_frame=eos if i >= eos else None,
                finish_reason="complete" if i == len(raw) - 1 else None,
            )
            for i, row in enumerate(raw)
        ]))

    decoded: set[tuple[int, ...]] = set()

    def capture_dac(codes: torch.Tensor) -> torch.Tensor:
        decoded.update(tuple(row) for row in codes[0].cpu().tolist() if row[0] >= 20)
        return torch.zeros((1, codes.shape[1] * 512), dtype=torch.float32)

    monkeypatch.setattr(worker, "_backend", send_frames)
    monkeypatch.setattr(vocoder, "decode_dac", capture_dac)
    replies = worker.run(replace(
        _template(), long_form=False, retain_continuation=retain,
        continuation_context=_context() if linked else None,
    ))
    assert replies[-1].finish_reason == "complete"
    assert sum(len(reply.audio_data) for reply in replies) == eos * 512 * 4
    context = replies[-1].continuation_context
    if retain:
        assert context is not None
        assert context.history_codes == [raw[:eos]]
    else:
        assert context is None
    assert decoded == {tuple(row) for row in aligned}


def test_worker_keeps_endings_at_internal_fixed_reference_joins(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    worker = _WorkerHarness(monkeypatch)
    width = 9
    # The middle chunk is shorter than the codebook delay, so the decoder
    # must carry the first chunk's ending across two joins.
    segments = [
        [[offset + frame * width + cb for cb in range(width)] for frame in range(length)]
        for offset, length in ((21, 47), (501, 4), (533, 52))
    ]

    def send_frames(msg: TTSUserMsg) -> None:
        aligned = segments[len(worker.prompts)]
        worker.prompts.append(msg)
        eos = len(aligned)
        raw = [
            [aligned[i - cb][cb] if 0 <= i - cb < eos else 1025 for cb in range(width)]
            for i in range(eos + width)
        ]
        worker.pending.append(BatchTTSTokenizerMsg([
            TTSDetokenizeMsg(
                uid=msg.uid, audio_codes=row, finished=i == len(raw) - 1,
                eos_frame=eos if i >= eos else None,
                finish_reason="complete" if i == len(raw) - 1 else None,
            )
            for i, row in enumerate(raw)
        ]))

    monkeypatch.setattr(worker, "_backend", send_frames)
    monkeypatch.setattr(
        vocoder, "decode_dac",
        lambda codes: codes.sum(dim=-1).float().repeat_interleave(512, dim=1).cpu(),
    )
    reference = replace(_context(), history_text=[], history_codes=[], anchor_source="voice")
    replies = worker.run(replace(
        _template(), text="First sentence. Next. Final sentence.",
        long_form=True, long_form_chunk_chars=15, long_form_split_mode="sentence",
        long_form_window_chunks=1, continuation_context=reference,
    ))
    assert replies[-1].finish_reason == "complete"
    assert len(worker.prompts) == len(segments)
    pcm = np.frombuffer(b"".join(r.audio_data for r in replies), dtype=np.float32)
    expected = [sum(row) for segment in segments for row in segment]
    np.testing.assert_allclose(pcm, np.repeat(expected, 512), rtol=0, atol=0.002)


def _has_trailing_silence_control(prompt: TTSUserMsg) -> bool:
    return bool((prompt.input_ids[:, -1] == _TRAILING_SILENCE_TOKEN).any())


def test_worker_reference_ends_complete_and_its_clips_start_after_silence(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    worker = _WorkerHarness(monkeypatch)
    first = replace(
        _template(), text="The reference sentence. It stays one chunk.", quality_buckets=[3],
        retain_continuation=True, retain_as_reference=True,
        long_form=True, long_form_chunk_chars=25, long_form_split_mode="sentence",
    )
    replies = worker.run(first, **_TRAILING_SILENCE)
    context = replies[-1].continuation_context
    assert context is not None and context.reference
    # A reference is one utterance: it is never split, and its last sound dies
    # away inside it, as in the last chunk of an ordinary request.
    assert len(worker.prompts) == 1 and _has_trailing_silence_control(worker.prompts[0])
    assert context.anchor_text == first.text and len(context.anchor_codes) == 30
    assert context.history_codes == [] and context.completed_chunks == 1
    assert context.reference_lookahead == [[101] * 9] * 8
    # For comparison, a response that the next one continues stays open-ended.
    worker.run(
        replace(_template(2), quality_buckets=[3], retain_continuation=True), **_TRAILING_SILENCE,
    )
    assert not _has_trailing_silence_control(worker.prompts[-1])

    clip = replace(
        first, uid=3, text="Second sentence here. A third one follows.",
        retain_continuation=False, retain_as_reference=False, continuation_context=context,
    )
    clip_replies = worker.run(_roundtrip_request(clip), **_TRAILING_SILENCE)
    assert clip_replies[-1].finish_reason == "complete"
    assert clip_replies[-1].continuation_context is None
    prompts = worker.prompts[2:]
    assert len(prompts) == 2
    lead_in = TTSPromptBuilder(
        TTSPromptConfig(text_vocab=519, quality_bucket_counts=(8,))
    ).silence_lead_in()
    assert lead_in is not None
    silence = silence_after_reference(lead_in, [[101] * 9] * 8, n_codebooks=9)
    for prompt in prompts:
        ids = prompt.input_ids
        # The prefix is the whole reference and then silence.
        assert torch.equal(ids[-len(silence):], silence.to(ids.dtype))
        assert torch.all(ids[-len(silence) - 30:-len(silence), :9] == 101)
        # No chunk continues the chunk before it.
        audio = ids[:, :9]
        assert not ((audio >= 102) & (audio <= 110)).any()
        # Every chunk is a complete utterance, including the one inside the request.
        assert _has_trailing_silence_control(prompt)
    # Only the two new chunks are played, each to its end: no sound of the reference.
    pcm = np.frombuffer(b"".join(r.audio_data for r in clip_replies), dtype=np.float32)
    np.testing.assert_allclose(pcm, np.repeat([103.0, 104.0], 30 * 512), rtol=0, atol=0.002)


def test_worker_continues_the_silence_that_a_saved_prompt_ends_with(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    worker = _WorkerHarness(monkeypatch)
    lead_in = TTSPromptBuilder(TTSPromptConfig(text_vocab=519)).silence_lead_in()
    assert lead_in is not None
    speech = [[7] * 9 for _ in range(5)]
    # A saved prompt as the server loads it from a file: speech, then the first
    # nine rows of the silence lead-in. Where the lead-in holds padding, the
    # saved prompt holds its own delayed codes.
    stored = [
        *speech,
        *(
            [int(value) if j <= k else 900 + k for j, value in enumerate(row[:9])]
            for k, row in enumerate(lead_in[:9])
        ),
    ]
    saved = TTSContinuationContext(1, "Saved prompt.", stored, [], [], reference=True)
    replies = worker.run(replace(
        _template(), text="A clip.", continuation_context=saved,
        long_form_window_chunks=1, long_form_pin_anchor=True,
    ))
    assert replies[-1].finish_reason == "complete"
    ids = worker.prompts[0].input_ids
    rest = lead_in[9:]
    # The prompt holds the lead-in once: the stored rows, then only the rest of it.
    assert torch.equal(ids[-len(rest):], rest.to(ids.dtype))
    assert ids[-len(rest) - len(stored):-len(rest), :9].tolist() == stored
    # So the audio part of the prompt has no padding inside it.
    assert not (ids[-len(rest) - len(stored):, :9] == 1025).any()
    pcm = np.frombuffer(b"".join(r.audio_data for r in replies), dtype=np.float32)
    np.testing.assert_allclose(pcm, np.repeat([101.0], 30 * 512), rtol=0, atol=0.002)


def _chain_parts() -> tuple[TTSPromptBuilder, torch.Tensor, list[list[int]]]:
    """Prompt builder, and the silence that follows a first chunk of the test model."""
    builder = TTSPromptBuilder(TTSPromptConfig(text_vocab=519, quality_bucket_counts=(8,)))
    lead_in = builder.silence_lead_in()
    assert lead_in is not None
    # The rows generated after the first chunk finish its last frames.
    silence = silence_after_reference(lead_in, [[101] * 9] * 8, n_codebooks=9)
    return builder, silence, silence[:, :9].tolist()


def test_worker_chains_chunks_in_groups_that_go_back_to_the_first_chunk(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    worker = _WorkerHarness(monkeypatch)
    sentences = [
        f"Sentence {name}." for name in ("one", "two", "three", "four", "five", "six", "seven")
    ]
    replies = worker.run(replace(
        _template(), text=" ".join(sentences), quality_buckets=[3],
        long_form=True, long_form_chunk_chars=15, long_form_split_mode="sentence",
        long_form_chain_chunks=3,
    ), **_TRAILING_SILENCE)
    assert replies[-1].finish_reason == "complete"
    assert len(worker.prompts) == 7
    builder, silence, silence_rows = _chain_parts()
    first = [[101] * 9] * 30

    def after(value: int) -> list[list[int]]:
        # The reference, the silence, and then the chunk before this one.
        return [*first, *silence_rows, *([[value] * 9] * 30)]

    def prompt(
        context: str, text: str, codes: list[list[int]], *, complete: bool, alone: bool,
    ) -> torch.Tensor:
        return build_continuation_prompt(
            builder, context, text, codes, text_vocab=519,
            quality_buckets=[3 if complete else None],
            silence_rows=silence if alone else None,
        )

    one = sentences[0]
    # The first chunk is the reference: a complete utterance with no earlier audio.
    assert _has_trailing_silence_control(worker.prompts[0])
    assert not (worker.prompts[0].input_ids[:, :9] == 101).any()
    expected = [
        # A new group continues the reference alone and starts after silence.
        prompt(one, sentences[1], first, complete=False, alone=True),
        prompt(f"{one} {sentences[1]}", sentences[2], after(102), complete=False, alone=False),
        # No chunk continues the last chunk of a group, so it ends like a complete utterance.
        prompt(f"{one} {sentences[2]}", sentences[3], after(103), complete=True, alone=False),
        prompt(one, sentences[4], first, complete=False, alone=True),
        prompt(f"{one} {sentences[4]}", sentences[5], after(105), complete=False, alone=False),
        prompt(f"{one} {sentences[5]}", sentences[6], after(106), complete=True, alone=False),
    ]
    for got, want in zip(worker.prompts[1:], expected, strict=True):
        assert torch.equal(got.input_ids, want)
    # Every chunk is played once, to its end.
    pcm = np.frombuffer(b"".join(r.audio_data for r in replies), dtype=np.float32)
    np.testing.assert_allclose(
        pcm, np.repeat([float(value) for value in range(101, 108)], 30 * 512), rtol=0, atol=0.002,
    )


def test_worker_chains_chunks_after_a_saved_prompt(monkeypatch: pytest.MonkeyPatch) -> None:
    worker = _WorkerHarness(monkeypatch)
    lead_in = TTSPromptBuilder(TTSPromptConfig(text_vocab=519)).silence_lead_in()
    assert lead_in is not None
    # A saved prompt as the server loads it from a file (see the test above).
    stored = [
        *([7] * 9 for _ in range(5)),
        *(
            [int(value) if j <= k else 900 + k for j, value in enumerate(row[:9])]
            for k, row in enumerate(lead_in[:9])
        ),
    ]
    saved = TTSContinuationContext(1, "Saved prompt.", stored, [], [], reference=True)
    replies = worker.run(replace(
        _template(), text="Clip one. Clip two. Clip six.", continuation_context=saved,
        long_form=True, long_form_chunk_chars=9, long_form_split_mode="sentence",
        long_form_window_chunks=2, long_form_pin_anchor=True, long_form_chain_chunks=2,
    ))
    assert replies[-1].finish_reason == "complete"
    assert len(worker.prompts) == 3
    rest = lead_in[9:]
    alone, chained, again = (prompt.input_ids for prompt in worker.prompts)
    # A new group: the saved prompt, then only the rest of its silence.
    for ids in (alone, again):
        assert torch.equal(ids[-len(rest):], rest.to(ids.dtype))
        assert ids[-len(rest) - len(stored):-len(rest), :9].tolist() == stored
        assert not ((ids[:, :9] >= 101) & (ids[:, :9] <= 110)).any()
    # Inside a group the chunk before follows that silence.
    assert torch.all(chained[-30:, :9] == 101)
    assert torch.equal(chained[-30 - len(rest):-30], rest.to(chained.dtype))
    assert chained[-30 - len(rest) - len(stored):-30 - len(rest), :9].tolist() == stored
    pcm = np.frombuffer(b"".join(r.audio_data for r in replies), dtype=np.float32)
    np.testing.assert_allclose(pcm, np.repeat([101.0, 102.0, 103.0], 30 * 512), rtol=0, atol=0.002)


def test_closed_group_start_trial_keeps_later_chunks_chained(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    worker = _WorkerHarness(monkeypatch)
    saved = TTSContinuationContext(1, "Saved prompt.", [[7] * 9] * 10, [], [], reference=True)
    request = replace(
        _template(), text="Clip one. Clip two. Clip six. Clip ten. Clip two.",
        quality_buckets=[3], continuation_context=saved, long_form=True,
        long_form_chunk_chars=9, long_form_split_mode="sentence", long_form_chain_chunks=3,
    )
    worker.run(request, **_TRAILING_SILENCE)
    baseline = tuple(worker.prompts)
    assert [_has_trailing_silence_control(p) for p in baseline] == [
        False, False, True, False, True,
    ]

    monkeypatch.setenv("ZONOS2_EXPERIMENT_CLOSED_GROUP_START", "1")
    # Reset synthetic codes so unchanged prompts can be compared byte for byte.
    worker.prompts = []
    worker.run(request, **_TRAILING_SILENCE)
    assert [_has_trailing_silence_control(p) for p in worker.prompts] == [
        True, False, True, True, True,
    ]
    for index in (1, 2, 4):
        assert torch.equal(worker.prompts[index].input_ids, baseline[index].input_ids)
    for index in (0, 3):
        ids = worker.prompts[index].input_ids
        q = ids[:, -1] == _TRAILING_SILENCE_TOKEN
        assert torch.equal(ids[~q], baseline[index].input_ids)


def test_chain_strength_blends_against_the_reference_only_inside_the_group(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    worker = _WorkerHarness(monkeypatch)
    codes = [[7] * 9 for _ in range(10)]
    saved = TTSContinuationContext(1, "Saved prompt.", codes, [], [], reference=True)
    worker.run(replace(
        _template(), text="Clip one. Clip two. Clip six. Clip ten.", continuation_context=saved,
        long_form=True, long_form_chunk_chars=9, long_form_split_mode="sentence",
        long_form_chain_chunks=3, long_form_chain_strength=0.5,
    ))

    builder = TTSPromptBuilder(TTSPromptConfig(text_vocab=519))
    silence = builder.silence_lead_in()
    assert silence is not None
    for prompt, text in zip(worker.prompts[1:3], ("Clip two.", "Clip six."), strict=True):
        reference_only = build_continuation_prompt(
            builder, saved.anchor_text, text, codes,
            text_vocab=519, silence_rows=silence,
        )
        assert prompt.cfg_uncond_input_ids is not None
        assert torch.equal(prompt.cfg_uncond_input_ids, reference_only)
        assert len(prompt.input_ids) > len(reference_only)
        assert prompt.sampling_params.prefix_cfg_scale == 0.5
    for prompt in (worker.prompts[0], worker.prompts[3]):
        assert prompt.cfg_uncond_input_ids is None
        assert prompt.sampling_params.prefix_cfg_scale == 1.0


@pytest.mark.parametrize("final_attempt", ["initial", "retry", "failed"])
def test_chained_final_retry_never_plays_failed_frames(
    monkeypatch: pytest.MonkeyPatch, final_attempt: str,
) -> None:
    worker = _WorkerHarness(monkeypatch)
    # Read the most delayed codebook, so the assertion covers the prior
    # chunk's ending across the reference-only retry join as well.
    monkeypatch.setattr(
        vocoder, "decode_dac",
        lambda codes: codes[:, :, -1].float().repeat_interleave(512, dim=1).cpu(),
    )
    saved = TTSContinuationContext(1, "Saved prompt.", [[7] * 9] * 10, [], [], reference=True)
    def finish_prompt(msg: TTSUserMsg) -> None:
        worker.prompts.append(msg)
        attempt = len(worker.prompts)
        value = 100 + attempt
        chained = attempt in (2, 3)
        limited = attempt >= 3 and final_attempt != "initial" and (
            attempt == 3 or final_attempt == "failed"
        )
        worker.pending.append(BatchTTSTokenizerMsg([
            TTSDetokenizeMsg(
                msg.uid,
                [value - 1 if chained and col > row else value for col in range(9)],
                finished=row == 39,
                eos_frame=30 if row == 39 and not limited else None,
                finish_reason=("frame_limit" if limited else "complete") if row == 39 else None,
            ) for row in range(40)
        ]))

    monkeypatch.setattr(worker, "_backend", finish_prompt)
    replies = worker.run(replace(
        _template(), text="Clip one. Clip two. Clip six.", continuation_context=saved,
        long_form=True, long_form_chunk_chars=9, long_form_split_mode="sentence",
        long_form_chain_chunks=3, long_form_retry_final_chunk=True,
    ))
    expected = [101, 102]
    if final_attempt == "initial":
        expected = [*expected, 103]
        assert len(worker.prompts) == 3
    else:
        assert len(worker.prompts) == 4
        # The retry returns to the reference alone and removes the failed
        # prompt's in-group audio context.
        original, retry = worker.prompts[-2:]
        assert (original.input_ids[:, :9] == 102).any()
        assert not (retry.input_ids[:, :9] == 102).any()
        if final_attempt == "retry":
            expected = [*expected, 104]
    assert replies[-1].finish_reason == ("frame_limit" if final_attempt == "failed" else "complete")
    pcm = np.frombuffer(b"".join(reply.audio_data for reply in replies), dtype=np.float32)
    np.testing.assert_allclose(pcm, np.repeat(expected, 30 * 512), rtol=0, atol=0.002)


@pytest.mark.parametrize("outcome", ["recovered", "committed", "exhausted", "cancelled", "budget"])
def test_uncommitted_frame_limit_recovery_keeps_played_history(
    monkeypatch: pytest.MonkeyPatch, outcome: str,
) -> None:
    worker = _WorkerHarness(monkeypatch)
    monkeypatch.setattr(
        vocoder, "decode_dac",
        lambda codes: codes[:, :, -1].float().repeat_interleave(512, dim=1).cpu(),
    )
    saved = TTSContinuationContext(1, "Saved prompt.", [[7] * 9] * 10, [], [], reference=True)
    cancelled: list[TTSCancelMsg] = []

    def finish_prompt(msg: TTSUserMsg | TTSCancelMsg) -> None:
        if isinstance(msg, TTSCancelMsg):
            cancelled.append(msg)
            return
        worker.prompts.append(msg)
        attempt = len(worker.prompts)
        value = 100 + attempt
        carry = {2: 101, 4: 103}.get(attempt, value)
        limited = attempt == 2 or (attempt == 3 and outcome == "exhausted") or (
            attempt == 4 and outcome == "budget"
        )
        # With nine codebooks the ordinary stream holds 19 rows, then feeds
        # the decoder even if it has not yet returned any new PCM.
        rows = (21 if outcome == "committed" else 8) if limited else 40
        if attempt == 3 and outcome == "cancelled":
            worker.pending.append(AbortMsg(msg.uid))
        worker.pending.append(BatchTTSTokenizerMsg([
            TTSDetokenizeMsg(
                msg.uid, [carry if col > row else value for col in range(9)],
                finished=row == rows - 1,
                eos_frame=30 if row == rows - 1 and not limited else None,
                finish_reason=("frame_limit" if limited else "complete") if row == rows - 1 else None,
            ) for row in range(rows)
        ]))

    monkeypatch.setattr(worker, "_backend", finish_prompt)
    request = replace(
        _template(), text="Clip one. Clip two. Clip six. Clip ten.", continuation_context=saved,
        sampling_params=TTSSamplingParams(seed=42), long_form=True,
        long_form_chunk_chars=9, long_form_split_mode="sentence", long_form_window_chunks=3,
        long_form_chain_chunks=3, long_form_retry_uncommitted_chunks=True,
    )
    replies = worker.run(_roundtrip_request(request))
    expected_prompts = {"recovered": 5, "committed": 2, "exhausted": 3, "cancelled": 3, "budget": 4}
    assert len(worker.prompts) == expected_prompts[outcome]
    original = worker.prompts[1].input_ids[:, :9]
    assert (original == 101).any()
    if outcome != "committed":
        retry = worker.prompts[2]
        assert retry.sampling_params.seed == 42
        assert not (retry.input_ids[:, :9] == 101).any()
    if outcome in ("recovered", "budget"):
        resumed = worker.prompts[3].input_ids[:, :9]
        assert (resumed == 103).any()
        assert not ((resumed == 101) | (resumed == 102)).any()
    if outcome == "recovered":
        restart = worker.prompts[4].input_ids[:, :9]
        assert not ((restart >= 101) & (restart <= 104)).any()
        assert replies[-1].finish_reason == "complete"
        assert [r.chunk_end_samples for r in replies if r.chunk_end_samples] == [
            i * 30 * 512 for i in range(1, 5)
        ]
    elif outcome == "cancelled":
        assert cancelled == [TTSCancelMsg(request.uid)]
        assert not any(reply.finished for reply in replies)
    else:
        assert replies[-1].finish_reason == "frame_limit"
        assert replies[-1].continuation_context is None

    pcm = np.frombuffer(b"".join(reply.audio_data for reply in replies), dtype=np.float32)
    if outcome == "recovered":
        np.testing.assert_allclose(pcm, np.repeat([101, 103, 104, 105], 30 * 512), rtol=0, atol=0.002)
    elif outcome == "exhausted":
        np.testing.assert_allclose(pcm, np.repeat(101, 30 * 512), rtol=0, atol=0.002)
    elif outcome == "cancelled":
        assert np.all(pcm < 101.5)
    elif outcome == "committed":
        assert np.any(pcm > 101.5)
    else:
        np.testing.assert_allclose(pcm[:60 * 512], np.repeat([101, 103], 30 * 512), rtol=0, atol=0.002)


@pytest.mark.parametrize(
    "defect,retry_outcome",
    [
        ("clean", "unused"), ("quiet", "better"), ("pause", "better"),
        ("quiet", "worse"), ("quiet", "too-loud"), ("quiet", "failed"), ("restart", "better"),
    ],
)
def test_group_end_fallback_only_plays_the_selected_third_chunk(
    monkeypatch: pytest.MonkeyPatch, defect: str, retry_outcome: str,
) -> None:
    worker = _WorkerHarness(monkeypatch)
    levels = torch.full((512,), 0.1)
    levels[103] = 0.02 if defect == "quiet" else 0.1
    levels[104] = {"worse": 0.01, "too-loud": 0.8, "unused": 0.1}.get(retry_outcome, 0.12)
    if defect == "restart":
        # Chunk 3 matches chunk 2 but would jump at the next restart if it
        # sounds like chunk 1. The alternate sits between those two levels.
        levels[101] = 0.17
    levels[200] = 0.0
    monkeypatch.setattr(
        vocoder, "decode_dac",
        lambda codes: levels[codes[:, :, 0].cpu()].repeat_interleave(512, dim=1),
    )
    saved = TTSContinuationContext(1, "Saved prompt.", [[7] * 9] * 10, [], [], reference=True)

    def finish_prompt(msg: TTSUserMsg) -> None:
        worker.prompts.append(msg)
        attempt = len(worker.prompts)
        if attempt == 3 or (attempt == 4 and defect != "clean"):
            # At either submission, no PCM from chunk 3 has been played.
            sent = sum(len(reply.audio_data) // 4 for reply in worker.replies)
            assert sent < 2 * 30 * 512
        end = 260 if attempt == 3 and defect == "pause" else 30
        failure = attempt == 4 and retry_outcome == "failed"
        worker.pending.append(BatchTTSTokenizerMsg([
            TTSDetokenizeMsg(
                msg.uid, [200 if end == 260 and 10 <= i < 250 else 100 + attempt] * 9,
                finished=i == end + 9,
                eos_frame=end if i == end + 9 and not failure else None,
                finish_reason=("frame_limit" if failure else "complete") if i == end + 9 else None,
            ) for i in range(end + 10)
        ]))

    monkeypatch.setattr(worker, "_backend", finish_prompt)
    replies = worker.run(replace(
        _template(), text="Clip one. Clip two. Clip six. Clip ten.", continuation_context=saved,
        sampling_params=TTSSamplingParams(seed=42),
        long_form=True, long_form_chunk_chars=9, long_form_split_mode="sentence",
        long_form_chain_chunks=3, long_form_group_end_fallback=True,
    ))
    assert len(worker.prompts) == (4 if defect == "clean" else 5)
    if defect != "clean":
        original, retry = worker.prompts[2:4]
        assert (original.input_ids[:, :9] == 102).any()
        assert torch.equal(original.input_ids, retry.input_ids)
        assert original.sampling_params.seed == 42
        assert retry.sampling_params.seed == 45
    # A retry cannot consume a chunk index; the fourth text gets the usual reference restart.
    fourth_codes = worker.prompts[-1].input_ids[:, :9]
    assert not ((fourth_codes >= 101) & (fourth_codes <= 104)).any()
    assert worker.prompts[-1].sampling_params.seed == 42
    assert replies[-1].finish_reason == "complete"
    assert [r.chunk_end_samples for r in replies if r.chunk_end_samples] == [
        i * 30 * 512 for i in range(1, 5)
    ]
    pcm = np.frombuffer(b"".join(reply.audio_data for reply in replies), dtype=np.float32)
    selected = {"better": 0.12, "unused": 0.1}.get(retry_outcome, 0.02)
    np.testing.assert_allclose(
        pcm, np.repeat([float(levels[101]), 0.1, selected, 0.1], 30 * 512),
        rtol=0, atol=0.0001,
    )


def test_decode_probe_captures_playback_with_join_and_end_lookahead(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path,
) -> None:
    monkeypatch.setenv("ZONOS2_CAPTURE_CODES_DIR", str(tmp_path))
    monkeypatch.setattr(
        vocoder, "decode_dac",
        lambda codes: codes[:, :, -1].float().repeat_interleave(2, dim=1).cpu(),
    )
    manager = RecordingVocoder(n_codebooks=2, min_decode_chunk=2, overlap_frames=1, hop_length=2)
    head = manager.decode_frames([
        TTSDetokenizeMsg(5, row, finished=False) for row in ([11, 1025], [12, 21], [13, 22])
    ])
    manager.join(5, lookahead=[[1025, 23]], matching_frames=0)
    tail = manager.decode_frames(
        [TTSDetokenizeMsg(5, [31, 1025], finished=False), TTSDetokenizeMsg(5, [32, 51], finished=True)],
        final_lookahead=[[1025, 52]],
    )
    capture = json.loads((tmp_path / "uid-5.json").read_text())
    aligned = vocoder.shear_up(torch.tensor(capture["rows"]), capture["pad_id"])[:capture["frames"]]
    np.testing.assert_array_equal(aligned[:, 1].numpy(), [21, 22, 23, 51, 52])
    output = np.frombuffer(b"".join([*head, *tail]), dtype=np.float32)
    np.testing.assert_allclose(output, np.repeat([21, 22, 23, 51, 52], 2), rtol=0, atol=0.0001)


def test_worker_carries_a_chain_across_requests(monkeypatch: pytest.MonkeyPatch) -> None:
    worker = _WorkerHarness(monkeypatch)
    first = replace(
        _template(), text="Reference sentence.", quality_buckets=[3],
        retain_continuation=True, long_form_chain_chunks=3,
    )
    replies = worker.run(first, **_TRAILING_SILENCE)
    context = replies[-1].continuation_context
    # With chains the first response is a reference, as with retain_as_reference.
    assert context is not None and context.reference and context.completed_chunks == 1
    assert context.history_codes == [] and context.reference_lookahead == [[101] * 9] * 8
    assert _has_trailing_silence_control(worker.prompts[0])

    primed: list[int] = []
    prime = vocoder.TTSVocoderManager.prime

    def record_prime(manager: vocoder.TTSVocoderManager, uid: int, frames: list[list[int]]) -> None:
        primed.append(frames[-1][0])
        prime(manager, uid, frames)

    monkeypatch.setattr(vocoder.TTSVocoderManager, "prime", record_prime)
    texts = ["Clip one.", "Clip two.", "Clip three.", "Clip four."]
    for number, text in enumerate(texts, start=1):
        clip = replace(first, uid=number + 1, text=text, continuation_context=context)
        replies = worker.run(_roundtrip_request(clip), **_TRAILING_SILENCE)
        context = replies[-1].continuation_context
        assert context is not None and context.reference
        assert context.completed_chunks == number + 1
        # Only the newest chunk of the current group is kept for the next request.
        assert context.history_text == [text]
        assert context.history_codes == [[[101 + number] * 9] * 30]
        pcm = np.frombuffer(b"".join(r.audio_data for r in replies), dtype=np.float32)
        np.testing.assert_allclose(pcm, np.repeat([101.0 + number], 30 * 512), rtol=0, atol=0.002)

    builder, silence, silence_rows = _chain_parts()
    anchor = [[101] * 9] * 30

    def prompt(
        context_text: str, text: str, codes: list[list[int]], *, complete: bool, alone: bool,
    ) -> torch.Tensor:
        return build_continuation_prompt(
            builder, context_text, text, codes, text_vocab=519,
            quality_buckets=[3 if complete else None],
            silence_rows=silence if alone else None,
        )

    def after(value: int) -> list[list[int]]:
        return [*anchor, *silence_rows, *([[value] * 9] * 30)]

    expected = [
        prompt("Reference sentence.", texts[0], anchor, complete=False, alone=True),
        prompt(f"Reference sentence. {texts[0]}", texts[1], after(102), complete=False, alone=False),
        # The next request goes back to the reference, so this response ends like
        # a complete utterance although it is saved.
        prompt(f"Reference sentence. {texts[1]}", texts[2], after(103), complete=True, alone=False),
        # The saved context still holds the third clip, and the prompt leaves it out.
        prompt("Reference sentence.", texts[3], anchor, complete=False, alone=True),
    ]
    for got, want in zip(worker.prompts[1:], expected, strict=True):
        assert torch.equal(got.input_ids, want)
    # The decoder starts from the clip before only where the prompt continues that clip.
    assert primed == [102, 103]


def test_worker_keeps_only_chunks_of_the_current_group(monkeypatch: pytest.MonkeyPatch) -> None:
    worker = _WorkerHarness(monkeypatch)
    sentences = [f"Sentence {name}." for name in ("one", "two", "three", "four", "five", "six")]
    replies = worker.run(replace(
        _template(), text=" ".join(sentences),
        long_form=True, long_form_chunk_chars=15, long_form_split_mode="sentence",
        # A window of three keeps two earlier chunks, where the group has them.
        long_form_window_chunks=3, long_form_chain_chunks=3,
    ))
    assert replies[-1].finish_reason == "complete"

    def heard(prompt: TTSUserMsg) -> set[int]:
        audio = prompt.input_ids[:, :9]
        return set(audio[(audio >= 101) & (audio <= 110)].tolist())

    assert [heard(prompt) for prompt in worker.prompts] == [
        set(),
        {101},
        {101, 102},
        {101, 102, 103},
        # A new group: nothing of the group before it is left in the prompt.
        {101},
        {101, 105},
    ]


def test_worker_finishes_a_played_reference_with_its_own_rows(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    worker = _WorkerHarness(monkeypatch)
    width = 9
    segments = [
        [[offset + frame * width + cb for cb in range(width)] for frame in range(length)]
        for offset, length in ((21, 47), (533, 52))
    ]

    def send_frames(msg: TTSUserMsg) -> None:
        aligned = segments[len(worker.prompts)]
        worker.prompts.append(msg)
        eos = len(aligned)
        # The clip starts after silence, so its first rows hold no code of the reference.
        raw = [
            [aligned[i - cb][cb] if 0 <= i - cb < eos else 1025 for cb in range(width)]
            for i in range(eos + width)
        ]
        worker.pending.append(BatchTTSTokenizerMsg([
            TTSDetokenizeMsg(
                uid=msg.uid, audio_codes=row, finished=i == len(raw) - 1,
                eos_frame=eos if i >= eos else None,
                finish_reason="complete" if i == len(raw) - 1 else None,
            )
            for i, row in enumerate(raw)
        ]))

    monkeypatch.setattr(worker, "_backend", send_frames)
    monkeypatch.setattr(
        vocoder, "decode_dac",
        lambda codes: codes.sum(dim=-1).float().repeat_interleave(512, dim=1).cpu(),
    )
    played = worker.run(replace(
        _template(), retain_continuation=True, retain_as_reference=True, defer_audio_tail=True,
    ))
    reference = played[-1]
    assert reference.continuation_context is not None and reference.audio_tail is not None
    clip = worker.run(replace(
        _template(2), text="Next.", continuation_context=reference.continuation_context,
        audio_tail=reference.audio_tail,
    ))
    assert clip[-1].finish_reason == "complete"
    # The reference is played to its end with the rows saved for it, then the clip follows.
    pcm = np.frombuffer(b"".join(r.audio_data for r in [*played, *clip]), dtype=np.float32)
    expected = [sum(row) for segment in segments for row in segment]
    np.testing.assert_allclose(pcm, np.repeat(expected, 512), rtol=0, atol=0.002)


@pytest.mark.parametrize("link_short_chunk", [False, True])
def test_worker_preserves_playback_tokens_across_short_branch_seams(
    monkeypatch: pytest.MonkeyPatch, link_short_chunk: bool,
) -> None:
    worker = _WorkerHarness(monkeypatch)
    lengths = (47, 1, 3, 52)
    delay = 8
    generated = [
        [[(offset + i * 9 + j) % 1024 for j in range(9)] for i in range(length + delay)]
        for offset, length in zip((31, 349, 476, 503), lengths, strict=True)
    ]
    # The decoder must see both sides together, but each frame must get its own
    # delayed codes. If chunk 3's prompt ends with chunk 2, it can fill chunk 2's
    # delay without changing chunk 1's already preserved ending.
    monkeypatch.setattr(
        vocoder, "decode_dac",
        lambda codes: codes.sum(dim=-1).float().repeat_interleave(512, dim=1).cpu(),
    )

    def render(
        i: int, uid: int, parent: TTSContinuationContext | None, tail: TTSAudioTail | None,
    ) -> tuple[bytes, TTSAudioReply]:
        rows = generated[i]
        defer = i < 3

        def send_frames(msg: TTSUserMsg) -> None:
            worker.pending.append(BatchTTSTokenizerMsg([
                TTSDetokenizeMsg(
                    msg.uid, row, finished=k == len(rows) - 1,
                    eos_frame=lengths[i] if k == len(rows) - 1 else None,
                    finish_reason="complete" if k == len(rows) - 1 else None,
                )
                for k, row in enumerate(rows)
            ]))

        monkeypatch.setattr(worker, "_backend", send_frames)
        replies = worker.run(_roundtrip_request(replace(
            _template(uid), long_form=False, retain_continuation=defer, defer_audio_tail=defer,
            continuation_context=parent, audio_tail=tail,
        )))
        reply = _roundtrip_reply(replies[-1])
        assert reply.finish_reason == "complete"
        return b"".join(r.audio_data for r in replies), reply

    def expected_audio(*groups: tuple[list[list[int]], int]) -> np.ndarray:
        sums = [sum(rows[i + j][j] for j in range(9)) for rows, n in groups for i in range(n)]
        return np.repeat(sums, 512)

    a, b, c, d = generated
    groups = (
        ((a, 47), ([b[0], *c], 4))
        if link_short_chunk else ((a, 47), (b, 1), (c, 3))
    )
    reference = _context()
    first, first_reply = render(0, 1, None, None)
    assert first_reply.audio_tail is not None
    second, second_reply = render(1, 2, reference, first_reply.audio_tail)
    assert second_reply.audio_tail is not None and second_reply.continuation_context is not None
    assert second_reply.continuation_context.history_codes == [b[:1]]
    third, third_reply = render(
        2, 3, second_reply.continuation_context if link_short_chunk else reference, second_reply.audio_tail,
    )
    tail = third_reply.audio_tail
    assert tail is not None
    prefix = first + second + third
    finished = worker.run(TTSFinishAudioMsg(4, tail))[-1]
    np.testing.assert_allclose(
        np.frombuffer(prefix + finished.audio_data, dtype=np.float32),
        expected_audio(*groups), rtol=0, atol=0.001,
    )
    final, final_reply = render(3, 5, reference, tail)
    retry, _ = render(3, 6, reference, tail)
    assert final_reply.audio_tail is None
    assert final == retry
    assert worker.run(TTSFinishAudioMsg(7, tail))[-1] == replace(finished, uid=7)
    np.testing.assert_allclose(
        np.frombuffer(prefix + final, dtype=np.float32),
        expected_audio(*groups, (d, 52)), rtol=0, atol=0.001,
    )


def test_worker_checks_playback_against_the_prefix_actually_used(monkeypatch: pytest.MonkeyPatch) -> None:
    worker = _WorkerHarness(monkeypatch)
    monkeypatch.setattr(
        vocoder, "decode_dac",
        lambda codes: codes.sum(dim=-1).float().repeat_interleave(512, dim=1).cpu(),
    )
    # The model and playback IDs could stay linked at every request, but an
    # anchor-only prompt stops including the just-played chunk after the first.
    template = replace(_template(), long_form_window_chunks=1, long_form=False)
    request = replace(template, retain_continuation=True, defer_audio_tail=True)
    first = worker.run(request)
    second = worker.run(replace(
        request, uid=2, continuation_context=first[-1].continuation_context, audio_tail=first[-1].audio_tail,
    ))
    assert second[-1].continuation_context is not None and second[-1].audio_tail is not None
    final = worker.run(replace(
        template, uid=3, continuation_context=second[-1].continuation_context,
        audio_tail=second[-1].audio_tail,
    ))
    audio = np.frombuffer(b"".join(r.audio_data for r in first + second + final), dtype=np.float32)
    # "101" actually used in chunk 2's prompt: let chunk 2's rows complete its
    # ending. "102" not used in chunk 3's prompt: keep its original ending.
    expected = [
        *([101 * 9] * 22), *(101 * i + 102 * (9 - i) for i in range(8, 0, -1)),
        *([102 * 9] * 30), *([103 * 9] * 30),
    ]
    np.testing.assert_allclose(audio, np.repeat(expected, 512), rtol=0, atol=0.001)


def test_matching_prefixes_keep_the_continuous_decoder_output(monkeypatch: pytest.MonkeyPatch) -> None:
    chunks = ("First sentence.", "Second sentence.", "Last sentence.")
    template = replace(
        _template(), long_form=True, long_form_chunk_chars=16, long_form_split_mode="sentence",
    )

    def decode_with_right_context(codes: torch.Tensor) -> torch.Tensor:
        current = codes.sum(dim=-1).float()
        # Make the decoded frame depend on the next frame's codes.
        right = torch.nn.functional.pad(current[:, 1:], (0, 1))
        return (current + right).repeat_interleave(512, dim=1).cpu()

    worker = _WorkerHarness(monkeypatch)
    monkeypatch.setattr(vocoder, "decode_dac", decode_with_right_context)
    whole = worker.run(replace(template, text=" ".join(chunks)))
    whole_prompts = [p.input_ids for p in worker.prompts]
    assert len(whole_prompts) == len(chunks)

    worker = _WorkerHarness(monkeypatch)
    monkeypatch.setattr(vocoder, "decode_dac", decode_with_right_context)
    first = worker.run(replace(
        template, text=" ".join(chunks[:-1]), retain_continuation=True, defer_audio_tail=True,
    ))
    saved = _roundtrip_reply(first[-1])
    assert saved.audio_tail is not None and saved.continuation_context is not None
    final = worker.run(_roundtrip_request(replace(
        template, uid=2, text=chunks[-1],
        continuation_context=saved.continuation_context, audio_tail=saved.audio_tail,
    )))
    assert all(
        torch.equal(prev, new.input_ids)
        for prev, new in zip(whole_prompts, worker.prompts, strict=True)
    )
    continuous_pcm = b"".join(r.audio_data for r in whole)
    assert len(continuous_pcm) == 3 * 30 * 512 * 4
    assert b"".join(r.audio_data for r in first + final) == continuous_pcm


def test_worker_rejects_oversized_prompt_and_incomplete_context(monkeypatch: pytest.MonkeyPatch) -> None:
    worker = _WorkerHarness(monkeypatch)
    replies = worker.run(replace(_template(), retain_continuation=True, max_prompt_frames=1))
    assert replies[-1].finished
    assert "model context" in str(replies[-1].error)
    assert not worker.prompts
    worker.eos_frame = None
    worker.finish_reason = "frame_limit"
    replies = worker.run(replace(_template(), retain_continuation=True))
    assert replies[-1].continuation_context is None
    assert replies[-1].continuation_error
    assert replies[-1].finish_reason == "frame_limit"


def test_worker_stops_long_form_at_first_incomplete_chunk(monkeypatch: pytest.MonkeyPatch) -> None:
    worker = _WorkerHarness(monkeypatch)
    worker.finish_reason = "frame_limit"  # EOS seen, but delayed codebooks did not finish.
    result = worker.run(replace(
        _template(), text="The first sentence. The second sentence.", retain_continuation=True,
        long_form=True, long_form_chunk_chars=20, long_form_split_mode="sentence",
    ))
    assert len(worker.prompts) == 1
    assert result[-1].finished
    assert result[-1].finish_reason == "frame_limit"
    assert result[-1].continuation_context is None
    assert len(b"".join(reply.audio_data for reply in result)) == 30 * 512 * 4


def test_prompt_budget_includes_speaker_markers(monkeypatch: pytest.MonkeyPatch) -> None:
    worker = _WorkerHarness(monkeypatch)
    request = replace(_template(), retain_continuation=True, speaker_embedding=torch.ones(3))
    options = {"speaker_background_num_buckets": 2, "accurate_mode_num_buckets": 1}
    worker.run(request, **options)
    prompt_frames = len(worker.prompts[-1].input_ids)
    replies = worker.run(replace(request, uid=2, max_prompt_frames=prompt_frames), **options)
    assert replies[-1].error
    assert len(worker.prompts) == 1


def test_continuation_reuses_prefix_guidance(monkeypatch: pytest.MonkeyPatch) -> None:
    worker = _WorkerHarness(monkeypatch)
    request = replace(
        _template(), text="Next paragraph.", retain_continuation=True,
        continuation_context=_context(), sampling_params=TTSSamplingParams(prefix_cfg_scale=1.2),
    )
    worker.run(request)
    fresh = TTSPromptBuilder(TTSPromptConfig(text_vocab=519)).build(request.text)
    unconditioned = worker.prompts[-1].cfg_uncond_input_ids
    assert unconditioned is not None
    assert torch.equal(unconditioned, fresh)


def _frontend(
    monkeypatch: pytest.MonkeyPatch,
    worker: _WorkerHarness,
    incoming: asyncio.Queue[TTSAudioReply] | None = None,
) -> api_server.FrontendManager:
    inbox: asyncio.Queue[TTSAudioReply] = incoming if incoming is not None else asyncio.Queue()

    async def send(msg: TTSTokenizeMsg | TTSFinishAudioMsg) -> None:
        # Exercise the real cross-process message codecs as well as the worker.
        wire = msgpack.packb(BaseTokenizerMsg.encoder(cast(Any, msg)), use_bin_type=True)
        decoded: object = BaseTokenizerMsg.decoder(msgpack.unpackb(wire, raw=False))
        assert isinstance(decoded, (TTSTokenizeMsg, TTSFinishAudioMsg))
        for reply in worker.run(decoded):
            await inbox.put(_roundtrip_reply(reply))

    config: Any = SimpleNamespace(
        num_tokenizer=0, max_seq_len=2048,
        model_config=SimpleNamespace(speaker_enabled=False),
    )
    sender: Any = SimpleNamespace(put=send, stop=lambda: None)
    receiver: Any = SimpleNamespace(get=inbox.get, stop=lambda: None)
    manager = api_server.FrontendManager(config, sender, receiver)
    monkeypatch.setattr(api_server, "_GLOBAL_STATE", manager)
    return manager


def test_http_chaining_inherits_speaker_and_supports_final_stream(monkeypatch: pytest.MonkeyPatch) -> None:
    worker = _WorkerHarness(monkeypatch)
    speaker = torch.tensor([0.1, 0.2, 0.3])

    async def resolve_speaker(**kwargs: Any) -> torch.Tensor:
        return speaker

    monkeypatch.setattr(api_server, "_resolve_speaker_embedding", resolve_speaker)

    async def scenario() -> None:
        state = _frontend(monkeypatch, worker)
        first = await api_server.tts_generate(
            api_server.TTSGenerateRequest(
                text="First paragraph.", retain_continuation=True, stream=False, temperature=0.8,
            ), "owner",
        )
        key = first.headers["X-TTS-Continuation-ID"]
        assert state.continuations.get(key, "owner").speaker_embedding is not None
        second = await api_server.tts_generate(
            api_server.TTSGenerateRequest(text="Second paragraph.", continuation_of=key, stream=False),
            "owner",
        )
        next_key = second.headers["X-TTS-Continuation-ID"]
        assert next_key != key
        assert worker.prompts[-1].sampling_params.temperature == 0.8
        embedding = worker.prompts[-1].speaker_embedding
        assert embedding is not None
        assert torch.equal(embedding, speaker)
        last = await api_server.tts_generate(
            api_server.TTSGenerateRequest(
                text="Third paragraph.", continuation_of=next_key, retain_continuation=False, stream=True,
            ), "owner",
        )
        assert "X-TTS-Continuation-ID" not in last.headers
        body_parts: list[bytes] = []

        async def receive() -> Message:
            return await asyncio.Future[Message]()

        async def send(message: Message) -> None:
            if message["type"] == "http.response.body":
                body_parts.append(message["body"])

        await last({"type": "http", "asgi": {"spec_version": "2.3"}}, receive, send)
        pcm = b"".join(body_parts)
        assert len(pcm) == 30 * 512 * 4  # Final request keeps its normal ending.
        assert not state.ack_map and not state.event_map and not state.start_time_map

    asyncio.run(scenario())


@pytest.mark.parametrize("owner, expected", [(None, 400), ("owner", 404)])
def test_http_missing_session_and_unknown_id(monkeypatch: pytest.MonkeyPatch, owner: str | None, expected: int) -> None:
    worker = _WorkerHarness(monkeypatch)

    async def scenario() -> None:
        _frontend(monkeypatch, worker)
        with pytest.raises(HTTPException) as error:
            await api_server.tts_generate(
                api_server.TTSGenerateRequest(text="Next.", continuation_of="unknown"), owner,
            )
        assert error.value.status_code == expected
        assert not worker.prompts

    asyncio.run(scenario())


@pytest.mark.parametrize("stream", [False, True])
def test_http_route_returns_custom_header_and_pcm(monkeypatch: pytest.MonkeyPatch, stream: bool) -> None:
    worker = _WorkerHarness(monkeypatch)
    _frontend(monkeypatch, worker)
    with TestClient(api_server.app) as client:
        response = client.post(
            "/tts/generate", headers={"X-TTS-Session-ID": "owner"},
            json={"text": "First paragraph.", "retain_continuation": True, "stream": stream},
        )
        assert response.status_code == 200
        assert response.headers["content-type"] == "audio/pcm"
        assert len(response.content) == 30 * 512 * 4
        last = client.post(
            "/tts/generate", headers={"X-TTS-Session-ID": "owner"},
            json={
                "text": "The ending.", "stream": stream,
                "continuation_of": response.headers["X-TTS-Continuation-ID"],
                "retain_continuation": False,
            },
        )
        assert last.status_code == 200
        assert "X-TTS-Continuation-ID" not in last.headers
        assert len(last.content) == 30 * 512 * 4


def test_http_reports_internal_chunk_boundaries_only_when_requested(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    worker = _WorkerHarness(monkeypatch)
    _frontend(monkeypatch, worker)
    request = {
        "text": "Sentence one. Sentence two. Sentence three. Sentence four.",
        "long_form": True, "long_form_chunk_chars": 15,
        "long_form_split_mode": "sentence", "long_form_chain_chunks": 3,
        "stream": False,
    }
    with TestClient(api_server.app) as client:
        ordinary = client.post("/tts/generate", json=request)
        assert ordinary.status_code == 200
        assert "x-tts-chunk-end-samples" not in ordinary.headers
        measured = client.post(
            "/tts/generate", json={**request, "report_chunk_boundaries": True},
        )
        assert measured.status_code == 200
        assert measured.headers["x-tts-chunk-end-samples"] == ",".join(
            str(i * 30 * 512) for i in range(1, 5)
        )
        assert len(measured.content) == 4 * 30 * 512 * 4
        # The fake backend changes its generated codes between requests, but
        # reporting boundaries does not change the first prompt sent to it.
        assert torch.equal(worker.prompts[0].input_ids, worker.prompts[4].input_ids)
        unsupported = client.post(
            "/tts/generate", json={**request, "report_chunk_boundaries": True, "stream": True},
        )
        assert unsupported.status_code == 400


@pytest.mark.parametrize("stream", [False, True])
def test_audio_track_order_is_separate_from_model_branches(
    monkeypatch: pytest.MonkeyPatch, stream: bool,
) -> None:
    worker = _WorkerHarness(monkeypatch)
    manager = _frontend(monkeypatch, worker)
    owner = {"X-TTS-Session-ID": "owner"}
    with TestClient(api_server.app) as client:
        def generate(text: str, **options: Any) -> HTTPResponse:
            response = client.post(
                "/tts/generate", headers=owner, json={"text": text, "stream": stream, **options},
            )
            assert response.status_code == 200
            return response

        a = generate("First.", retain_continuation=True, defer_audio_tail=True)
        anchor = a.headers["X-TTS-Continuation-ID"]
        a_tail = a.headers["X-TTS-Audio-Tail-ID"]
        assert a.content
        bad_owner = {"X-TTS-Session-ID": "wrong"}
        status_path = a.headers["X-TTS-Audio-Status-URL"]
        assert client.get(status_path, headers=bad_owner).status_code == 404
        assert client.post(status_path + "/finish", headers=bad_owner).status_code == 404
        assert client.delete(status_path, headers=bad_owner).status_code == 404
        assert client.get(status_path, headers=owner).json() == {
            "finish_reason": "complete", "audio_tail_pending": True, "usable": True,
        }
        c = generate(
            "After first.", continuation_of=anchor, audio_tail_of=a_tail,
            retain_continuation=False, defer_audio_tail=True,
        )
        assert "X-TTS-Continuation-ID" not in c.headers
        assert client.get(c.headers["X-TTS-Audio-Status-URL"], headers=owner).json() == {
            "finish_reason": "complete", "audio_tail_pending": True, "usable": False,
        }
        assert client.delete(status_path, headers=owner).status_code == 204
        assert client.get(f"/tts/continuations/{anchor}", headers=owner).json()["usable"]
        b = generate(
            "Branch from first.", continuation_of=anchor,
            audio_tail_of=c.headers["X-TTS-Audio-Tail-ID"], defer_audio_tail=True,
        )
        d = generate(
            "Guten Tag.", language="de", retain_continuation=True,
            audio_tail_of=b.headers["X-TTS-Audio-Tail-ID"], defer_audio_tail=True,
        )
        e = generate(
            "Branch again.", continuation_of=anchor,
            audio_tail_of=d.headers["X-TTS-Audio-Tail-ID"], defer_audio_tail=True,
        )
        final_status = e.headers["X-TTS-Audio-Status-URL"]
        ending = client.post(final_status + "/finish", headers=owner)
        assert ending.status_code == 200 and ending.headers["X-TTS-Generation-Status"] == "complete"
        assert client.post(final_status + "/finish", headers=owner).content == ending.content
        assert client.delete(final_status, headers=owner).status_code == 204
        assert client.post(final_status + "/finish", headers=owner).status_code == 404
        combined = np.frombuffer(
            b"".join(part.content for part in (a, c, b, d, e, ending)), dtype=np.float32,
        )
        assert combined.size == 5 * 30 * 512
        # The fake decoder is constant per phrase, so each must occupy its exact slot.
        expected = np.repeat(np.arange(101, 106, dtype=np.float32), 30 * 512)
        np.testing.assert_allclose(combined, expected, rtol=0, atol=2e-5)
        assert len(worker.prompts) == 5
        assert not manager.active_workers


@pytest.mark.parametrize("stream", [False, True])
def test_browser_on_another_origin_can_read_every_tts_header(
    monkeypatch: pytest.MonkeyPatch, stream: bool,
) -> None:
    worker = _WorkerHarness(monkeypatch)
    _frontend(monkeypatch, worker)
    with TestClient(api_server.app) as client:
        response = client.post(
            "/tts/generate",
            headers={"X-TTS-Session-ID": "owner", "Origin": "https://app.example"},
            json={
                "text": "First.", "stream": stream,
                "retain_continuation": True, "defer_audio_tail": True,
            },
        )
    assert response.status_code == 200
    assert response.headers["X-TTS-Fixed-Reference"] == "none"
    sent = {name.lower() for name in response.headers if name.lower().startswith("x-tts-")}
    # A stream starts before the outcome is known, so it has no generation status header.
    assert sent == {
        "x-tts-continuation-id", "x-tts-continuation-status-url",
        "x-tts-audio-tail-id", "x-tts-audio-status-url", "x-tts-fixed-reference",
        *([] if stream else ["x-tts-generation-status"]),
    }
    exposed = response.headers["access-control-expose-headers"].lower().split(", ")
    assert sent <= set(exposed)


def test_http_reference_clips_reuse_one_reference_and_save_nothing(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    worker = _WorkerHarness(monkeypatch)
    _frontend(monkeypatch, worker)
    owner = {"X-TTS-Session-ID": "owner"}
    with TestClient(api_server.app) as client:
        def post(**body: Any) -> HTTPResponse:
            reply: HTTPResponse = client.post(
                "/tts/generate", headers=owner, json={"stream": False, **body},
            )
            return reply

        reference = post(text="The reference sentence.", retain_as_reference=True)
        assert reference.status_code == 200
        key = reference.headers["X-TTS-Continuation-ID"]
        status = reference.headers["X-TTS-Continuation-Status-URL"]
        assert client.get(status, headers=owner).json()["usable"]

        clips = [post(text=text, continuation_of=key) for text in ("First clip.", "Second clip.")]
        for clip in clips:
            assert clip.status_code == 200
            assert clip.headers["X-TTS-Generation-Status"] == "complete"
            # A clip continues the reference alone, so it has no context to pass on.
            assert "X-TTS-Continuation-ID" not in clip.headers
            assert len(clip.content) == 30 * 512 * 4
        for prompt in worker.prompts[1:]:
            audio = prompt.input_ids[:, :9]
            assert set(audio[(audio >= 101) & (audio <= 110)].tolist()) == {101}

        rejected = {
            "chained": post(text="Next.", continuation_of=key, retain_continuation=True),
            "nested": post(text="Next.", continuation_of=key, retain_as_reference=True),
            "session": client.post(
                "/tts/generate", json={"text": "No session.", "retain_as_reference": True},
            ),
        }
        assert {name: reply.status_code for name, reply in rejected.items()} == dict.fromkeys(
            rejected, 400
        )
        assert "cannot save context" in rejected["chained"].json()["detail"]
        assert "starts a new context" in rejected["nested"].json()["detail"]
        assert len(worker.prompts) == 3
        assert client.get(status, headers=owner).json()["usable"]

        # An ordinary saved context still passes its context on by default.
        plain = post(text="A chain starts here.", retain_continuation=True)
        linked = post(text="It goes on.", continuation_of=plain.headers["X-TTS-Continuation-ID"])
        assert "X-TTS-Continuation-ID" in linked.headers


def test_http_chains_let_reference_clips_pass_their_context_on(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    worker = _WorkerHarness(monkeypatch)
    _frontend(monkeypatch, worker)
    owner = {"X-TTS-Session-ID": "owner"}
    with TestClient(api_server.app) as client:
        def post(**body: Any) -> HTTPResponse:
            reply: HTTPResponse = client.post(
                "/tts/generate", headers=owner, json={"stream": False, **body},
            )
            return reply

        rejected = {
            "tail": post(text="A.", long_form_chain_chunks=3, defer_audio_tail=True),
            "window": post(text="A.", long_form_chain_chunks=3, long_form_window_chunks=1),
        }
        assert {name: reply.status_code for name, reply in rejected.items()} == dict.fromkeys(
            rejected, 400
        )
        assert "audio tails" in rejected["tail"].json()["detail"]
        assert "long_form_window_chunks" in rejected["window"].json()["detail"]
        assert post(text="A.", long_form_chain_chunks=0).status_code == 422
        assert not worker.prompts
        # Groups of one need no window: every chunk continues the first one alone.
        alone = post(text="A.", long_form_chain_chunks=1, long_form_window_chunks=1)
        assert alone.status_code == 200

        reference = post(
            text="The reference sentence.", retain_as_reference=True, long_form_chain_chunks=3,
        )
        key = reference.headers["X-TTS-Continuation-ID"]
        # With chains a clip made from a reference passes its context on.
        first = post(text="First clip.", continuation_of=key, retain_continuation=True)
        assert first.status_code == 200
        next_key = first.headers["X-TTS-Continuation-ID"]
        second = post(text="Second clip.", continuation_of=next_key, retain_continuation=True)
        assert second.status_code == 200
        # The second clip continues the reference and the first clip.
        audio = worker.prompts[-1].input_ids[:, :9]
        assert set(audio[(audio >= 101) & (audio <= 110)].tolist()) == {102, 103}
        # The first clip went back to the reference alone.
        audio = worker.prompts[-2].input_ids[:, :9]
        assert set(audio[(audio >= 101) & (audio <= 110)].tolist()) == {102}

        # The group size belongs to the first request, and audio tails stay out.
        prompts = len(worker.prompts)
        override = post(text="Next.", continuation_of=next_key, long_form_chain_chunks=2)
        tail = post(text="Next.", continuation_of=next_key, defer_audio_tail=True)
        assert override.status_code == tail.status_code == 400
        assert "long_form_chain_chunks" in override.json()["detail"]
        assert "audio tails" in tail.json()["detail"]
        assert len(worker.prompts) == prompts


def test_failed_track_attempt_can_retry_the_same_audio_tail(monkeypatch: pytest.MonkeyPatch) -> None:
    worker = _WorkerHarness(monkeypatch)
    _frontend(monkeypatch, worker)
    headers = {"X-TTS-Session-ID": "owner"}
    with TestClient(api_server.app) as client:
        a = client.post("/tts/generate", headers=headers, json={
            "text": "First.", "stream": True, "defer_audio_tail": True,
        })
        body = {"text": "Second.", "stream": True, "audio_tail_of": a.headers["X-TTS-Audio-Tail-ID"]}
        worker.finish_reason = "frame_limit"
        failed = client.post("/tts/generate", headers=headers, json={**body, "defer_audio_tail": True})
        assert client.get(failed.headers["X-TTS-Audio-Status-URL"], headers=headers).json() == {
            "finish_reason": "frame_limit", "audio_tail_pending": False, "usable": False,
        }
        assert client.post(
            failed.headers["X-TTS-Audio-Status-URL"] + "/finish", headers=headers,
        ).status_code == 409
        worker.finish_reason = "complete"
        b = client.post("/tts/generate", headers=headers, json=body)
        assert client.get(b.headers["X-TTS-Audio-Status-URL"], headers=headers).json() == {
            "finish_reason": "complete", "audio_tail_pending": False, "usable": False,
        }
        assert len(a.content + b.content) == 2 * 30 * 512 * 4


def test_http_rejects_retention_without_any_context(monkeypatch: pytest.MonkeyPatch) -> None:
    worker = _WorkerHarness(monkeypatch)
    _frontend(monkeypatch, worker)
    body = {
        "text": "First.", "stream": False,
        "long_form_window_chunks": 1, "long_form_pin_anchor": False,
    }
    with TestClient(api_server.app) as client:
        retained = client.post(
            "/tts/generate", headers={"X-TTS-Session-ID": "owner"},
            json={**body, "retain_continuation": True},
        )
        assert retained.status_code == 400
        assert not worker.prompts
        assert client.post("/tts/generate", json=body).status_code == 200
        pinned = client.post(
            "/tts/generate", headers={"X-TTS-Session-ID": "owner"},
            json={**body, "long_form_pin_anchor": True, "retain_continuation": True},
        )
        assert pinned.status_code == 200
        status = client.get(
            pinned.headers["X-TTS-Continuation-Status-URL"],
            headers={"X-TTS-Session-ID": "owner"},
        )
        assert status.json()["usable"] is True


def test_http_one_slot_allows_only_a_nonretained_child(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("ZONOS2_CONTINUATION_MAX_ENTRIES", "1")
    worker = _WorkerHarness(monkeypatch)
    _frontend(monkeypatch, worker)
    headers = {"X-TTS-Session-ID": "owner"}
    with TestClient(api_server.app) as client:
        first = client.post(
            "/tts/generate", headers=headers,
            json={"text": "First.", "retain_continuation": True, "stream": False},
        )
        parent = first.headers["X-TTS-Continuation-ID"]
        body = {"text": "Next.", "continuation_of": parent, "stream": False}
        blocked = client.post("/tts/generate", headers=headers, json=body)
        assert blocked.status_code == 503
        assert len(worker.prompts) == 1
        last = client.post(
            "/tts/generate", headers=headers, json={**body, "retain_continuation": False},
        )
        assert last.headers["X-TTS-Generation-Status"] == "complete"
        assert "X-TTS-Continuation-ID" not in last.headers
        status = client.get(first.headers["X-TTS-Continuation-Status-URL"], headers=headers)
        assert status.json()["usable"] is True


def test_http_can_branch_from_a_ready_id_and_continue_a_child(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("ZONOS2_CONTINUATION_MAX_ENTRIES", "3")
    worker = _WorkerHarness(monkeypatch)

    async def scenario() -> None:
        state = _frontend(monkeypatch, worker)
        first = await api_server.tts_generate(
            api_server.TTSGenerateRequest(text="First.", retain_continuation=True, stream=False),
            "owner",
        )
        parent = first.headers["X-TTS-Continuation-ID"]
        sent: asyncio.Queue[BaseTokenizerMsg] = asyncio.Queue()
        submit = state.send_tokenizer.put

        async def start(text: str) -> Response:
            result = await api_server.tts_generate(
                api_server.TTSGenerateRequest(
                    text=text, continuation_of=parent, retain_continuation=True, stream=True,
                ),
                "owner",
            )
            assert isinstance(result, Response)
            return result

        with monkeypatch.context() as mp:
            mp.setattr(state.send_tokenizer, "put", sent.put)
            left, right = await asyncio.gather(start("Left."), start("Right."))
            left_id = left.headers["X-TTS-Continuation-ID"]
            right_id = right.headers["X-TTS-Continuation-ID"]
            assert len({parent, left_id, right_id}) == 3
            assert state.continuations.status(left_id, "owner").status == "pending"
            assert state.continuations.status(right_id, "owner").status == "pending"
            with pytest.raises(HTTPException) as early:
                await api_server.tts_generate(
                    api_server.TTSGenerateRequest(text="Too soon.", continuation_of=left_id),
                    "owner",
                )
            assert early.value.status_code == 409
            with pytest.raises(HTTPException) as busy:
                await api_server.tts_generate(
                    api_server.TTSGenerateRequest(text="Unrelated.", retain_continuation=True),
                    "other",
                )
            assert busy.value.status_code == 503
            assert sent.qsize() == 2

        async def receive() -> Message:
            return await asyncio.Future[Message]()

        async def send(_: Message) -> None:
            pass

        await submit(sent.get_nowait())
        await submit(sent.get_nowait())
        scope = {"type": "http", "asgi": {"spec_version": "2.3"}}
        await asyncio.wait_for(
            asyncio.gather(left(scope, receive, send), right(scope, receive, send)), timeout=2,
        )
        assert state.continuations.status(parent, "owner").usable
        for key, text in ((left_id, "Left."), (right_id, "Right.")):
            context = state.continuations.get(key, "owner").continuation_context
            assert context is not None
            assert context.anchor_text == "First."
            assert context.history_text == [text]

        next_step = await api_server.tts_generate(
            api_server.TTSGenerateRequest(
                text="Third.", continuation_of=left_id, retain_continuation=True, stream=False,
            ),
            "owner",
        )
        assert next_step.headers["X-TTS-Generation-Status"] == "complete"
        key = next_step.headers["X-TTS-Continuation-ID"]
        assert key not in {parent, left_id, right_id}
        assert state.continuations.status(key, "owner").usable
        assert state.continuations.status(right_id, "owner").usable

    asyncio.run(scenario())


@pytest.mark.parametrize("stream", [False, True])
@pytest.mark.parametrize("early_eos", [None, 30])
def test_http_reports_truncation_and_retries_from_last_good_id(
    monkeypatch: pytest.MonkeyPatch, stream: bool, early_eos: int | None
) -> None:
    monkeypatch.setenv("ZONOS2_CONTINUATION_MAX_ENTRIES", "2")
    worker = _WorkerHarness(monkeypatch)
    _frontend(monkeypatch, worker)
    headers = {"X-TTS-Session-ID": "owner"}
    with TestClient(api_server.app) as client:
        first = client.post(
            "/tts/generate",
            headers=headers,
            json={"text": "First paragraph.", "stream": False, "retain_continuation": True},
        )
        assert first.headers["X-TTS-Generation-Status"] == "complete"
        parent = first.headers["X-TTS-Continuation-ID"]
        other_headers = {"X-TTS-Session-ID": "other"}
        unrelated = client.post(
            "/tts/generate", headers=other_headers,
            json={"text": "Unrelated.", "retain_continuation": True, "stream": False},
        )
        assert unrelated.headers["X-TTS-Generation-Status"] == "complete"
        worker.eos_frame = early_eos
        worker.finish_reason = "frame_limit"
        failed = client.post(
            "/tts/generate",
            headers=headers,
            json={"text": "This request cannot finish.", "continuation_of": parent, "stream": stream},
        )
        assert failed.status_code == 200
        assert len(failed.content) == (32 if early_eos is None else 30) * 512 * 4
        if not stream:
            assert failed.headers["X-TTS-Generation-Status"] == "frame_limit"
        status_url = failed.headers["X-TTS-Continuation-Status-URL"]
        status = client.get(status_url, headers=headers)
        assert status.headers["Cache-Control"] == "no-store"
        assert status.json()["finish_reason"] == "frame_limit"
        assert status.json()["usable"] is False
        assert client.get(status_url, headers={"X-TTS-Session-ID": "other"}).status_code == 404
        assert client.get(
            unrelated.headers["X-TTS-Continuation-Status-URL"], headers=other_headers,
        ).status_code == 404
        rejected = client.post(
            "/tts/generate",
            headers=headers,
            json={"text": "Next.", "continuation_of": failed.headers["X-TTS-Continuation-ID"]},
        )
        assert rejected.status_code == 409
        worker.eos_frame = 30
        worker.finish_reason = "complete"
        retry = client.post(
            "/tts/generate",
            headers=headers,
            json={
                "text": "A shorter retry.", "continuation_of": parent,
                "retain_continuation": False, "stream": False,
            },
        )
        assert retry.headers["X-TTS-Generation-Status"] == "complete"
        pcm = np.frombuffer(retry.content, dtype=np.float32)
        assert len(pcm) == 30 * 512
        np.testing.assert_allclose(pcm, 104.0, rtol=0, atol=2e-5)


def test_http_checks_owner_pending_settings_and_tokenizer_mode(monkeypatch: pytest.MonkeyPatch) -> None:
    worker = _WorkerHarness(monkeypatch)

    async def scenario() -> None:
        state = _frontend(monkeypatch, worker)
        key = state.continuations.reserve("owner", _template())

        async def rejected(owner: str, status: int, **kwargs: Any) -> None:
            with pytest.raises(HTTPException) as error:
                await api_server.tts_generate(
                    api_server.TTSGenerateRequest(text="Next.", continuation_of=key, **kwargs), owner,
                )
            assert error.value.status_code == status

        await rejected("other", 404)
        await rejected("owner", 409)
        state.continuations.complete(1, _context(), finish_reason="complete")
        await rejected("owner", 400, language="de")
        # A linked request takes its context from the parent, not from a saved prompt.
        await rejected("owner", 400, fixed_reference="required")
        monkeypatch.setattr(state.config, "num_tokenizer", 1)
        await rejected("owner", 400)
        assert not worker.prompts

    asyncio.run(scenario())


def test_http_reports_prompt_error_before_opening_stream(monkeypatch: pytest.MonkeyPatch) -> None:
    worker = _WorkerHarness(monkeypatch)
    state = _frontend(monkeypatch, worker)
    monkeypatch.setattr(state.config, "max_seq_len", 2)
    with TestClient(api_server.app) as client:
        response = client.post(
            "/tts/generate",
            headers={"X-TTS-Session-ID": "owner"},
            json={"text": "First.", "retain_continuation": True, "stream": True},
        )
    assert response.status_code == 400
    assert "model context" in response.json()["detail"]
    assert not state.ack_map and not state.event_map and not state.start_time_map


@pytest.mark.parametrize(
    "spec, disconnect_at",
    [
        ("2.3", "waiting_for_audio"),
        ("2.3", "http.response.start"),
        ("2.3", "http.response.body"),
        ("2.4", "http.response.start"),
        ("2.4", "http.response.body"),
        ("2.4", "waiting_for_audio"),
    ],
)
def test_stream_disconnect_cleans_request_and_preserves_parent(
    monkeypatch: pytest.MonkeyPatch, spec: str, disconnect_at: str
) -> None:
    worker = _WorkerHarness(monkeypatch)

    async def scenario() -> None:
        state = _frontend(monkeypatch, worker)
        parent = await api_server.tts_generate(
            api_server.TTSGenerateRequest(text="First.", stream=False, retain_continuation=True),
            "owner",
        )
        parent_id = parent.headers["X-TTS-Continuation-ID"]
        submitted: asyncio.Queue[TTSTokenizeMsg | AbortMsg] = asyncio.Queue()
        waiting = asyncio.Event()
        disconnected = asyncio.Event()
        wait_for_tts_start = state.wait_for_tts_start

        async def observe_start(uid: int, *, allow_incomplete: bool) -> None:
            waiting.set()
            await wait_for_tts_start(uid, allow_incomplete=allow_incomplete)

        with monkeypatch.context() as mp:
            mp.setattr(state.send_tokenizer, "put", submitted.put)
            mp.setattr(state, "wait_for_tts_start", observe_start)
            response_task = asyncio.create_task(api_server.tts_generate(
                api_server.TTSGenerateRequest(text="Next.", continuation_of=parent_id, stream=True),
                "owner",
            ))
            msg = await asyncio.wait_for(submitted.get(), timeout=2)
            assert isinstance(msg, TTSTokenizeMsg)
            if disconnect_at != "waiting_for_audio":
                state.ack_map[msg.uid].append(TTSAudioReply(msg.uid, b"\0" * 4, False))
                state.event_map[msg.uid].set()
            response = await asyncio.wait_for(response_task, timeout=2)
            child_id = response.headers["X-TTS-Continuation-ID"]

            async def receive() -> Message:
                when = waiting if disconnect_at == "waiting_for_audio" else disconnected
                await when.wait()
                return {"type": "http.disconnect"}

            async def send(message: Message) -> None:
                if message["type"] != disconnect_at:
                    return
                if spec == "2.4":
                    raise OSError("Client closed the connection")
                disconnected.set()
                if disconnect_at == "http.response.start":
                    # Hold the header send open so the iterator cannot start.
                    await asyncio.Future[None]()

            exchange = response({"type": "http", "asgi": {"spec_version": spec}}, receive, send)
            if spec == "2.4" and disconnect_at != "waiting_for_audio":
                with pytest.raises(ClientDisconnect):
                    await asyncio.wait_for(exchange, timeout=2)
            else:
                await asyncio.wait_for(exchange, timeout=2)
            assert await asyncio.wait_for(submitted.get(), timeout=2) == AbortMsg(msg.uid)

        assert not state.ack_map and not state.event_map and not state.start_time_map
        assert not state.active_workers
        assert not state.continuations._active_parents
        with pytest.raises(ContinuationUnavailable) as gone:
            state.continuations.get(child_id, "owner")
        assert gone.value.status_code == 404
        assert state.continuations.status(parent_id, "owner").usable
        retry = await api_server.tts_generate(
            api_server.TTSGenerateRequest(
                text="Try again.", continuation_of=parent_id,
                retain_continuation=False, stream=False,
            ),
            "owner",
        )
        assert retry.headers["X-TTS-Generation-Status"] == "complete"

    asyncio.run(scenario())


def test_failed_submission_removes_pending_context(monkeypatch: pytest.MonkeyPatch) -> None:
    worker = _WorkerHarness(monkeypatch)

    async def scenario() -> None:
        state = _frontend(monkeypatch, worker)

        async def fail(msg: Any) -> None:
            raise RuntimeError("Synthetic transport failure")

        monkeypatch.setattr(state.send_tokenizer, "put", fail)
        with pytest.raises(RuntimeError, match="Synthetic transport failure"):
            await api_server.tts_generate(
                api_server.TTSGenerateRequest(text="First.", retain_continuation=True), "owner",
            )
        assert not state.ack_map and not state.event_map and not state.start_time_map
        assert not state.continuations._entries

    asyncio.run(scenario())


def test_worker_cancellation_drops_late_frames_and_keeps_other_requests(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    worker = _WorkerHarness(monkeypatch)
    sent = []
    reset = []
    vocoder_reset = vocoder.TTSVocoderManager.reset

    def observe_reset(manager: vocoder.TTSVocoderManager, uid: int) -> None:
        reset.append(uid)
        vocoder_reset(manager, uid)

    def submit(msg: Any) -> None:
        sent.append(msg)
        if isinstance(msg, TTSUserMsg):
            worker._backend(msg)

    monkeypatch.setattr(vocoder.TTSVocoderManager, "reset", observe_reset)
    monkeypatch.setattr(
        tokenizer_server, "ZmqPushQueue", lambda addr, **kwargs: SimpleNamespace(
            put=submit if addr == "backend" else worker._frontend
        ),
    )
    # Cancel an already submitted request, before its queued frames arrive.
    abort = BaseTokenizerMsg.decoder(BaseTokenizerMsg.encoder(AbortMsg(3)))
    worker.pending.extend([replace(_template(3), retain_continuation=True), abort])
    replies = worker.run(_template(4))
    assert TTSCancelMsg(3) in sent
    assert {r.uid for r in replies} == {4}
    assert 3 in reset


@pytest.mark.parametrize("stream", [False, True])
@pytest.mark.parametrize("stall", [False, True])
def test_http_worker_failure_is_terminal(monkeypatch: pytest.MonkeyPatch, stream: bool, stall: bool) -> None:
    worker = _WorkerHarness(monkeypatch)
    incoming: asyncio.Queue[TTSAudioReply] = asyncio.Queue()
    state = _frontend(monkeypatch, worker, incoming)
    state.worker_timeout = 0.03
    cancelled = []

    async def submit(msg: TTSTokenizeMsg | AbortMsg) -> None:
        if isinstance(msg, AbortMsg):
            cancelled.append(msg.uid)
        elif not stall:
            assert isinstance(msg, TTSTokenizeMsg)
            for reply in worker.run(replace(msg, max_prompt_frames=0)):
                await incoming.put(reply)

    monkeypatch.setattr(state.send_tokenizer, "put", submit)
    headers = {"X-TTS-Session-ID": "owner"}
    with TestClient(api_server.app) as client:
        response = client.post("/tts/generate", headers=headers, json={
            "text": "First.", "stream": stream, "retain_continuation": True,
        })
        assert response.status_code == (504 if stall else 400)
        assert response.headers["X-TTS-Generation-Status"] == "failed"
        if stream:
            status = client.get(response.headers["X-TTS-Continuation-Status-URL"], headers=headers)
            assert status.json()["finish_reason"] == "failed"
            assert not status.json()["usable"]
    assert not state.active_workers and not state.ack_map
    assert cancelled == ([0] if stall else [])


@pytest.mark.parametrize("stall", [False, True])
def test_retained_stream_failure_after_headers(monkeypatch: pytest.MonkeyPatch, stall: bool) -> None:
    worker = _WorkerHarness(monkeypatch)

    async def scenario() -> None:
        incoming: asyncio.Queue[TTSAudioReply] = asyncio.Queue()
        state = _frontend(monkeypatch, worker, incoming)
        state.worker_timeout = 0.03
        sent: asyncio.Queue[TTSTokenizeMsg | AbortMsg] = asyncio.Queue()
        monkeypatch.setattr(state.send_tokenizer, "put", sent.put)
        response = await api_server.tts_generate(
            api_server.TTSGenerateRequest(text="First.", stream=True, retain_continuation=True),
            "owner",
        )
        msg = sent.get_nowait()
        assert isinstance(msg, TTSTokenizeMsg)
        await incoming.put(TTSAudioReply(msg.uid, b"\0" * 4, False))
        received = []

        async def send(event: Message) -> None:
            received.append(event)
            if event.get("more_body") and not stall:
                await incoming.put(TTSAudioReply(
                    msg.uid, b"", True, error="oversized next chunk", finish_reason="failed",
                ))

        async def receive() -> Message:
            return await asyncio.Future[Message]()

        await asyncio.wait_for(response({"type": "http"}, receive, send), timeout=2)
        assert received[0]["status"] == 200
        assert received[1]["body"] == b"\0" * 4
        assert received[-1]["more_body"] is False
        status = state.continuations.status(response.headers["X-TTS-Continuation-ID"], "owner")
        assert not status.usable and status.finish_reason == "failed"
        if stall:
            assert await asyncio.wait_for(sent.get(), timeout=2) == AbortMsg(msg.uid)
        else:
            assert sent.empty()
        assert not state.active_workers and not state.ack_map

    asyncio.run(scenario())


@pytest.mark.parametrize(
    ("before_headers", "finish_reason"),
    [
        (True, "frame_limit"),
        (False, "frame_limit"),
        (False, "failed"),
        (False, None),
        (False, "complete"),
    ],
)
def test_long_form_stream_without_status_requires_complete_finish(
    monkeypatch: pytest.MonkeyPatch, before_headers: bool, finish_reason: TTSFinishReason | None
) -> None:
    async def scenario() -> None:
        incoming: asyncio.Queue[TTSAudioReply] = asyncio.Queue()
        state = _frontend(monkeypatch, _WorkerHarness(monkeypatch), incoming)
        sent: asyncio.Queue[TTSTokenizeMsg | AbortMsg] = asyncio.Queue()
        monkeypatch.setattr(state.send_tokenizer, "put", sent.put)
        response = await api_server.tts_generate(
            api_server.TTSGenerateRequest(
                text="This sentence is part of a long-form reply. " * 6,
                stream=True,
                long_form=True,
                long_form_split_mode="sentence",
            ),
        )
        msg = sent.get_nowait()
        assert isinstance(msg, TTSTokenizeMsg)
        assert msg.long_form and msg.long_form_chunk_chars == 150
        assert not msg.retain_continuation and not msg.defer_audio_tail
        assert "X-TTS-Continuation-Status-URL" not in response.headers
        assert "X-TTS-Audio-Status-URL" not in response.headers

        pcm = b"\0" * 4
        terminal = TTSAudioReply(msg.uid, b"", True, finish_reason=finish_reason)
        await incoming.put(terminal if before_headers else TTSAudioReply(msg.uid, pcm, False))
        received: list[Message] = []

        async def send(event: Message) -> None:
            received.append(event)
            if not before_headers and event.get("more_body"):
                await incoming.put(terminal)

        async def receive() -> Message:
            return await asyncio.Future[Message]()

        exchange = asyncio.wait_for(response({"type": "http"}, receive, send), timeout=2)
        if before_headers:
            await exchange
            assert received[0]["status"] == 502
            assert dict(received[0]["headers"])[b"x-tts-generation-status"] == b"frame_limit"
        else:
            if finish_reason == "complete":
                await exchange
                assert received[-1]["more_body"] is False
            else:
                with pytest.raises(RuntimeError, match=finish_reason or "failed"):
                    await exchange
                assert len(received) == 2  # No normal end-of-body event.
            assert received[0]["status"] == 200
            assert received[1] == {"type": "http.response.body", "body": pcm, "more_body": True}

        assert not state.active_workers and not state.ack_map
        assert not state.event_map and not state.start_time_map
        assert sent.empty()

    asyncio.run(scenario())


def test_buffered_http_disconnect_cancels_worker(monkeypatch: pytest.MonkeyPatch) -> None:
    worker = _WorkerHarness(monkeypatch)

    async def scenario() -> None:
        state = _frontend(monkeypatch, worker)
        sent: asyncio.Queue[TTSTokenizeMsg | AbortMsg] = asyncio.Queue()
        monkeypatch.setattr(state.send_tokenizer, "put", sent.put)
        submitted = asyncio.Event()

        async def receive() -> Message:
            await submitted.wait()
            return {"type": "http.disconnect"}

        request = api_server.Request({"type": "http"}, receive=receive)
        pending = asyncio.create_task(api_server._tts_generate_http(
            api_server.TTSGenerateRequest(text="First.", stream=False, retain_continuation=True),
            request,
            "owner",
        ))
        msg = await asyncio.wait_for(sent.get(), timeout=2)
        assert isinstance(msg, TTSTokenizeMsg)
        submitted.set()
        assert (await asyncio.wait_for(pending, timeout=2)).status_code == 499
        assert await asyncio.wait_for(sent.get(), timeout=2) == AbortMsg(msg.uid)
        assert not state.ack_map and not state.active_workers and not state.continuations._entries

    asyncio.run(scenario())
