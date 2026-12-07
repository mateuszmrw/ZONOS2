from __future__ import annotations

import math
import multiprocessing as mp
import os
import threading
from array import array
from collections.abc import Sequence
from dataclasses import dataclass, field, replace
from typing import List, Literal, cast

import torch
from zonos2.message import (
    BaseBackendMsg,
    BaseFrontendMsg,
    BaseTokenizerMsg,
    BatchTokenizerMsg,
    BatchTTSBackendMsg,
    BatchTTSFrontendMsg,
    BatchTTSTokenizerMsg,
    TTSAudioReply,
    TTSDetokenizeMsg,
    TTSTokenizeMsg,
    TTSUserMsg,
)
from zonos2.message.tokenizer import AbortMsg
from zonos2.message.tts import (
    TTSCancelMsg,
    TTSContinuationContext,
    TTSFinishAudioMsg,
    TTSFinishReason,
    TTSSamplingParams,
)
from zonos2.tts.longform import (
    build_continuation_prompt,
    context_chunks,
    silence_after_reference,
    split_text,
    trim_chunk_codes,
)
from zonos2.tts.prompt import TTSPromptBuilder, TTSPromptConfig
from zonos2.utils import ZmqPullQueue, ZmqPushQueue, init_logger


def _extend_sources(
    sources: List[str | None], source: str | None, frames: int, limit: int,
) -> List[str | None]:
    """Keep only the suffix that can still use delayed codebook columns."""
    if frames >= limit:
        return [source] * limit
    return [*sources[frames - limit:], *([source] * frames)]


def _matching_suffix_frames(playback: List[str | None], prefix: List[str | None]) -> int:
    for i, (left, right) in enumerate(zip(reversed(playback), reversed(prefix))):
        if left is None or left != right:
            return i
    return min(len(playback), len(prefix))


def _speech_level_and_pause(pcm: bytes, sample_rate: int) -> tuple[float | None, float]:
    """Measure speech level separately from the longest quiet stretch."""
    samples = array("f")
    samples.frombytes(pcm)
    window = max(1, sample_rate // 50)
    speech_power = 0.0
    speech_samples = quiet_samples = longest_pause = 0
    for start in range(0, len(samples), window):
        frame = samples[start:start + window]
        power = sum(sample * sample for sample in frame)
        if power / len(frame) >= 10 ** (-45 / 10):
            speech_power += power
            speech_samples += len(frame)
            quiet_samples = 0
        else:
            quiet_samples += len(frame)
            longest_pause = max(longest_pause, quiet_samples)
    level = 10 * math.log10(speech_power / speech_samples) if speech_samples else None
    return level, longest_pause / sample_rate


@dataclass(frozen=True)
class _ChunkCandidate:
    frames: List[List[int]]
    lookahead: List[List[int]]
    penalty: float


@dataclass
class _LongFormState:
    """Per-request state driving windowed teacher-forced continuation.

    Chunks are generated sequentially; each chunk after the first continues a
    window of WHOLE prior chunks fed back as an acoustic prefix, with their text
    in the conditioning so the prefix stays aligned. The window is the previous
    ``context_chunks`` chunks (``history_codes``/``history_text``); when
    ``pin_anchor`` is set, the first chunk (``anchor_codes``/``anchor_text``) is
    also pinned in and the middle is evicted, re-grounding every chunk on the same
    reference to prevent timbre drift.

    Generated frames stream to the client through one continuous vocoder buffer
    (keyed by the request uid), with ``finished`` withheld until the final chunk
    so the decoder can use audio on both sides of a join. ``committed`` tracks
    how many of the current chunk's frames have already been fed to the vocoder
    (we hold back a tail margin so EOA/post-content frames are never decoded).
    """

    chunks: List[str]
    sampling_params: TTSSamplingParams
    speaking_rate_bucket: int | None
    final_quality: List[int | None] | None
    nonfinal_quality: List[int | None] | None
    speaker_embedding: torch.Tensor | None
    speaker_emotion_delta: torch.Tensor | None
    speaker_slot: torch.Tensor | None
    clean_speaker_background: bool
    accurate_mode: bool
    context_chunks: int = 1
    pin_anchor: bool = True
    anchor_text: str = ""
    anchor_codes: List[List[int]] = field(default_factory=list)
    index: int = 0
    history_text: List[str] = field(default_factory=list)
    history_codes: List[List[List[int]]] = field(default_factory=list)
    raw: List[List[int]] = field(default_factory=list)
    committed: int = 0
    prior_chunks: int = 0
    retain_continuation: bool = False
    max_prompt_frames: int | None = None
    defer_audio_tail: bool = False
    anchor_source: str | None = None
    history_sources: List[str | None] = field(default_factory=list)
    track_audio: bool = False
    playback_sources: List[str | None] = field(default_factory=list)
    content_samples: int = 0
    # Save this response as a reference: one chunk that ends like a complete utterance.
    retain_as_reference: bool = False
    # The first chunk is a reference: a complete utterance. A chunk that continues
    # it alone starts after a silence.
    reference: bool = False
    reference_lookahead: List[List[int]] = field(default_factory=list)
    # Chunks chain in groups of this size. The first chunk of a group goes back to
    # the reference alone, so a change in the voice cannot build up. 0 never goes
    # back. With a value above 0 the first chunk becomes the reference.
    chain_chunks: int = 0
    chain_strength: float | None = None
    retry_final_chunk: bool = False
    retry_uncommitted_chunks: bool = False
    retried_uncommitted_chunk: bool = False
    group_end_fallback: bool = False
    group_levels: tuple[float | None, ...] = ()
    # A buffered join waits for the entire chunk; a pending join waits only
    # until the first decoder feed (or the chunk finishes before that feed).
    buffered_join: tuple[List[List[int]], int] | None = None
    pending_join: tuple[List[List[int]], int] | None = None
    retry_kind: Literal["quality", "frame_limit"] | None = None
    original_candidate: _ChunkCandidate | None = None

    @property
    def is_last(self) -> bool:
        return self.index == len(self.chunks) - 1

    def restarts(self, offset: int = 0) -> bool:
        """Tell whether a chunk continues the first chunk alone.

        ``offset`` counts chunks from the current one: 1 asks about the next chunk.
        """
        number = self.prior_chunks + self.index + offset
        return self.chain_chunks > 0 and number > 0 and (number - 1) % self.chain_chunks == 0

    @property
    def review_group_end(self) -> bool:
        return self.group_end_fallback and self.restarts(1)

    def quality_penalty(self, level: float | None, pause: float) -> float:
        if level is None:
            return math.inf
        # Compare with the previous chunk and use this group's restart as a
        # proxy for the next one, whose audio has not been generated yet.
        level_steps = [abs(level - previous) for previous in self.group_levels[-1:] if previous is not None]
        if not self.is_last and self.group_levels and self.group_levels[0] is not None:
            level_steps = [*level_steps, abs(level - self.group_levels[0])]
        level_step = max(level_steps, default=0.0)
        return max(0.0, level_step / 4.0 - 1.0, pause / 2.5 - 1.0)

    @property
    def open_end(self) -> bool:
        # A reference is a complete utterance: its last sound must die away inside it.
        if self.retain_as_reference:
            return False
        # A chunk ends open only when a later chunk continues its audio. The last
        # chunk of a group is not continued: the next chunk goes back to the
        # reference. So is every chunk made from a reference without chains.
        continued = (not self.is_last or self.retain_continuation) and not self.restarts(1)
        if self.reference or self.chain_chunks > 0:
            return continued
        return continued or self.defer_audio_tail

    def accept_chunk(
        self, kept: List[List[int]], source: str, delay: int,
        lookahead: Sequence[Sequence[int]] = (),
    ) -> _LongFormState:
        first = self.prior_chunks + self.index == 0
        # With chains the first chunk is the reference that every group goes back to.
        becomes_reference = first and (self.retain_as_reference or self.chain_chunks > 0)
        keep_anchor = first and (self.pin_anchor or becomes_reference)
        # The history holds the chunks of the current group, without the reference.
        keep = 0 if becomes_reference else self.context_chunks
        # A recovered reference-only take begins new history without moving
        # the next scheduled group restart.
        new_group = self.restarts() or self.retry_kind == "frame_limit"
        return replace(
            self,
            anchor_text=self.chunks[self.index] if keep_anchor else self.anchor_text,
            anchor_codes=kept if keep_anchor else self.anchor_codes,
            reference=self.reference or becomes_reference,
            reference_lookahead=(
                [list(row) for row in lookahead]
                if becomes_reference else self.reference_lookahead
            ),
            history_text=(
                [*([] if new_group else self.history_text), self.chunks[self.index]][-keep:]
                if keep else []
            ),
            history_codes=(
                [*([] if new_group else self.history_codes), kept][-keep:]
                if keep else []
            ),
            anchor_source=source if keep_anchor else self.anchor_source,
            history_sources=(
                [*([] if new_group else self.history_sources), source][-keep:]
                if keep else []
            ),
            playback_sources=(
                _extend_sources(self.playback_sources, source, len(kept), delay)
                if self.track_audio else []
            ),
        )

    def snapshot(self) -> TTSContinuationContext:
        if self.retain_as_reference:
            # Only the utterance itself. Later chunks never chain onto each other.
            return TTSContinuationContext(
                completed_chunks=1,
                anchor_text=self.anchor_text,
                anchor_codes=self.anchor_codes,
                history_text=[],
                history_codes=[],
                anchor_source=self.anchor_source,
                reference=True,
                reference_lookahead=self.reference_lookahead,
            )
        return TTSContinuationContext(
            completed_chunks=self.prior_chunks + self.index + 1,
            anchor_text=self.anchor_text,
            anchor_codes=self.anchor_codes,
            history_text=self.history_text,
            history_codes=self.history_codes,
            anchor_source=self.anchor_source,
            history_sources=self.history_sources,
            reference=self.reference,
            reference_lookahead=self.reference_lookahead,
        )


def _unwrap_msg(
    msg: BaseTokenizerMsg | BatchTokenizerMsg | BatchTTSTokenizerMsg,
) -> List[BaseTokenizerMsg]:
    if isinstance(msg, BatchTokenizerMsg):
        return msg.data
    if isinstance(msg, BatchTTSTokenizerMsg):
        return msg.data
    return [msg]


@torch.inference_mode()
def tokenize_worker(
    *,
    addr: str,
    create: bool,
    backend_addr: str,
    frontend_addr: str,
    local_bs: int,
    tokenizer_id: int = -1,
    ack_queue: mp.Queue[str] | None = None,
    n_codebooks: int = 9,
    audio_pad_id: int = 1025,
    text_vocab: int | None = None,
    speaking_rate_num_buckets: int = 0,
    quality_bucket_counts: List[int] | None = None,
    quality_features: List[str] | None = None,
    speaker_background_num_buckets: int = 0,
    accurate_mode_num_buckets: int = 0,
    shared: bool = True,
) -> None:
    send_backend = ZmqPushQueue(backend_addr, create=False, encoder=BaseBackendMsg.encoder)
    send_frontend = ZmqPushQueue(frontend_addr, create=False, encoder=BaseFrontendMsg.encoder)
    recv_listener = ZmqPullQueue(addr, create=create, decoder=BatchTokenizerMsg.decoder)
    assert local_bs > 0
    logger = init_logger(__name__, f"tokenizer_{tokenizer_id}")

    from .textnorm import TTSTextNormalizer, normalization_enabled
    from .vocoder import TTSVocoderManager

    if text_vocab is None:
        raise ValueError("TTS mode requires text_vocab from the model config.")
    textnorm_enabled = normalization_enabled()
    text_normalizer = TTSTextNormalizer() if textnorm_enabled else None
    if text_normalizer is not None:
        # Compile/load the English grammars up front so the first request does
        # not pay the one-time WFST construction cost.
        threading.Thread(
            target=text_normalizer.warmup, args=(["en"],), daemon=True
        ).start()
    tts_prompt_builder = TTSPromptBuilder(
        TTSPromptConfig(
            n_codebooks=n_codebooks,
            audio_pad_id=audio_pad_id,
            text_vocab=text_vocab,
            speaking_rate_num_buckets=speaking_rate_num_buckets,
            quality_bucket_counts=tuple(quality_bucket_counts or ()),
            speaker_background_num_buckets=speaker_background_num_buckets,
            accurate_mode_num_buckets=accurate_mode_num_buckets,
            prepend_silence=True,
        )
    )
    tts_vocoder_manager = TTSVocoderManager(
        n_codebooks=n_codebooks,
        audio_pad_id=audio_pad_id,
    )

    # ----- Long-form (windowed teacher-forced continuation) support -----
    longform_states: dict[int, _LongFormState] = {}
    # In shared mode this worker sees both the prompt and every frame. Tracking
    # live UIDs lets it discard late frames without keeping cancellation tombstones.
    active_uids: set[int] = set()
    # Hold back the EOA countdown and the possible alignment shift so the
    # vocoder never sees frames beyond the eventual end of content.
    stream_margin = 2 * n_codebooks + 1
    test_closed_group_start = os.getenv("ZONOS2_EXPERIMENT_CLOSED_GROUP_START") == "1"
    trailing_silence_idx = None
    if quality_features is not None:
        for idx, feature in enumerate(quality_features):
            if feature == "trailing_silence_s":
                trailing_silence_idx = idx
                break

    def _nonfinal_quality(resolved):
        """Resolved quality list with trailing-silence conditioning removed.

        Non-final chunks must not end utterance-finally, else the joins are
        audible. If the feature order is unknown, drop quality conditioning.
        """
        if resolved is None:
            return None
        if trailing_silence_idx is None:
            return None
        out = list(resolved)
        if trailing_silence_idx < len(out):
            out[trailing_silence_idx] = None
        return out

    def _build_fresh_chunk_prompt(state: _LongFormState, q) -> torch.Tensor:
        """Fresh (chunk-0 style) prompt for the current chunk, no acoustic prefix."""
        t = tts_prompt_builder.build(
            state.chunks[state.index],
            speaking_rate_bucket=state.speaking_rate_bucket,
            quality_buckets=q,
        )
        if state.speaker_slot is not None:
            t = torch.cat([state.speaker_slot.to(dtype=t.dtype), t], dim=0)
        return t

    def _build_chunk_user_msg(
        state: _LongFormState, uid: int,
    ) -> tuple[TTSUserMsg, List[str | None]]:
        # Test the reference-only ending instruction at group starts. This
        # does not change which generated frames the later chunks continue.
        close_group_start = (
            test_closed_group_start and state.reference and state.chain_chunks == 3 and state.restarts()
        )
        q = state.nonfinal_quality if state.open_end and not close_group_start else state.final_quality
        # The first chunk of a group goes back to the reference alone.
        chained = not state.restarts() and state.retry_kind != "frame_limit"
        history_text = list(state.history_text) if chained else []
        history_codes = list(state.history_codes) if chained else []
        history_sources = list(state.history_sources) if chained else []
        # Whole prior chunks: the rolling recent window plus, when the anchor has
        # scrolled out of it, the pinned first chunk (middle evicted). A reference
        # is never part of the window, so it always comes first.
        prepend_anchor = (
            state.pin_anchor
            and bool(state.anchor_codes)
            and (state.reference or state.prior_chunks + state.index > state.context_chunks)
        )
        texts = ([state.anchor_text] if prepend_anchor else []) + history_text
        code_chunks = ([state.anchor_codes] if prepend_anchor else []) + history_codes
        sources = ([state.anchor_source] if prepend_anchor else []) + history_sources
        # Silence after a reference, as a fresh request starts with. Without it
        # the next chunk begins by finishing the last sound of the reference.
        silence = None
        reference_silence = None
        lead_in = tts_prompt_builder.silence_lead_in()
        if state.reference and prepend_anchor and lead_in is not None:
            silence = silence_after_reference(
                lead_in, state.reference_lookahead, n_codebooks=n_codebooks,
                # A saved prompt has no rows after its end, and it can be stored
                # with the start of the silence at its end.
                context_rows=() if state.reference_lookahead else state.anchor_codes,
            )
            reference_silence = silence
            if history_codes:
                # A chunk of the same group follows the silence, as it did when
                # the model generated it.
                code_chunks = [
                    state.anchor_codes, silence[:, :n_codebooks].tolist(), *history_codes,
                ]
                sources = [state.anchor_source, None, *history_sources]
                silence = None
        context_text = " ".join(texts)
        context_codes = [f for chunk in code_chunks for f in chunk]
        prefix_sources: List[str | None] = []
        if state.track_audio and (history_codes or not state.reference):
            # Use the chunks actually in the prompt, not the context ID. A
            # pinned anchor may be the only chunk left in the model prefix.
            # After a reference alone the prefix ends with silence, so the audio
            # played last never matches it: its own saved rows finish it.
            for chunk, source in zip(code_chunks, sources, strict=True):
                prefix_sources = _extend_sources(prefix_sources, source, len(chunk), n_codebooks - 1)
        cfg_uncond_input_ids = None
        sampling_params = state.sampling_params
        if state.retry_kind == "quality" and sampling_params.seed is not None:
            # Reproducible alternate for this chunk only. Later chunks keep
            # their original seed, including the next reference restart.
            retry_seed = (sampling_params.seed + state.prior_chunks + state.index) % (1 << 63)
            sampling_params = replace(sampling_params, seed=retry_seed)
        if not context_codes:
            # First chunk, or teacher forcing disabled: generate fresh
            # (chunk-0 style, with the silence lead-in prefix).
            t = _build_fresh_chunk_prompt(state, q)
        else:
            t = build_continuation_prompt(
                tts_prompt_builder,
                context_text,
                state.chunks[state.index],
                context_codes,
                text_vocab=text_vocab,
                speaking_rate_bucket=state.speaking_rate_bucket,
                quality_buckets=q,
                speaker_slot=state.speaker_slot,
                silence_rows=silence,
            )
            if state.chain_strength is not None and state.reference and history_codes:
                # Blend against the saved reference without the recently generated
                # audio. Both prompts keep the same speaker, text to generate
                # and ending conditioning.
                cfg_uncond_input_ids = build_continuation_prompt(
                    tts_prompt_builder,
                    state.anchor_text,
                    state.chunks[state.index],
                    state.anchor_codes,
                    text_vocab=text_vocab,
                    speaking_rate_bucket=state.speaking_rate_bucket,
                    quality_buckets=q,
                    speaker_slot=state.speaker_slot,
                    silence_rows=reference_silence,
                )
                sampling_params = replace(sampling_params, prefix_cfg_scale=state.chain_strength)
            elif float(sampling_params.prefix_cfg_scale) != 1.0:
                # Existing prefix guidance compares against fresh audio.
                cfg_uncond_input_ids = _build_fresh_chunk_prompt(state, q)
        marker_frames = (
            int(speaker_background_num_buckets > 0)
            + int(
                speaker_background_num_buckets > 0
                and accurate_mode_num_buckets > 0 and state.accurate_mode
            )
            if state.speaker_embedding is not None else 0
        )
        prompt_frames = max(
            len(t), len(cfg_uncond_input_ids) if cfg_uncond_input_ids is not None else 0
        )
        if (
            state.max_prompt_frames is not None
            and prompt_frames + marker_frames > state.max_prompt_frames
        ):
            raise ValueError("Continuation prompt exceeds the model context. Use smaller chunks.")
        return TTSUserMsg(
            uid=uid,
            input_ids=t,
            sampling_params=sampling_params,
            speaker_embedding=state.speaker_embedding,
            speaker_emotion_delta=state.speaker_emotion_delta,
            speaker_token_position=0 if state.speaker_slot is not None else -1,
            clean_speaker_background=state.clean_speaker_background,
            accurate_mode=state.accurate_mode,
            cfg_uncond_input_ids=cfg_uncond_input_ids,
        ), prefix_sources

    def _vocode(
        uid: int, frames: List[List[int]], finished: bool, *,
        final_lookahead: Sequence[Sequence[int]] = (),
    ) -> bytes:
        """Feed content frames into the vocoder and flush at request end."""
        if not frames:
            return tts_vocoder_manager.finish(uid, lookahead=final_lookahead) if finished else b""
        last = len(frames) - 1
        msgs = [
            TTSDetokenizeMsg(
                uid=uid, audio_codes=f, finished=(finished and i == last)
            )
            for i, f in enumerate(frames)
        ]
        return b"".join(
            tts_vocoder_manager.decode_frames(msgs, final_lookahead=final_lookahead)
        )

    if ack_queue is not None:
        ack_queue.put(f"Tokenize server {tokenizer_id} is ready")

    try:
        while True:
            pending_msg = _unwrap_msg(recv_listener.get())
            while len(pending_msg) < local_bs and not recv_listener.empty():
                pending_msg.extend(_unwrap_msg(recv_listener.get()))

            logger.debug(f"Received {len(pending_msg)} messages")

            aborted = {m.uid for m in pending_msg if isinstance(m, AbortMsg)} if shared else set()
            for uid in aborted:
                active_uids.discard(uid)
                longform_states.pop(uid, None)
                tts_vocoder_manager.reset(uid)
                # Prompt submissions and cancellations use the same push socket,
                # so this also cancels already submitted internal chunks.
                send_backend.put(TTSCancelMsg(uid))

            for finish in pending_msg:
                if isinstance(finish, TTSFinishAudioMsg) and finish.uid not in aborted:
                    tts_vocoder_manager.resume(finish.uid, finish.audio_tail)
                    audio = tts_vocoder_manager.finish(
                        finish.uid, lookahead=finish.audio_tail.lookahead,
                    )
                    send_frontend.put(TTSAudioReply(
                        uid=finish.uid, audio_data=audio, finished=True, finish_reason="complete",
                    ))

            tts_tokenize_msg = [
                m for m in pending_msg if isinstance(m, TTSTokenizeMsg) and m.uid not in aborted
            ]
            tts_detokenize_msg = [
                m for m in pending_msg if isinstance(m, TTSDetokenizeMsg)
            ]

            # Process TTS tokenize messages
            if len(tts_tokenize_msg) > 0:
                user_msgs = []
                for msg in tts_tokenize_msg:
                    text = msg.text
                    if text_normalizer is not None and msg.text_normalization:
                        text = text_normalizer.normalize(text, msg.language)

                    # The filter above keeps only these messages. The cast says so
                    # to the type checker, which cannot tell.
                    request = cast(TTSTokenizeMsg, msg)
                    as_reference = request.retain_as_reference
                    chain_chunks = request.long_form_chain_chunks or 0
                    use_longform = msg.long_form
                    if use_longform is None:
                        use_longform = len(text) > msg.long_form_chunk_chars
                    chunks = (
                        split_text(
                            text, msg.long_form_chunk_chars, msg.long_form_split_mode
                        )
                        # A reference is one utterance, so it is never split.
                        if use_longform and not as_reference
                        else None
                    )

                    if (
                        msg.retain_continuation or as_reference
                        or msg.continuation_context is not None
                        or msg.defer_audio_tail or msg.audio_tail is not None
                        or (chunks is not None and len(chunks) > 1)
                    ):
                        speaker_slot = (
                            tts_prompt_builder.speaker_slot()
                            if msg.speaker_embedding is not None
                            else None
                        )
                        state = _LongFormState(
                            chunks=chunks or [text],
                            sampling_params=msg.sampling_params,
                            speaking_rate_bucket=msg.speaking_rate_bucket,
                            final_quality=msg.quality_buckets,
                            nonfinal_quality=_nonfinal_quality(msg.quality_buckets),
                            speaker_embedding=msg.speaker_embedding,
                            speaker_emotion_delta=msg.speaker_emotion_delta,
                            speaker_slot=speaker_slot,
                            clean_speaker_background=msg.clean_speaker_background,
                            accurate_mode=msg.accurate_mode,
                            context_chunks=context_chunks(
                                msg.long_form_window_chunks
                            ),
                            # Every group goes back to the first chunk, so chains keep it.
                            pin_anchor=msg.long_form_pin_anchor or chain_chunks > 0,
                            chain_chunks=chain_chunks,
                            chain_strength=request.long_form_chain_strength,
                            retry_final_chunk=request.long_form_retry_final_chunk,
                            retry_uncommitted_chunks=request.long_form_retry_uncommitted_chunks,
                            group_end_fallback=request.long_form_group_end_fallback,
                            retain_continuation=msg.retain_continuation or as_reference,
                            retain_as_reference=as_reference,
                            max_prompt_frames=msg.max_prompt_frames,
                            defer_audio_tail=msg.defer_audio_tail,
                            track_audio=(
                                msg.defer_audio_tail or msg.audio_tail is not None
                                or (chunks is not None and len(chunks) > 1)
                            ),
                            playback_sources=(
                                msg.audio_tail.playback_sources if msg.audio_tail is not None else []
                            ),
                        )
                        previous = msg.continuation_context
                        if previous is not None:
                            state = replace(
                                state,
                                prior_chunks=previous.completed_chunks,
                                anchor_text=previous.anchor_text,
                                anchor_codes=previous.anchor_codes,
                                history_text=previous.history_text,
                                history_codes=previous.history_codes,
                                anchor_source=previous.anchor_source,
                                history_sources=(
                                    previous.history_sources or [None] * len(previous.history_codes)
                                ),
                                reference=previous.reference,
                                reference_lookahead=previous.reference_lookahead,
                            )
                            if previous.reference:
                                # Without chains every chunk continues the
                                # reference alone, never the chunk before it.
                                state = replace(
                                    state, pin_anchor=True, chain_chunks=state.chain_chunks or 1,
                                )
                        if state.chain_chunks == 1:
                            # No chunk is continued, so none is kept for the next one.
                            state = replace(
                                state, context_chunks=0,
                                history_text=[], history_codes=[], history_sources=[],
                            )
                        elif state.chain_chunks > 1:
                            # A chunk inside a group continues the chunk before it.
                            state = replace(state, context_chunks=max(1, state.context_chunks))
                        try:
                            first_msg, prefix_sources = _build_chunk_user_msg(state, msg.uid)
                        except ValueError as exc:
                            send_frontend.put(
                                TTSAudioReply(
                                    uid=msg.uid, audio_data=b"", finished=True, error=str(exc),
                                    finish_reason="failed",
                                )
                            )
                            continue
                        if msg.audio_tail is not None:
                            tts_vocoder_manager.resume(
                                msg.uid, msg.audio_tail,
                                matching_frames=_matching_suffix_frames(
                                    state.playback_sources, prefix_sources,
                                ),
                            )
                        elif (
                            previous is not None and previous.history_codes
                            # A chunk that goes back to the reference starts after silence.
                            and not state.restarts()
                        ):
                            tts_vocoder_manager.prime(msg.uid, previous.history_codes[-1])
                        longform_states[msg.uid] = state
                        if shared:
                            active_uids.add(msg.uid)
                        logger.debug(
                            "Long-form uid=%d chunks=%d context=%d text='%s...'",
                            msg.uid,
                            len(state.chunks),
                            state.context_chunks,
                            msg.text[:50],
                        )
                        user_msgs.append(first_msg)
                        continue

                    t = tts_prompt_builder.build(
                        text,
                        speaking_rate_bucket=msg.speaking_rate_bucket,
                        quality_buckets=msg.quality_buckets,
                    )
                    speaker_token_position = msg.speaker_token_position
                    if msg.speaker_embedding is not None:
                        # Canonical speaker slot is token position 0, matching training.
                        speaker_slot = tts_prompt_builder.speaker_slot(
                            dtype=t.dtype,
                            device=t.device,
                        )
                        t = torch.cat([speaker_slot, t], dim=0)
                        speaker_token_position = 0
                    logger.debug(
                        "Tokenize uid=%d speaking_rate_bucket=%s quality_buckets=%s "
                        "text='%s...' frames=%d",
                        msg.uid,
                        msg.speaking_rate_bucket,
                        msg.quality_buckets,
                        msg.text[:50],
                        len(t),
                    )
                    user_msgs.append(
                        TTSUserMsg(
                            uid=msg.uid,
                            input_ids=t,
                            sampling_params=msg.sampling_params,
                            speaker_embedding=msg.speaker_embedding,
                            speaker_token_position=speaker_token_position,
                            speaker_emotion_delta=msg.speaker_emotion_delta,
                            clean_speaker_background=msg.clean_speaker_background,
                            accurate_mode=msg.accurate_mode,
                        )
                    )
                    if shared:
                        active_uids.add(msg.uid)
                if user_msgs:
                    batch_output = BatchTTSBackendMsg(data=user_msgs)
                    if len(batch_output.data) == 1:
                        batch_output = batch_output.data[0]
                    send_backend.put(batch_output)

            # Process TTS detokenize (vocoder) messages
            if len(tts_detokenize_msg) > 0:
                normal_msgs = []
                replies: List[TTSAudioReply] = []
                backend_submits: List[TTSUserMsg] = []

                for detokenize_msg in tts_detokenize_msg:
                    frame_msg = cast(TTSDetokenizeMsg, detokenize_msg)
                    if shared and frame_msg.uid not in active_uids:
                        continue
                    current_state = longform_states.get(frame_msg.uid)
                    if frame_msg.error and (
                        current_state is None or current_state.original_candidate is None
                    ):
                        active_uids.discard(frame_msg.uid)
                        longform_states.pop(frame_msg.uid, None)
                        pending = current_state.pending_join if current_state is not None else None
                        audio = b""
                        if pending is None:
                            tts_vocoder_manager.reset(frame_msg.uid)
                        else:
                            audio = tts_vocoder_manager.finish(frame_msg.uid, lookahead=pending[0])
                        replies.append(TTSAudioReply(
                            uid=frame_msg.uid, audio_data=audio, finished=True, error=frame_msg.error,
                            finish_reason="failed",
                        ))
                        continue
                    if current_state is None:
                        normal_msgs.append(frame_msg)
                        if frame_msg.finished:
                            active_uids.discard(frame_msg.uid)
                        continue
                    state = current_state
                    uid = frame_msg.uid

                    if not frame_msg.error:
                        state.raw.append(frame_msg.audio_codes)
                    if not frame_msg.finished:
                        if state.buffered_join is not None:
                            continue
                        # Stream content frames, holding back a tail margin so the
                        # EOA countdown is never decoded before the trim is known.
                        feed_upto = len(state.raw) - stream_margin
                        if feed_upto > state.committed:
                            if state.pending_join is not None:
                                previous_lookahead, matching_frames = state.pending_join
                                tts_vocoder_manager.join(
                                    uid, lookahead=previous_lookahead,
                                    matching_frames=(
                                        0 if state.retry_kind == "frame_limit" else matching_frames
                                    ),
                                )
                                state = replace(state, pending_join=None)
                                longform_states[uid] = state
                            new = state.raw[state.committed:feed_upto]
                            state.committed = feed_upto
                            audio = _vocode(uid, new, finished=False)
                            if audio:
                                replies.append(
                                    TTSAudioReply(
                                        uid=uid, audio_data=audio, finished=False
                                    )
                                )
                        continue

                    # Keep all pre-EOA frames. A fixed cut at a join can remove speech.
                    chunk_reason = frame_msg.finish_reason
                    complete = chunk_reason == "complete" and frame_msg.eos_frame is not None
                    kept = trim_chunk_codes(state.raw, frame_msg.eos_frame)
                    usable = complete and bool(kept)
                    # These rows can finish this chunk's own delayed columns
                    # when the next prompt does not continue its audio.
                    lookahead = state.raw[len(kept):len(kept) + n_codebooks - 1]
                    held_join = state.buffered_join or state.pending_join
                    if held_join is not None:
                        previous_lookahead, matching_frames = held_join
                        candidate = None
                        if usable and state.review_group_end:
                            preview = tts_vocoder_manager.preview_chunk(kept, lookahead)
                            level, pause = _speech_level_and_pause(
                                preview, tts_vocoder_manager.sample_rate,
                            )
                            penalty = state.quality_penalty(level, pause)
                            candidate = _ChunkCandidate(kept, lookahead, penalty)
                            if penalty > 0 or state.retry_kind == "quality":
                                logger.info(
                                    "uid=%d TTS chunk %d %s: speech_dbfs=%s pause=%.2fs penalty=%.2f",
                                    uid, state.index + 1, "retry" if state.retry_kind else "original",
                                    round(level, 2) if level is not None else None, pause, penalty,
                                )
                        needs_retry = chunk_reason == "frame_limit" or (
                            candidate is not None and candidate.penalty > 0
                        )
                        if needs_retry and state.retry_kind is None:
                            retry_kind: Literal["quality", "frame_limit"] = (
                                "quality" if usable else "frame_limit"
                            )
                            logger.info(
                                "uid=%d retrying TTS chunk %d (%s)",
                                uid, state.index + 1, retry_kind,
                            )
                            retry_state = replace(
                                state, raw=[], retry_kind=retry_kind, original_candidate=candidate,
                                retried_uncommitted_chunk=(
                                    state.retried_uncommitted_chunk or state.pending_join is not None
                                ),
                            )
                            try:
                                next_msg, _ = _build_chunk_user_msg(retry_state, uid)
                            except ValueError as exc:
                                logger.warning("uid=%d could not build retry prompt: %s", uid, exc)
                            else:
                                longform_states[uid] = retry_state
                                backend_submits.append(next_msg)
                                continue
                        original = state.original_candidate
                        if original is not None and (
                            candidate is None or original.penalty <= candidate.penalty
                        ):
                            logger.info(
                                "uid=%d keeping original TTS chunk %d after retry",
                                uid, state.index + 1,
                            )
                            kept, lookahead = original.frames, original.lookahead
                            usable, chunk_reason = True, "complete"
                        elif state.retry_kind is not None:
                            if state.retry_kind == "frame_limit":
                                # Reference-only recovery did not continue the
                                # preceding chunk. Finish it with its own rows.
                                matching_frames = 0
                            if usable:
                                logger.info(
                                    "uid=%d keeping %s retry of TTS chunk %d",
                                    uid, state.retry_kind, state.index + 1,
                                )
                        if not usable:
                            # Keep only completed speech and finish its delayed
                            # columns. Neither failed attempt becomes playback.
                            audio = tts_vocoder_manager.finish(uid, lookahead=previous_lookahead)
                            replies.append(TTSAudioReply(
                                uid=uid, audio_data=audio, finished=True,
                                finish_reason=(
                                    "frame_limit" if chunk_reason == "frame_limit" else "failed"
                                ),
                            ))
                            active_uids.discard(uid)
                            longform_states.pop(uid, None)
                            continue
                        tts_vocoder_manager.join(
                            uid, lookahead=previous_lookahead, matching_frames=matching_frames,
                        )
                    # Never synthesize the next chunk with a whole transcript for
                    # unfinished or empty audio. Flush this request's partial PCM.
                    is_last = state.is_last or not usable
                    finish_reason: TTSFinishReason | None = chunk_reason if is_last else None
                    if is_last and not usable and finish_reason != "frame_limit":
                        finish_reason = "failed"
                    new = kept[state.committed:] if state.committed < len(kept) else []
                    defer = is_last and usable and state.defer_audio_tail
                    if not is_last and not state.track_audio:
                        lookahead = []
                    audio = _vocode(
                        uid, new, finished=is_last and not defer,
                        final_lookahead=lookahead if is_last and not defer else (),
                    )
                    if usable:
                        # The vocoder buffers undecoded frames across chunks, so
                        # emitted PCM byte counts are not sentence boundaries.
                        state = replace(
                            state,
                            content_samples=(
                                state.content_samples
                                + len(kept) * tts_vocoder_manager.hop_length
                            ),
                        )
                        state = state.accept_chunk(
                            kept, f"{uid}:{state.index}", n_codebooks - 1, lookahead,
                        )
                    tail = (
                        tts_vocoder_manager.suspend(
                            uid, lookahead=lookahead, playback_sources=state.playback_sources,
                        ) if defer else None
                    )
                    if audio or is_last or usable:
                        replies.append(
                            TTSAudioReply(
                                uid=uid, audio_data=audio, finished=is_last,
                                chunk_end_samples=state.content_samples if usable else None,
                                continuation_context=(
                                    state.snapshot()
                                    if is_last and usable and state.retain_continuation else None
                                ),
                                continuation_error=(
                                    "Generation ended without complete audio. Start a new chain or use smaller chunks."
                                    if is_last and state.retain_continuation and not usable
                                    else None
                                ),
                                finish_reason=finish_reason,
                                audio_tail=tail,
                            )
                        )
                    if is_last:
                        active_uids.discard(uid)
                        longform_states.pop(uid, None)
                    else:
                        levels = state.group_levels
                        if state.group_end_fallback:
                            if state.review_group_end:
                                levels = ()
                            else:
                                preview = tts_vocoder_manager.preview_chunk(kept, lookahead)
                                level, _ = _speech_level_and_pause(
                                    preview, tts_vocoder_manager.sample_rate,
                                )
                                levels = (*levels, level)
                        state = replace(
                            state, index=state.index + 1, raw=[], committed=0, group_levels=levels,
                            buffered_join=None, pending_join=None,
                            retry_kind=None, original_candidate=None,
                        )
                        try:
                            next_msg, prefix_sources = _build_chunk_user_msg(state, uid)
                        except ValueError as exc:
                            active_uids.discard(uid)
                            longform_states.pop(uid, None)
                            tts_vocoder_manager.reset(uid)
                            replies.append(
                                TTSAudioReply(
                                    uid=uid, audio_data=b"", finished=True, error=str(exc),
                                    finish_reason="failed",
                                )
                            )
                        else:
                            if state.track_audio:
                                matching_frames = _matching_suffix_frames(
                                    state.playback_sources, prefix_sources,
                                )
                                if not state.restarts() and (
                                    state.review_group_end or (state.retry_final_chunk and state.is_last)
                                ):
                                    state = replace(state, buffered_join=(lookahead, matching_frames))
                                elif (
                                    state.retry_uncommitted_chunks and not state.retried_uncommitted_chunk
                                    and state.reference and not state.restarts() and state.history_codes
                                ):
                                    state = replace(state, pending_join=(lookahead, matching_frames))
                                else:
                                    tts_vocoder_manager.join(
                                        uid, lookahead=lookahead, matching_frames=matching_frames,
                                    )
                            longform_states[uid] = state
                            backend_submits.append(next_msg)

                if normal_msgs:
                    audio_chunks = tts_vocoder_manager.decode_frames(normal_msgs)
                    for m, audio in zip(normal_msgs, audio_chunks, strict=True):
                        replies.append(
                            TTSAudioReply(
                                uid=m.uid, audio_data=audio, finished=m.finished,
                                finish_reason=m.finish_reason,
                            )
                        )

                if replies:
                    batch_output = BatchTTSFrontendMsg(data=replies)
                    if len(batch_output.data) == 1:
                        batch_output = batch_output.data[0]
                    send_frontend.put(batch_output)

                if backend_submits:
                    batch_output = BatchTTSBackendMsg(data=backend_submits)
                    if len(batch_output.data) == 1:
                        batch_output = batch_output.data[0]
                    send_backend.put(batch_output)

    except KeyboardInterrupt:
        pass
