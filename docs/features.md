# Features

## TTS Serving

Zonos2 serves Zonos2 TTS checkpoints from the Hugging Face Hub (e.g. `Zyphra/ZONOS2`) or a local path. The HTTP API exposes:

- `POST /tts/generate` for the native TTS API.
- `POST /v1/audio/speech` for an OpenAI-style speech endpoint.
- `GET /tts/capabilities` for model feature flags.
- `GET/POST /tts/speakers` for speaker reference upload, cache, and selection.

For command-line arguments, run:

```bash
python -m zonos2 --help
```

## Text Prompting

Text is encoded directly as UTF-8 byte IDs. The prompt builder also supports speaking-rate bucket conditioning when the checkpoint config enables it.

## Speaker Conditioning

Speaker-conditioned checkpoints can use saved `.npy`/`.npz` embeddings or uploaded audio. Audio uploads are converted to 2048D embeddings with the retained Qwen3 voice embedding model.

## Emotion Control

Additive emotion-direction vectors nudge a voice toward an emotion (happy/sad/angry/surprised) or along valence/arousal axes while preserving speaker identity. Directions load from `--tts-emotion-directions-dir` (defaults to `./emotion_directions/`, auto-enabling sliders when present); per-request via `emotion_enabled` + `emotion_sliders`/`emotion_valence`/`emotion_arousal`, with `emotion_strength` and `emotion_cfg_scale` controlling intensity. Build sets with `scripts/build_emotion_directions.py` and calibrate strength with `scripts/calibrate_emotion_strength.py`.

## Long-form Generation

Text longer than `long_form_chunk_chars` is split into chunks (`long_form_split_mode`: greedy `"word"` packing or `"sentence"` boundaries) and synthesized one chunk per step. Each step regenerates the current chunk as a teacher-forced continuation of the previous `long_form_window_chunks - 1` chunks, so the model stays grounded on already-spoken audio. Only whole chunks are ever fed as context, keeping the acoustic prefix aligned to its transcript text. Set `long_form` to `true`/`false` to force the mode on or off; the default (`null`) auto-engages when the text exceeds the chunk size.

With `long_form_pin_anchor` (default on), the whole first chunk is pinned into every continuation prefix alongside the rolling recent window (the middle is evicted), re-grounding timbre on a stable reference to prevent voice drift over long passages.

`long_form_chain_chunks` chains the chunks in groups of that size. The first chunk, or a saved speech reference, becomes a reference. The first chunk of each group continues the reference alone and starts after a short silence; the other chunks of the group also continue the chunk before them. A change in the voice then cannot build up beyond one group. The last chunk of a group ends like a complete utterance. With `1`, every chunk continues the reference alone. The setting carries across linked requests, where the server counts the chunks.

`prefix_cfg_scale` applies classifier-free guidance relative to the acoustic prefix. Its unconditional twin drops the prefix and context text but keeps the speaker and emotion conditioning; `>1` tightens continuity across chunk joins while `<1`/negative loosens it. It has no effect on the first chunk. Each request uses at most one guidance twin: prefix guidance takes precedence over emotion guidance (`emotion_cfg_scale`), which takes precedence over speaker guidance (`cfg_scale`).

### Saved speech references

The Python server can load pre-generated speech prompts at startup. Set
`ZONOS2_FIXED_REFERENCE_FILE` to a trusted, read-only JSON asset and
`ZONOS2_MODEL_REVISION` to the exact model revision the asset was made for.
Use `--num-tokenizer 0` and register the matching saved `.npy` voices with
`--tts-default-voices-dir`. The server checks the asset against `params.json`
and the saved speaker files. Start without the file setting to leave this off.

`POST /tts/generate` uses a saved prompt only for a matching registered
speaker, language, and explicit seed. Native requests still have no default
seed. The prompt is model context, not part of the audio response. Requests
using continuation or audio tails keep their existing behavior.
`GET /tts/capabilities` lists loaded references by language, speaker ID, and
seed without returning their text or audio tokens.

The `fixed_reference` request field changes when the saved prompt is used.
The default, `"auto"`, keeps the seed match. `"required"` uses the prompt with
any seed or with none, so a retry with another seed keeps the same voice
context; the server returns HTTP 400 if no prompt is loaded for the speaker
and language, or if the request also saves context or uses an audio tail.
`"off"` never uses the prompt.
The `X-TTS-Fixed-Reference` response header reports `applied` or `none`.
A linked request takes its context from its parent. It cannot set this field
and does not send the header.

A saved prompt is a reference, like a response saved with
`retain_as_reference: true`. Every chunk of a long text continues the prompt
alone, not the chunk before it. The model starts each chunk after a short
silence, so a chunk does not start with the end of the prompt, and each chunk
ends like a complete utterance. Such a request therefore splits text at
sentence ends unless it sets `long_form_split_mode` itself.

## Distributed Serving

Tensor parallelism is available with `--tp-size n`. Rank 0 handles API-facing scheduler messages and broadcasts work to the remaining ranks.

## Attention Backends

Zonos2 supports FlashAttention and FlashInfer backends. Use `--attn` to select a backend, or a comma-separated prefill/decode pair such as `--attn fa,fi`.

## CUDA Graph

Decode CUDA graph capture is enabled by default. Set `--cuda-graph-max-bs 0` to disable it, or use a positive value to control the maximum captured batch size.

## Radix Cache

The KV cache manager defaults to radix caching. Use `--cache naive` to select the naive cache manager.
