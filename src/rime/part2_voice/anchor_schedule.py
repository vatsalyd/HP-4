"""Native-anchor prompt scheduling for OmniVoice (training-free split of pronunciation and timbre).

OmniVoice decodes the 8 codebooks of the target audio in ``num_step`` masked steps; a per-layer penalty makes the
lower codebooks commit first. Here the conditional branch uses a NATIVE speaker's voice prompt of the target
language (the anchor) for steps ``< switch_step`` and the ENROLLED speaker's prompt from ``switch_step`` on.
``switch_step = 0`` is plain OmniVoice; ``switch_step = num_step`` is the anchor voice only. The unconditional
branch (target tokens only) does not change. ``duration_from`` picks whose speaking rate sets the output length.

Two-pass (``keep_layers = k > 0``): pass 1 decodes the item with NO voice prompt (OmniVoice "auto" voice, upstream
auto length estimate); pass 2 starts from pass 1's codebook layers ``0..k-1`` (fixed) and decodes only layers
``k..7`` with the enrolled prompt. Output length comes from pass 1 (``duration_from = "generic"``).

Native tempo (``duration_from = "native"``): plain cloning, but the caller fixes the output length
(``target_tokens``, see ``native_target_tokens``) so the speech rate is the target language's native rate instead
of the enrolled speaker's.

With ``switch_step = 0`` and ``duration_from = "enroll"`` this reproduces ``OmniVoice.generate()`` of
k2-fsa/OmniVoice @ 08be0b4c for a single short item exactly: same inputs, same unmasking schedule, same random
calls in the same order (checked on the cluster against the stored devtest outputs). Long items (chunked
generation upstream) are refused instead of silently handled differently.
"""
from __future__ import annotations

import math
from typing import Any

DURATION_SOURCES = ("enroll", "anchor", "generic", "native")


def native_target_tokens(n_syllables: int, native_rate: float, speech_seconds_per_token: float) -> int:
    """Target length for a native speaking rate: syllables / native rate (speech seconds), converted to tokens with
    the measured speech seconds per generated token (OmniVoice output also holds edge silence and pauses)."""
    if native_rate <= 0 or speech_seconds_per_token <= 0:
        raise ValueError("native_rate and speech_seconds_per_token must be positive")
    return max(1, round(n_syllables / native_rate / speech_seconds_per_token))


def unmask_schedule(target_len: int, num_codebooks: int, timesteps: list[float]) -> list[int]:
    """Tokens committed at each step; same arithmetic as OmniVoice._generate_iterative."""
    num_step = len(timesteps) - 1
    total = target_len * num_codebooks
    rem, sched = total, []
    for step in range(num_step):
        num = rem if step == num_step - 1 else min(math.ceil(total * (timesteps[step + 1] - timesteps[step])), rem)
        sched.append(int(num))
        rem -= int(num)
    return sched


def time_steps(num_step: int, t_shift: float) -> list[float]:
    """Float64 version of OmniVoice's shifted time grid (for analysis; generation uses the upstream function)."""
    out = []
    for i in range(num_step + 1):
        t = i / num_step
        out.append(t_shift * t / (1 + (t_shift - 1) * t))
    return out


def committed_fraction(schedule: list[int], switch_step: int) -> float:
    """Share of target tokens already committed when the prompt switches."""
    total = sum(schedule)
    return sum(schedule[:switch_step]) / total if total else 0.0


def choose_anchor(similarity: dict[str, float]) -> str:
    """Native anchor = candidate with the highest similarity to the enrolled speaker; ties -> smaller ID."""
    if not similarity:
        raise ValueError("no native anchor candidates")
    return min(similarity, key=lambda sid: (-similarity[sid], sid))


def validate(switch_step: int, num_step: int, duration_from: str, has_anchor: bool, keep_layers: int = 0) -> None:
    if not 0 <= switch_step <= num_step:
        raise ValueError(f"switch_step must be in [0, {num_step}], got {switch_step}")
    if duration_from not in DURATION_SOURCES:
        raise ValueError(f"duration_from must be one of {DURATION_SOURCES}")
    if keep_layers < 0:
        raise ValueError(f"keep_layers must be >= 0, got {keep_layers}")
    if (keep_layers > 0) != (duration_from == "generic"):
        raise ValueError("two-pass arms (keep_layers > 0) need duration_from='generic', and only they may use it")
    if keep_layers > 0 and switch_step != 0:
        raise ValueError("two-pass arms cannot also switch from an anchor prompt (switch_step must be 0)")
    if (switch_step > 0 or duration_from == "anchor") and not has_anchor:
        raise ValueError("an anchor prompt is required for switch_step > 0 or duration_from='anchor'")


def generate_scheduled(model: Any, text: str, language: str, enroll_prompt: Any, anchor_prompt: Any = None,
                       switch_step: int = 0, duration_from: str = "enroll", gen_config: Any = None,
                       keep_layers: int = 0, target_tokens: int | None = None,
                       target_clamp: tuple[float, float] | None = None, tail_s: float = 0.0,
                       instruct: str | None = None):
    """Generate one item. Returns (audio float32 array, diagnostics dict).

    Runs entirely under torch.inference_mode(), as the upstream OmniVoice.generate() does (preprocessing, the
    decoding loop and the audio-tokenizer decode)."""
    import torch

    with torch.inference_mode():
        return _generate_scheduled(model, text, language, enroll_prompt, anchor_prompt, switch_step,
                                   duration_from, gen_config, keep_layers, target_tokens, target_clamp, tail_s,
                                   instruct)


def clamp_tokens(target: int, enroll_len: int, clamp: tuple[float, float] | None) -> int:
    """Keep a native-tempo length within [lo, hi] x the enrolled-prompt length (OmniVoice drops words when a
    prompt is forced much faster than its own tempo: native_tempo probe, 21 Nov, CER broke below about 0.7x)."""
    if clamp is None:
        return target
    lo, hi = clamp
    if not 0 < lo <= 1 <= hi:
        raise ValueError(f"clamp must satisfy 0 < lo <= 1 <= hi, got {clamp}")
    return max(1, min(max(target, round(lo * enroll_len)), round(hi * enroll_len)))


def _generate_scheduled(model, text, language, enroll_prompt, anchor_prompt, switch_step, duration_from,
                        gen_config, keep_layers=0, target_tokens=None, target_clamp=None, tail_s=0.0,
                        instruct=None):
    import torch
    from omnivoice.models.omnivoice import OmniVoiceGenerationConfig, _get_time_steps

    cfg = gen_config if gen_config is not None else OmniVoiceGenerationConfig()
    validate(switch_step, cfg.num_step, duration_from, anchor_prompt is not None, keep_layers)
    model.eval()
    C, mask_id, dev = model.config.num_audio_codebook, model.config.audio_mask_id, model.device
    if keep_layers >= C:
        raise ValueError(f"keep_layers must be < {C} codebooks, got {keep_layers}")
    task = model._preprocess_all(text=text, language=language, voice_clone_prompt=enroll_prompt,
                                 preprocess_prompt=cfg.preprocess_prompt, instruct=instruct)  # e.g. "indian accent"
    t_len = enroll_len = task.target_lens[0]
    if target_clamp is not None and duration_from != "native":
        raise ValueError("target_clamp applies only to duration_from='native'")
    if duration_from == "anchor":
        t_len = model._estimate_target_tokens(task.texts[0], anchor_prompt.ref_text,
                                              anchor_prompt.ref_audio_tokens.size(-1))
    elif duration_from == "generic":
        t_len = model._estimate_target_tokens(task.texts[0], None, None)  # upstream auto-voice length
    elif duration_from == "native":
        if not target_tokens or target_tokens < 1:
            raise ValueError("duration_from='native' needs target_tokens >= 1")
        t_len = clamp_tokens(int(target_tokens), enroll_len, target_clamp)
    if tail_s:  # end margin: the last word was cut when the length ran out (test-set listening, 30 Nov); unused
        t_len += int(round(tail_s * model.audio_tokenizer.config.frame_rate))  # margin is trimmed as silence
    threshold = int(cfg.audio_chunk_threshold * model.audio_tokenizer.config.frame_rate)
    if t_len > threshold:
        raise ValueError(f"target of {t_len} tokens exceeds the short-item threshold {threshold}; "
                         "chunked generation is not supported here")

    def build(ref_text, ref_audio_tokens):
        inp = model._prepare_inference_inputs(task.texts[0], t_len, ref_text, ref_audio_tokens,
                                              task.langs[0], task.instructs[0], cfg.denoise)
        c_len = inp["input_ids"].size(2)
        ids = torch.full((2, C, c_len), mask_id, dtype=torch.long, device=dev)
        am = torch.zeros((2, c_len), dtype=torch.bool, device=dev)
        att = torch.zeros((2, 1, c_len, c_len), dtype=torch.bool, device=dev)
        ids[0, :, :c_len] = inp["input_ids"]
        am[0, :c_len] = inp["audio_mask"]
        att[0, :, :c_len, :c_len] = True
        ids[1, :, :t_len] = inp["input_ids"][..., -t_len:]
        am[1, :t_len] = inp["audio_mask"][..., -t_len:]
        att[1, :, :t_len, :t_len] = True
        if c_len > t_len:
            pad = torch.arange(t_len, c_len, device=dev)
            att[1, :, pad, pad] = True
        return [c_len, ids, am, att]

    timesteps = _get_time_steps(t_start=0.0, t_end=1.0, num_step=cfg.num_step, t_shift=cfg.t_shift).tolist()
    tokens = torch.full((1, C, t_len), mask_id, dtype=torch.long, device=dev)
    diag = dict(target_tokens=int(t_len), duration_from=duration_from, switch_step=int(switch_step))
    if duration_from == "native":
        diag.update(enroll_tokens=int(enroll_len), native_tokens=int(target_tokens))
    if keep_layers:
        # pass 1: no voice prompt (OmniVoice auto voice); only its lowest codebook layers are kept
        generic = torch.full((1, C, t_len), mask_id, dtype=torch.long, device=dev)
        _unmask(model, cfg, {"enroll": build(None, None)}, generic, t_len, unmask_schedule(t_len, C, timesteps),
                0, {})
        tokens[:, :keep_layers] = generic[:, :keep_layers]
        diag["keep_layers"] = int(keep_layers)

    states = {"enroll": build(enroll_prompt.ref_text, enroll_prompt.ref_audio_tokens)}
    if switch_step > 0:
        states["anchor"] = build(anchor_prompt.ref_text, anchor_prompt.ref_audio_tokens)
    _sync(states, tokens[0:1, :, :t_len], t_len)
    sched = unmask_schedule(t_len, C - keep_layers, timesteps)  # pass 2 decodes only the still-masked layers
    diag["committed_fraction_at_switch"] = round(committed_fraction(sched, switch_step), 6)
    _unmask(model, cfg, states, tokens, t_len, sched, switch_step, diag)

    if keep_layers and not torch.equal(tokens[:, :keep_layers], generic[:, :keep_layers]):
        raise RuntimeError("two-pass: pass-1 layers changed during pass 2")
    if (tokens == mask_id).any():
        raise RuntimeError("masked tokens left after decoding")
    audio = model._decode_and_post_process(tokens[0, :, :t_len], task.ref_rms[0], cfg)
    return audio, diag


def _sync(states, sample, t_len):
    """Write the current target tokens into every prompt state (cond and uncond rows)."""
    for st_c_len, st_ids, _, _ in states.values():
        st_ids[0:1, :, st_c_len - t_len:st_c_len] = sample
        st_ids[1:2, :, :t_len] = sample


def _unmask(model, cfg, states, tokens, t_len, sched, switch_step, diag):
    """Iterative unmasking, same arithmetic as OmniVoice._generate_iterative; the anchor state (if any) drives
    steps < switch_step, the enrolled state the rest. Only masked positions can be filled."""
    import torch
    from omnivoice.models.omnivoice import _gumbel_sample

    C, mask_id = model.config.num_audio_codebook, model.config.audio_mask_id
    layer_ids = torch.arange(C, device=model.device).view(1, -1, 1)
    for step in range(cfg.num_step):
        if step == switch_step and 0 < switch_step < cfg.num_step:
            diag["layer_committed_at_switch"] = [round(float(x), 4) for x in
                                                 (tokens[0] != mask_id).float().mean(dim=-1).tolist()]
        c_len, ids, am, att = states["anchor" if step < switch_step else "enroll"]
        logits = model(input_ids=ids, audio_mask=am, attention_mask=att).logits.to(torch.float32)
        k = sched[step]
        if k <= 0:
            continue
        c_logits = logits[0:1, :, c_len - t_len:c_len, :]
        u_logits = logits[1:2, :, :t_len, :]
        pred, scores = model._predict_tokens_with_scoring(c_logits, u_logits, cfg)
        scores = scores - (layer_ids * cfg.layer_penalty_factor)
        if cfg.position_temperature > 0.0:
            scores = _gumbel_sample(scores, cfg.position_temperature)
        sample = tokens[0:1, :, :t_len]
        scores.masked_fill_(sample != mask_id, -float("inf"))
        _, topk = torch.topk(scores.flatten(), k)
        flat = sample.flatten()
        flat[topk] = pred.flatten()[topk]
        sample.copy_(flat.view_as(sample))
        tokens[0:1, :, :t_len] = sample
        _sync(states, sample, t_len)
