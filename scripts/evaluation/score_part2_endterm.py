#!/usr/bin/env python3
"""End-term Part 2 automatic measures (post-freeze scoring code, team 9984).

Per item and per role (system, baseline): WavLM-base-plus-sv cosine of the output to the enrollment, and of the
released reference recording to the same enrollment; Whisper-large-v3 CER (language set to the target language,
PS normalization) of the output and of the reference. Points per the end-term instructions:
  similarity      = 2.0 x mean over hi/ta/en of clamp01(mean our cosine / mean reference cosine)   (capped at 2)
  intelligibility = 1.5 x mean over hi/ta/en of clamp01((1 - mean our CER) / (1 - mean reference CER))
with the PS rule "reference value <= 0 -> our own value kept in [0, 1]" (rime.common.ps_scoring).
95% CIs: Appendix A bootstrap (rime.common.protocol), 1,000 replicates, positions 24 and 974, each language resampled
on its own and the languages averaged; system and baseline use the same draws, so the difference is paired.

  features (GPU, omnivoice env): python -B scripts/evaluation/score_part2_endterm.py features --items items.csv \
      --enr-root <inputs/part2> --outputs <outputs.zip unpacked> --answers <answers package dir> --out <dir>
  summary  (CPU):                python -B scripts/evaluation/score_part2_endterm.py summary --out <dir> --seed 20261203
                                 (writes part2_summary.csv and part2_means.csv from part2_items.csv)

--outputs holds part2/{system,baseline}/<team>/<item>.wav (the locked outputs.zip layout). The answers package layout
is not known before release, so a reference recording is found by its pooled ID: a .wav under --answers whose path
ends in <team>/<item>.wav, <team>__<item>.wav or <team>_<item>.wav. Exactly one match per item, or STOP.
"""
from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
from rime.common import protocol, ps_scoring  # noqa: E402

WHISPER = ("openai/whisper-large-v3", "06f233fe06e710322aca913c1bc4249a0d71fce1")
WAVLM = ("microsoft/wavlm-base-plus-sv", "feb593a6c23c1cc3d9510425c29b0a14d2b07b1e")
ROLES = ("system", "baseline")
LANGS = ps_scoring.PART2_LANGUAGES
ITEM_COLS = ["pooled_id", "role", "language", "similarity", "reference_similarity", "cer", "reference_cer",
             "asr_text", "reference_asr_text", "output_file", "reference_file"]


def read_items(path: Path) -> list[dict]:
    with open(path, encoding="utf-8-sig", newline="") as f:
        rows = list(csv.DictReader(f))
    need = {"pooled_id", "target_language", "text", "enrollment_audio"}
    if not rows or need - set(rows[0]):
        sys.exit(f"STOP: {path.name} needs columns {sorted(need)}")
    if len({r["pooled_id"] for r in rows}) != len(rows) or {r["target_language"] for r in rows} - set(LANGS):
        sys.exit("STOP: duplicate pooled_id or a target language outside hi/ta/en")
    return rows


def find_references(answers: Path, ids: list[str]) -> dict[str, Path]:
    wavs = [p for p in answers.rglob("*") if p.suffix.lower() == ".wav"]
    found, bad = {}, []
    for pid in ids:
        team, item = pid.split("/", 1)
        keys = (f"{team}/{item}.wav", f"{team}__{item}.wav", f"{team}_{item}.wav")
        hits = [p for p in wavs if p.as_posix().endswith(keys) and
                (p.as_posix().endswith(keys[0]) or p.name in keys[1:])]
        if len(hits) != 1:
            bad.append(f"{pid} ({len(hits)} matches)")
        else:
            found[pid] = hits[0]
    if bad:
        sys.exit(f"STOP: {len(bad)} reference recordings not found exactly once, first {bad[0]}")
    return found


def tool_versions() -> dict:
    """Pinned model revisions plus the library versions of this environment."""
    from importlib.metadata import version
    libs = ("torch", "torchaudio", "transformers", "huggingface_hub", "soundfile", "numpy")
    return dict(whisper=WHISPER, wavlm=WAVLM, python=sys.version.split()[0], **{k: version(k) for k in libs})


def features(a) -> None:
    import soundfile as sf
    import torch
    import torchaudio
    from huggingface_hub import snapshot_download
    from transformers import AutoModelForSpeechSeq2Seq, AutoProcessor, Wav2Vec2FeatureExtractor, WavLMForXVector

    rows = read_items(a.items)
    refs = find_references(a.answers, [r["pooled_id"] for r in rows])
    outs = {(r["pooled_id"], role): a.outputs / "part2" / role / f"{r['pooled_id']}.wav" for r in rows for role in ROLES}
    missing = [p.relative_to(a.outputs).as_posix() for p in outs.values() if not p.is_file()]  # no host paths
    if missing:
        sys.exit(f"STOP: {len(missing)} output files missing, first {missing[0]}")
    dev = torch.device("cuda")
    w_snap = snapshot_download(WHISPER[0], revision=WHISPER[1], allow_patterns=["*.json", "*.txt", "*.safetensors"])
    proc = AutoProcessor.from_pretrained(w_snap)
    whisper = AutoModelForSpeechSeq2Seq.from_pretrained(w_snap, torch_dtype=torch.float16).to(dev).eval()
    whisper.generation_config.forced_decoder_ids = None
    s_snap = snapshot_download(WAVLM[0], revision=WAVLM[1], allow_patterns=["*.json", "pytorch_model.bin"])
    fe = Wav2Vec2FeatureExtractor.from_pretrained(s_snap)
    wavlm = WavLMForXVector.from_pretrained(s_snap).to(dev).eval()

    def load16(p):
        x, sr = sf.read(p, dtype="float32", always_2d=True)
        w = torch.from_numpy(x.mean(axis=1))
        return torchaudio.functional.resample(w, sr, 16000) if sr != 16000 else w

    @torch.inference_mode()
    def transcribe(p, lang):
        x = proc(load16(p).numpy(), sampling_rate=16000, return_tensors="pt", return_attention_mask=True).to(dev)
        x["input_features"] = x["input_features"].half()
        ids = whisper.generate(**x, task="transcribe", language=lang, do_sample=False, num_beams=1, max_new_tokens=440)
        return proc.batch_decode(ids, skip_special_tokens=True)[0].strip()

    @torch.inference_mode()
    def embed(p):
        x = fe(load16(p).numpy(), sampling_rate=16000, return_tensors="pt", padding=True).to(dev)
        return torch.nn.functional.normalize(wavlm(**x).embeddings.float(), dim=-1)

    a.out.mkdir(parents=True, exist_ok=True)
    result = []
    for r in rows:
        pid, lang = r["pooled_id"], r["target_language"]
        enr = embed(a.enr_root / r["enrollment_audio"])
        ref_hyp = transcribe(refs[pid], lang)
        ref_sim = float((embed(refs[pid]) * enr).sum())
        for role in ROLES:
            hyp = transcribe(outs[pid, role], lang)
            result.append(dict(pooled_id=pid, role=role, language=lang,
                               similarity=round(float((embed(outs[pid, role]) * enr).sum()), 6),
                               reference_similarity=round(ref_sim, 6), cer=round(ps_scoring.cer(r["text"], hyp), 6),
                               reference_cer=round(ps_scoring.cer(r["text"], ref_hyp), 6), asr_text=hyp,
                               reference_asr_text=ref_hyp,  # paths relative to --outputs / --answers: no host paths
                               output_file=outs[pid, role].relative_to(a.outputs).as_posix(),
                               reference_file=refs[pid].relative_to(a.answers).as_posix()))
        print(pid, "scored", flush=True)
    with open(a.out / "part2_items.csv", "w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, ITEM_COLS)
        w.writeheader()
        w.writerows(result)
    (a.out / "part2_tools.json").write_text(json.dumps(tool_versions(), indent=1), encoding="utf-8")
    print("PART2_FEATURES_DONE", len(result))


def lang_ratio(measure: str, rows: list[dict]) -> float:
    """One language: ratio of means against the reference recordings, as in rime.common.ps_scoring."""
    mean = ps_scoring.mean
    if measure == "speaker_similarity":
        return ps_scoring.similarity_ratio(mean(r["similarity"] for r in rows), mean(r["reference_similarity"] for r in rows))
    return ps_scoring.intelligibility_ratio(mean(r["cer"] for r in rows), mean(r["reference_cer"] for r in rows))


def summarize(rows: list[dict], seed: int) -> list[dict]:
    by = {(r["role"], r["language"], r["pooled_id"]): r for r in rows}
    ids = {lang: sorted({r["pooled_id"] for r in rows if r["language"] == lang}) for lang in LANGS}
    out = []
    for measure in ("speaker_similarity", "intelligibility"):
        weight, reps = ps_scoring.PART2_POINTS[measure], {}
        for role in ROLES:
            per_lang = {lang: lang_ratio(measure, [by[role, lang, i] for i in ids[lang]]) for lang in LANGS}
            point = ps_scoring.part2_points(measure, per_lang)
            lang_reps = [protocol.bootstrap_replicates(seed, f"part2_{measure}_{lang}", ids[lang],
                                                       lambda d, l=lang: lang_ratio(measure, [by[role, l, i] for i in d]))
                         for lang in LANGS]
            reps[role] = [weight * v for v in protocol.mean_replicates(*lang_reps)]
            lo, hi = protocol.ci_from_replicates(reps[role])
            out.append(dict(measure=measure, role=role, points=round(point, 4), ci_low=round(lo, 4), ci_high=round(hi, 4),
                            **{f"ratio_{lang}": round(per_lang[lang], 4) for lang in LANGS}))
        diff = [s - b for s, b in zip(reps["system"], reps["baseline"])]
        lo, hi = protocol.ci_from_replicates(diff)
        out.append(dict(measure=measure, role="system_minus_baseline",
                        points=round(out[-2]["points"] - out[-1]["points"], 4), ci_low=round(lo, 4), ci_high=round(hi, 4)))
    return out


MEAN_COLS = ("similarity", "reference_similarity", "cer", "reference_cer")


def means(rows: list[dict]) -> list[dict]:
    """Raw per-language means of the four inputs to the ratios (they show what the [0, 1] cap hides)."""
    out = []
    for role in ROLES:
        for lang in LANGS:
            x = [r for r in rows if r["role"] == role and r["language"] == lang]
            out.append(dict(role=role, language=lang, n=len(x),
                            **{k: round(ps_scoring.mean(r[k] for r in x), 4) for k in MEAN_COLS}))
    return out


def summary(a) -> None:
    with open(a.out / "part2_items.csv", encoding="utf-8", newline="") as f:
        rows = [dict(r, **{k: float(r[k]) for k in MEAN_COLS}) for r in csv.DictReader(f)]
    with open(a.out / "part2_means.csv", "w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, ["role", "language", "n", *MEAN_COLS])
        w.writeheader()
        w.writerows(means(rows))
    res = summarize(rows, a.seed)
    cols = ["measure", "role", "points", "ci_low", "ci_high"] + [f"ratio_{lang}" for lang in LANGS]
    with open(a.out / "part2_summary.csv", "w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, cols)
        w.writeheader()
        w.writerows(res)
    for r in res:
        print(r)
    print("PART2_SUMMARY_DONE")


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("stage", choices=("features", "summary"))
    ap.add_argument("--out", required=True, type=Path)
    ap.add_argument("--items", type=Path)
    ap.add_argument("--enr-root", type=Path)
    ap.add_argument("--outputs", type=Path)
    ap.add_argument("--answers", type=Path)
    ap.add_argument("--seed", type=int, default=20261203)
    a = ap.parse_args(argv)
    if a.stage == "features":
        missing = [k for k in ("items", "enr_root", "outputs", "answers") if getattr(a, k) is None]
        if missing:
            sys.exit(f"STOP: features needs --{', --'.join(m.replace('_', '-') for m in missing)}")
        features(a)
    else:
        summary(a)


if __name__ == "__main__":
    main()
