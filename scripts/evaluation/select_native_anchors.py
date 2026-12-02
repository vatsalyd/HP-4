#!/usr/bin/env python3
"""Pick one native anchor per (speaker, target language) for the anchor-schedule probe (run in the scoring env).

Rule (configs/part2_voice/anchor_probe.json): among part2_dev_open_v1 speakers whose enrollment language equals the
target language, the one whose enrollment is closest to the speaker's enrollment by WavLM-base-plus-sv cosine
(pinned revision); ties -> smaller speaker_id. A speaker is never its own anchor (it is not native in its targets).
"""
from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
from rime.part2_voice.anchor_schedule import choose_anchor  # noqa: E402


def pairs_needed(dt_dir: Path, langs: list[str]) -> list[tuple[str, str]]:
    with open(dt_dir / "devtest_manifest.csv", encoding="utf-8", newline="") as f:
        return sorted({(r["speaker_id"], r["target_language"]) for r in csv.DictReader(f)
                       if r["target_language"] in langs})


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--config", required=True, type=Path)
    ap.add_argument("--dt-dir", required=True, type=Path)
    ap.add_argument("--enr-dir", required=True, type=Path)
    ap.add_argument("--out", required=True, type=Path)
    a = ap.parse_args(argv)
    cfg = json.loads(a.config.read_text(encoding="utf-8"))

    import soundfile as sf
    import torch
    import torchaudio
    from huggingface_hub import snapshot_download
    from transformers import Wav2Vec2FeatureExtractor, WavLMForXVector

    repo, rev = cfg["scoring"]["wavlm"]
    snap = snapshot_download(repo_id=repo, revision=rev, allow_patterns=["*.json", "pytorch_model.bin"], max_workers=1)
    fe = Wav2Vec2FeatureExtractor.from_pretrained(snap)
    wavlm = WavLMForXVector.from_pretrained(snap).to("cuda").eval()

    def embed(path: Path):
        x, sr = sf.read(path, dtype="float32", always_2d=True)
        w = torch.from_numpy(x.mean(axis=1))
        w = torchaudio.functional.resample(w, sr, 16000) if sr != 16000 else w
        inp = fe(w.numpy(), sampling_rate=16000, return_tensors="pt", padding=True).to("cuda")
        with torch.inference_mode():
            return torch.nn.functional.normalize(wavlm(**inp).embeddings.float(), dim=-1)

    with open(a.enr_dir / "speakers.csv", encoding="utf-8", newline="") as f:
        speakers = list(csv.DictReader(f))
    lang_of = {s["speaker_id"]: s["language"] for s in speakers}
    emb = {s["speaker_id"]: embed(a.enr_dir / s["enrollment_path"]) for s in speakers}
    rows = []
    for spk, target in pairs_needed(a.dt_dir, cfg["items"]["languages"]):
        cands = [s for s, lang in lang_of.items() if lang == target and s != spk]
        sims = {c: float(torch.nn.functional.cosine_similarity(emb[spk], emb[c]).item()) for c in cands}
        best = choose_anchor(sims)
        rows.append(dict(speaker_id=spk, target_language=target, anchor_speaker_id=best,
                         cosine=round(sims[best], 4), candidates=";".join(f"{c}:{sims[c]:.4f}" for c in sorted(sims))))
    a.out.parent.mkdir(parents=True, exist_ok=True)
    with open(a.out, "w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    for r in rows:
        print(f"{r['speaker_id']:10s} -> {r['target_language']}: {r['anchor_speaker_id']} ({r['cosine']})")
    print("ANCHORS_DONE", len(rows))


if __name__ == "__main__":
    main()
