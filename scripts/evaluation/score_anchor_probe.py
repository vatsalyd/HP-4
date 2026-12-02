#!/usr/bin/env python3
"""Score every arm of the anchor-schedule probe (run in the scoring env, e.g. p2-train).

Per clip: CER (Whisper large-v3, language forced, PS normalization), speaker similarity (WavLM-base-plus-sv cosine to
the ENROLLMENT clip, PS definition), UTMOS22 (naturalness proxy), MMS-LID probability of the speaker's enrollment
language (accent-leakage proxy) and of the target language, and syllables per second. All models pinned in the
config. Also writes lid_sanity.csv: MMS-LID on every native enrollment clip, to show the proxy recognises natives.
"""
from __future__ import annotations

import argparse
import csv
import json
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
from rime.common import ps_scoring, tempo  # noqa: E402

COLUMNS = ["arm", "item_id", "speaker_id", "enrollment_language", "language", "status", "switch_step", "duration_from",
           "anchor_speaker_id", "committed_fraction_at_switch", "cer", "speaker_similarity", "utmos", "lid_source",
           "lid_target", "syllables_per_second", "duration_seconds", "asr_text"]


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--config", required=True, type=Path)
    ap.add_argument("--probe-dir", required=True, type=Path, help="folder with out/<arm>/*.json|wav")
    ap.add_argument("--enr-dir", required=True, type=Path)
    ap.add_argument("--speechmos", required=True, type=Path, help="SpeechMOS checkout (pinned commit)")
    ap.add_argument("--utmos-weights", required=True, type=Path)
    a = ap.parse_args(argv)
    cfg = json.loads(a.config.read_text(encoding="utf-8"))
    sc = cfg["scoring"]

    import soundfile as sf
    import torch
    import torchaudio
    from huggingface_hub import snapshot_download
    from transformers import (AutoFeatureExtractor, AutoModelForAudioClassification, AutoModelForSpeechSeq2Seq,
                              AutoProcessor, Wav2Vec2FeatureExtractor, WavLMForXVector)

    dev = torch.device("cuda")
    head = subprocess.check_output(["git", "-C", str(a.speechmos), "rev-parse", "HEAD"], text=True).strip()
    if head != sc["utmos"][1]:
        sys.exit(f"STOP: SpeechMOS at {head}, expected {sc['utmos'][1]}")
    sys.path.insert(0, str(a.speechmos))
    from speechmos.utmos22.strong.model import UTMOS22Strong

    w_snap = snapshot_download(repo_id=sc["whisper"][0], revision=sc["whisper"][1],
                               allow_patterns=["*.json", "*.txt", "*.model", "*.safetensors"], max_workers=1)
    proc = AutoProcessor.from_pretrained(w_snap)
    whisper = AutoModelForSpeechSeq2Seq.from_pretrained(w_snap, torch_dtype=torch.float16, use_safetensors=True,
                                                        attn_implementation="sdpa").to(dev).eval()
    whisper.generation_config.forced_decoder_ids = None
    s_snap = snapshot_download(repo_id=sc["wavlm"][0], revision=sc["wavlm"][1],
                               allow_patterns=["*.json", "pytorch_model.bin"], max_workers=1)
    fe = Wav2Vec2FeatureExtractor.from_pretrained(s_snap)
    wavlm = WavLMForXVector.from_pretrained(s_snap).to(dev).eval()
    l_snap = snapshot_download(repo_id=sc["lid"][0], revision=sc["lid"][1],
                               allow_patterns=["*.json", "*.txt", "*.safetensors"], max_workers=1)
    lid_fe = AutoFeatureExtractor.from_pretrained(l_snap)
    lid = AutoModelForAudioClassification.from_pretrained(l_snap).to(dev).eval()
    label2id = {str(v): int(k) for k, v in (lid.config.id2label or {}).items()}  # MMS-LID ships id2label only
    label_ids = {}
    for lang, code in sc["lid_labels"].items():
        if code not in label2id:
            sys.exit(f"STOP: LID model has no label {code!r} for {lang}")
        label_ids[lang] = label2id[code]
    utmos = UTMOS22Strong()
    utmos.load_state_dict(torch.load(a.utmos_weights, map_location="cpu", weights_only=True), strict=True)
    utmos = utmos.to(dev).eval()

    def load16(p):
        x, sr = sf.read(p, dtype="float32", always_2d=True)
        w = torch.from_numpy(x.mean(axis=1))
        return torchaudio.functional.resample(w, sr, 16000) if sr != 16000 else w

    @torch.inference_mode()
    def transcribe(w16, lang):
        x = proc(w16.numpy(), sampling_rate=16000, return_tensors="pt", return_attention_mask=True).to(dev)
        x["input_features"] = x["input_features"].half()
        ids = whisper.generate(**x, task="transcribe", language=lang, do_sample=False, num_beams=1, max_new_tokens=440)
        return proc.batch_decode(ids, skip_special_tokens=True)[0].strip()

    @torch.inference_mode()
    def embed(w16):
        x = fe(w16.numpy(), sampling_rate=16000, return_tensors="pt", padding=True).to(dev)
        return torch.nn.functional.normalize(wavlm(**x).embeddings.float(), dim=-1)

    @torch.inference_mode()
    def lid_probs(w16):
        x = lid_fe(w16.numpy(), sampling_rate=16000, return_tensors="pt").to(dev)
        p = torch.softmax(lid(**x).logits.float(), dim=-1)[0]
        return {lang: float(p[i]) for lang, i in label_ids.items()}

    @torch.inference_mode()
    def mos(path):
        x, sr = sf.read(path, dtype="float32", always_2d=True)
        return float(utmos(torch.from_numpy(x.mean(axis=1)).unsqueeze(0).to(dev), sr).item())

    with open(a.enr_dir / "speakers.csv", encoding="utf-8", newline="") as f:
        speakers = list(csv.DictReader(f))
    enr = {}
    sanity = []
    for s in speakers:
        w16 = load16(a.enr_dir / s["enrollment_path"])
        enr[s["speaker_id"]] = embed(w16)
        if s["language"] in label_ids:
            sanity.append(dict(speaker_id=s["speaker_id"], language=s["language"],
                               **{f"p_{k}": round(v, 4) for k, v in lid_probs(w16).items()}))
    with open(a.probe_dir / "lid_sanity.csv", "w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, list(sanity[0]))
        w.writeheader()
        w.writerows(sanity)

    rows = []
    for arm in cfg["arms"]:
        for rec in sorted((a.probe_dir / "out" / arm["name"]).glob("*.json")):
            r = json.loads(rec.read_text(encoding="utf-8"))
            base = dict(arm=arm["name"], item_id=r["item_id"], speaker_id=r["speaker_id"],
                        enrollment_language=r["enrollment_language"], language=r["target_language"],
                        status=r["status"], switch_step=arm["switch_step"], duration_from=arm["duration_from"],
                        anchor_speaker_id=r.get("anchor_speaker_id", ""),
                        committed_fraction_at_switch=r.get("committed_fraction_at_switch", ""))
            if r["status"] != "ok":
                rows.append(base)
                continue
            wav = rec.with_suffix(".wav")
            w16 = load16(wav)
            hyp = transcribe(w16, r["target_language"])
            probs = lid_probs(w16)
            rows.append(dict(base, cer=round(ps_scoring.cer(r["text"], hyp), 5),
                             speaker_similarity=round(float(torch.nn.functional.cosine_similarity(
                                 embed(w16), enr[r["speaker_id"]]).item()), 5),
                             utmos=round(mos(wav), 4), lid_source=round(probs[r["enrollment_language"]], 5),
                             lid_target=round(probs[r["target_language"]], 5),
                             syllables_per_second=round(tempo.syllable_rate(r["text"], r["duration_seconds"]), 4),
                             duration_seconds=r["duration_seconds"], asr_text=hyp))
        print(arm["name"], "scored", flush=True)
    with open(a.probe_dir / "items.csv", "w", encoding="utf-8-sig", newline="") as f:
        w = csv.DictWriter(f, COLUMNS, restval="")
        w.writeheader()
        w.writerows(rows)
    print("SCORE_DONE", len(rows))


if __name__ == "__main__":
    main()
