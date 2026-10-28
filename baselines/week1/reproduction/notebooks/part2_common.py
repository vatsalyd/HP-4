"""Small shared helpers for the public Part 2 Week-1 baseline."""
from pathlib import Path
import json
import subprocess

from rime_dev import write_json
from vaani_source import retry_network_call

SEED_CODE = "51383efd921027683c89e5348211d93ff12ac2a8"
DATASET = "google/fleurs"
DATA_REVISION = "70bb2e84b976b7e960aa89f1c648e09c59f894dd"
PINS = {
    "tts": ("ai4bharat/indic-parler-tts-pretrained", "faa38664b5cd23884dfa2a80ecd36a8c10f606e1"),
    "description_tokenizer": ("google/flan-t5-large", "0613663d0d48ea86ba8cb3d7a44f0f65dc596a2a"),
    "seed": ("Plachta/Seed-VC", "257283f9f41585055e8f858fba4fd044e5caed6e"),
    "campplus": ("funasr/campplus", "e4b6ede7ce16997aff4ae69fbca1f0175e2afede"),
    "content_encoder": ("openai/whisper-small", "973afd24965f72e36ca33b3055d56a652f456b4d"),
    "vocoder": ("nvidia/bigvgan_v2_22khz_80band_256x", "633ff708ed5b74903e86ff1298cf4a98e921c513"),
    "speaker_metric": ("microsoft/wavlm-base-plus-sv", "feb593a6c23c1cc3d9510425c29b0a14d2b07b1e"),
}
LANGUAGES = {"hi": "hi_in", "ta": "ta_in", "en": "en_us"}
SEED_WEIGHTS = "DiT_seed_v2_uvit_whisper_small_wavenet_bigvgan_pruned.pth"
SEED_CONFIG = "config_dit_mel_seed_uvit_whisper_small_wavenet.yml"


def snapshot(role, patterns):
    from huggingface_hub import snapshot_download
    repo, revision = PINS[role]
    return Path(retry_network_call(lambda: snapshot_download(repo_id=repo, revision=revision,
                allow_patterns=patterns, max_workers=1, etag_timeout=60), label=f"Part2 {role}"))


def data_file(filename):
    from huggingface_hub import hf_hub_download
    return Path(retry_network_call(lambda: hf_hub_download(repo_id=DATASET, repo_type="dataset",
                revision=DATA_REVISION, filename=filename, etag_timeout=60), label=f"FLEURS {filename}"))


def source_checkout():
    root = Path(__file__).resolve().parent / "vendor" / "seed-vc"
    if not root.exists():
        root.parent.mkdir(parents=True, exist_ok=True)
        subprocess.check_call(["git", "clone", "https://github.com/Plachtaa/seed-vc.git", str(root)])
        subprocess.check_call(["git", "-C", str(root), "checkout", "--detach", SEED_CODE])
    actual = subprocess.check_output(["git", "-C", str(root), "rev-parse", "HEAD"], text=True).strip()
    dirty = subprocess.check_output(["git", "-C", str(root), "status", "--porcelain", "--untracked-files=no"], text=True).strip()
    if actual != SEED_CODE or dirty:
        raise ValueError("Seed-VC source is not the clean pinned checkout")
    return root


def record_pins(root):
    write_json(Path(root) / "public_baseline_pins.json", dict(models=PINS,
        seed_code=SEED_CODE, dataset=DATASET, dataset_revision=DATA_REVISION,
        dataset_license="CC-BY-4.0", baseline_composition_judge_approval="not recorded",
        scope="Week-1 public inference only; no fine-tuning; not contributed test data"))


def freeze_json(path, value):
    path = Path(path)
    value = json.loads(json.dumps(value))
    if path.exists() and json.loads(path.read_text(encoding="utf-8")) != value:
        raise ValueError(f"{path.name} changed; preserve this dev round and use a new output directory")
    write_json(path, value)
