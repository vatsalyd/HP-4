"""Raw WavLM speaker cosine for the nine Part 2 dev outputs; no fake ratios."""
import argparse
import json
from pathlib import Path

from part2_common import PINS, LANGUAGES, snapshot
from rime_dev import read_csv, sha256_file, write_csv, write_json


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", default="artifacts/part2_week1")
    args = p.parse_args()
    root = Path(args.root).resolve()
    rows = read_csv(root / "samples_all.csv")
    if len(rows) != 9 or any(sum(r["language"] == lang for r in rows) != 3 for lang in LANGUAGES):
        raise ValueError("Expected nine outputs, three per target language")
    import torch
    import torchaudio
    import soundfile as sf
    from transformers import WavLMForXVector, Wav2Vec2FeatureExtractor
    model_path = snapshot("speaker_metric", ["*.json", "pytorch_model.bin"])
    extractor = Wav2Vec2FeatureExtractor.from_pretrained(model_path)
    model = WavLMForXVector.from_pretrained(model_path).to("cuda").eval()
    embeddings = {}
    def embed(path, digest):
        if sha256_file(path) != digest:
            raise ValueError("Evaluation audio changed")
        if digest not in embeddings:
            wave, sr = sf.read(path, dtype="float32", always_2d=True)
            wave = torch.from_numpy(wave.mean(axis=1))
            if sr != 16000:
                wave = torchaudio.functional.resample(wave, sr, 16000)
            inputs = extractor(wave.numpy(), sampling_rate=16000, return_tensors="pt", padding=True).to("cuda")
            with torch.inference_mode():
                value = model(**inputs).embeddings
            embeddings[digest] = torch.nn.functional.normalize(value.float(), dim=-1)
        return embeddings[digest]
    scores = []
    for row in rows:
        enrollment = embed(root / row["enrollment_path"], row["enrollment_sha256"])
        output = embed(root / row["audio_path"], row["audio_sha256"])
        similarity = torch.nn.functional.cosine_similarity(enrollment, output).item()
        scores.append(dict(sentence_id=row["sentence_id"], language=row["language"],
            enrollment_language=row["enrollment_language"], wavlm_cosine=similarity))
    means = {language:sum(r["wavlm_cosine"] for r in scores if r["language"]==language)/3 for language in LANGUAGES}
    result = dict(model=PINS["speaker_metric"], items=9, items_per_language=3,
        cosine_by_target_language=means, equal_language_mean=sum(means.values())/3,
        metric="raw enrollment-output cosine; not normalized PS points",
        real_reference_comparison="unavailable: public source lacks matched multilingual speaker references")
    write_csv(root / "wavlm_items.csv", scores, list(scores[0]))
    write_json(root / "wavlm_dev_results.json", result)
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
