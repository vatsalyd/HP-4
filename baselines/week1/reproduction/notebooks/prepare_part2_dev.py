"""Three public FLEURS enrollments and three texts for a nine-output dev check."""
import argparse
import csv
import io
import tarfile
from pathlib import Path

from part2_common import DATASET, DATA_REVISION, LANGUAGES, data_file, record_pins
from rime_dev import sha256_file, write_csv, write_json


def choose_rows(rows):
    valid = [r for r in rows if len(r) >= 7 and r[2].strip()]
    enrollment = next((r for r in valid if 10 <= int(r[5]) / 16000 <= 20), None)
    if enrollment is None:
        raise ValueError("No 10-20 second enrollment found; inspect metadata")
    sentence = next((r for r in valid if r[1] != enrollment[1] and 5 <= len(r[2].split()) <= 20), None)
    if sentence is None:
        raise ValueError("No independent short development text found")
    return enrollment, sentence


def member_bytes(archive_path, filename):
    if Path(filename).name != filename:
        raise ValueError("Expected a plain audio filename")
    with tarfile.open(archive_path, "r:gz") as archive:
        matches = [m for m in archive.getmembers() if m.isfile() and Path(m.name).name == filename]
        if len(matches) != 1:
            raise ValueError("Audio filename is missing or ambiguous inside the archive")
        return archive.extractfile(matches[0]).read()


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--output", default="artifacts/part2_week1")
    args = p.parse_args()
    root = Path(args.output).resolve()
    if (root / "enrollments.csv").exists():
        raise FileExistsError("Public dev selection already exists; preserve it and reuse the files")
    root.mkdir(parents=True, exist_ok=True)
    record_pins(root)
    import soundfile as sf
    enrollments, provenance = [], []
    for language, config in LANGUAGES.items():
        metadata = data_file(f"data/{config}/dev.tsv")
        with metadata.open(encoding="utf-8", newline="") as stream:
            enrollment, sentence = choose_rows(list(csv.reader(stream, delimiter="\t")))
        archive = data_file(f"data/{config}/audio/dev.tar.gz")
        blob = member_bytes(archive, enrollment[1])
        info = sf.info(io.BytesIO(blob))
        duration = info.frames / info.samplerate
        if not 10 <= duration <= 20 or info.samplerate != 16000:
            raise ValueError("Actual enrollment duration/rate differs from the selected metadata")
        target = root / "enrollments" / f"fleurs_{language}.wav"
        target.parent.mkdir(exist_ok=True)
        if target.exists() and target.read_bytes() != blob:
            raise ValueError("Existing enrollment differs; inspect before replacing")
        target.write_bytes(blob)
        enrollments.append(dict(voice_id=f"fleurs_{language}", enrollment_language=language,
            audio_path=target.relative_to(root).as_posix(), audio_sha256=sha256_file(target),
            duration_seconds=duration, source_filename=enrollment[1], source_text=enrollment[2]))
        write_csv(root / f"text_{language}.csv", [dict(sentence_id=f"dev_{language}_001", text=sentence[2])],
                  ["sentence_id", "text"])
        provenance.append(dict(language=language, source=DATASET, revision=DATA_REVISION,
            subset=config, split="validation", original_split_name="dev", license="CC-BY-4.0",
            enrollment_id=enrollment[0], enrollment_filename=enrollment[1], text_id=sentence[0],
            text_filename=sentence[1], human_reference_for_target_speaker="not available",
            speaker_identity_metadata="FLEURS does not identify speakers; three reference recordings, not verified cross-language speaker identities"))
        print(f"{language}: enrollment {duration:.2f}s; one target text", flush=True)
    write_csv(root / "enrollments.csv", enrollments, list(enrollments[0]))
    write_json(root / "dev_sources.json", dict(sources=provenance,
        selection="first 10-20s enrollment; first different 5-20-word text in each pinned dev TSV",
        scope="three enrollment recordings x three target languages = nine outputs; our budget, not a PS quota",
        normalized_reference_scores="unavailable: no matched multilingual real speech from those speakers",
        enrollment_listening_check="pending team audition"))
    print("Prepared:", root)


if __name__ == "__main__":
    main()
