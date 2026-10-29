"""FND-02: collect/import small SSH evidence, preserving every original byte.

Standard library only. Source data is read-only; no audio, weights or model runs.
"""
import argparse
import hashlib
import importlib.metadata
import json
import os
from pathlib import Path, PurePosixPath
import subprocess
import sys
from datetime import datetime, timezone
import zipfile


MAX_TOTAL = 32 * 1024 * 1024
MAX_FILE = 16 * 1024 * 1024
TEXT_SUFFIXES = {".json", ".csv", ".txt", ".md", ".yaml", ".yml"}
SOURCE_SUFFIXES = TEXT_SUFFIXES | {".py", ".sh", ".toml", ".ipynb"}
EXCLUDED_DIRS = {"vendor", "__pycache__", ".git", ".cache", "audiofolder",
                 "codec_cache", "encoded_dataset", "model"}
EXPECTED = {
    "Part_1/data/baseline_pipeline_manifest.csv": "271fdc8a630b9fd8b3a90a30622ab00ff51279d68cdee39ce5224909b6629c36",
    "Part_1/precision_review/reviewer_A.csv": "cb41302b349b325eae815a27b07a7dc4d400bd883c9d41fc441da04c2be29302",
    "Part_1/voice_evaluation/tts_review/reviewer_A.csv": "fa6be83264047a3cb685592f129c667a0e7cdabc9abe9e19d2a2e9b1fd07b7bb",
    "Part_4/predictions.csv": "bc5bcacbcc21395728c6495342f93e4a9a71882041ed289a2b02fb299d35f065",
    "Part_4/review/ratings_hi.csv": "a73c590445196670c3e7467358c26f67917b97438c48da3b05ce338dd9601bf7",
    "Part_4/review/ratings_ta.csv": "bf6223754f05e77f31acc515dd6973a75054dd81c28d2532c7d40214710fee9d",
}


def digest(data):
    return hashlib.sha256(data).hexdigest()


def json_bytes(value):
    return (json.dumps(value, indent=2, ensure_ascii=True) + "\n").encode("utf-8")


def collect(repo, archive):
    repo, archive = Path(repo).resolve(), Path(archive).resolve()
    if not repo.is_dir():
        raise ValueError("Repository does not exist")
    if archive.is_relative_to(repo / "baselines"):
        raise ValueError("Never write inside baselines/")
    if archive.exists():
        raise FileExistsError("Preserving existing archive; choose a new name")
    # Prefer original SSH runtime artifacts; a pull may have added the new layout.
    original = repo / "artifacts"
    migrated = repo / "baselines/week1/reproduction/artifacts"
    artifacts = original if original.is_dir() else migrated
    source = repo / "notebooks"
    if not source.is_dir() or not any(source.glob("*.py")):
        source = repo / "baselines/week1/reproduction/notebooks"
    files, skipped, missing = {}, [], []

    def add(path, target):
        if path.is_symlink():
            skipped.append({"source": str(path.relative_to(repo)), "reason": "symlink"})
            return
        if not path.is_file():
            missing.append(str(path.relative_to(repo)))
            return
        if not path.resolve().is_relative_to(repo):
            raise ValueError("Source escapes repository")
        size = path.stat().st_size
        if size > MAX_FILE:
            skipped.append({"source": str(path.relative_to(repo)), "bytes": size,
                            "reason": "larger than 16 MiB; not transferred"})
            return
        files[target] = (path, path.relative_to(repo).as_posix())

    def tree(folder, target, recursive=True, suffixes=TEXT_SUFFIXES):
        if not folder.is_dir():
            missing.append(str(folder.relative_to(repo)))
            return
        if recursive:
            paths = []
            for parent, directories, filenames in os.walk(folder):
                directories[:] = sorted(d for d in directories if d not in EXCLUDED_DIRS
                                         and not d.startswith((".venv", "checkpoint-")))
                paths.extend(Path(parent) / name for name in sorted(filenames))
        else:
            paths = sorted(folder.iterdir())
        for path in paths:
            if not path.is_file():
                continue
            rel = path.relative_to(folder)
            if any(p in EXCLUDED_DIRS or p.startswith((".venv", "checkpoint-")) for p in rel.parts[:-1]):
                continue
            if path.name.startswith(".env") or path.suffix.lower() not in suffixes:
                continue
            add(path, (PurePosixPath(target) / rel.as_posix()).as_posix())

    base = artifacts / "part1_maithili_full"
    tree(base, "Part_1/data", recursive=False)
    tree(base / "dev_review", "Part_1/precision_review")
    add(base / "baseline_pipeline_manifest.csv", "Part_1/data/baseline_pipeline_manifest.csv")
    run = artifacts / "baseline_tts_3060_minimal_v4"
    tree(run, "Part_1/training", recursive=False)
    add(run / "training_completed.json", "Part_1/training/training_completed.json")
    for name in ("config.json", "generation_config.json", "preprocessor_config.json",
                 "tokenizer_config.json", "special_tokens_map.json", "trainer_state.json"):
        if (run / "model" / name).is_file():
            add(run / "model" / name, "Part_1/training/model_config/" + name)
    tree(run / "evaluations/week1_dev5_v2", "Part_1/voice_evaluation")
    add(artifacts / "maithili_dev_5.csv", "Part_1/dev_sentences.csv")
    tree(artifacts / "part2_week1_pretrained", "Part_2")
    tree(artifacts / "part4_week1", "Part_4")
    tree(source, "Source/notebooks", suffixes=SOURCE_SUFFIXES)

    runtime = {"python": sys.version, "packages": sorted({
        (d.metadata.get("Name") or "unknown") + "==" + d.version
        for d in importlib.metadata.distributions()}), "git": {}, "vendors": {}}
    def git_info(folder):
        result = {}
        for key, command in (("commit", ["rev-parse", "HEAD"]),
                             ("status", ["status", "--short"])):
            try:
                p = subprocess.run(["git", "-C", str(folder), *command],
                                   capture_output=True, text=True, timeout=20)
                result[key] = p.stdout.strip() if p.returncode == 0 else "unavailable"
            except (OSError, subprocess.TimeoutExpired):
                result[key] = "unavailable"
        return result
    runtime["git"] = git_info(repo)
    for vendor in ("parler-tts", "seed-vc", "speechmos"):
        folder = source / "vendor" / vendor
        if folder.is_dir():
            runtime["vendors"][vendor] = git_info(folder)
    generated = {"Source/runtime.json": json_bytes(runtime)}
    total = sum(path.stat().st_size for path, _ in files.values()) + sum(map(len, generated.values()))
    if total > MAX_TOTAL:
        raise ValueError(f"Selected metadata is {total / 1048576:.2f} MiB, above 32 MiB. No ZIP written.")
    archive.parent.mkdir(parents=True, exist_ok=True)
    entries = []
    with zipfile.ZipFile(archive, "x", zipfile.ZIP_DEFLATED) as bundle:
        for target, (path, origin) in sorted(files.items()):
            data = path.read_bytes()
            bundle.writestr(target, data)
            entries.append({"path": target, "source": origin, "bytes": len(data), "sha256": digest(data)})
        for target, data in generated.items():
            bundle.writestr(target, data)
            entries.append({"path": target, "source": "generated runtime inventory", "bytes": len(data), "sha256": digest(data)})
        if sum(x["bytes"] for x in entries) > MAX_TOTAL:
            raise ValueError("Sources grew while exporting; discard this incomplete ZIP")
        bundle.writestr("inventory.json", json_bytes({"format": "rime-small-metadata-v1",
            "created_utc": datetime.now(timezone.utc).isoformat(), "files": entries,
            "missing": sorted(set(missing)), "skipped": skipped,
            "excluded": "Audio, model weights, caches, virtual environments and bulk encoded data"}))
    print(json.dumps({"archive": str(archive), "zip_MiB": round(archive.stat().st_size / 1048576, 3),
                      "files": len(entries), "missing": sorted(set(missing)), "skipped": skipped}, indent=2))


def checked_members(bundle):
    infos = bundle.infolist()
    names = [x.filename for x in infos]
    if len(infos) > 1000 or len(names) != len(set(n.casefold() for n in names)):
        raise ValueError("Too many files or duplicate/case-colliding archive paths")
    for name in names:
        if (name.startswith("/") or "\\" in name or ":" in name
                or any(x in ("", ".", "..") for x in name.split("/"))):
            raise ValueError("Unsafe ZIP path")
        if name != "inventory.json" and name.split("/")[0] not in {"Part_1", "Part_2", "Part_4", "Source"}:
            raise ValueError("Unexpected archive folder")
    if any(x.file_size > MAX_FILE for x in infos) or sum(x.file_size for x in infos) > MAX_TOTAL + MAX_FILE:
        raise ValueError("Archive exceeds metadata size limits")
    inventory = json.loads(bundle.read("inventory.json"))
    if inventory.get("format") != "rime-small-metadata-v1":
        raise ValueError("Unexpected evidence format")
    rows = inventory["files"]
    if sum(row["bytes"] for row in rows) > MAX_TOTAL:
        raise ValueError("Inventory payload exceeds 32 MiB")
    if len(rows) != len({r["path"] for r in rows}) or set(names) != {r["path"] for r in rows} | {"inventory.json"}:
        raise ValueError("Archive and inventory differ")
    for row in rows:
        data = bundle.read(row["path"])
        if len(data) != row["bytes"] or digest(data) != row["sha256"]:
            raise ValueError("Evidence hash mismatch: " + row["path"])
    return inventory


def import_archive(archive, output, repo):
    repo, archive, output = Path(repo).resolve(), Path(archive).resolve(), Path(output).resolve()
    allowed_roots = (repo / "evaluation/dev", repo / "baselines/week1/recovered_from_ssh")
    if not any(output != allowed and output.is_relative_to(allowed) for allowed in allowed_roots):
        raise ValueError("Use a NEW folder beneath evaluation/dev or baselines/week1/recovered_from_ssh")
    if output.exists():
        raise FileExistsError("Preserving existing import; choose a new directory")
    report_path = repo / "evaluation/dev/ssh_import_reports" / (output.name + ".json")
    if report_path.exists():
        raise FileExistsError("Preserving existing import report; choose a new import name")
    with zipfile.ZipFile(archive) as bundle:
        inventory = checked_members(bundle)
        checks = {}
        actual = {r["path"]: r["sha256"] for r in inventory["files"]}
        for path, expected in EXPECTED.items():
            checks[path] = "missing" if path not in actual else ("matches" if actual[path] == expected else "DIFFERS")
        output.mkdir(parents=True)
        for name in bundle.namelist():
            target = output / name
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_bytes(bundle.read(name))
    report = {"files_verified": len(inventory["files"]), "known_baseline_hash_checks": checks,
              "missing": inventory["missing"], "skipped": inventory["skipped"],
              "note": "Received originals preserved. DIFFERS may mean another run; do not replace frozen baselines.",
              "archive_sha256": digest(archive.read_bytes()), "output": str(output),
              "report": str(report_path)}
    # Only byte-identical transferred members go into the evidence destination.
    # Locally generated verification belongs outside the protected baseline tree.
    report_path.parent.mkdir(parents=True, exist_ok=True)
    with report_path.open("xb") as stream:
        stream.write(json_bytes(report))
    print(json.dumps({"evidence_ready": str(output), **report}, indent=2))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    c = commands.add_parser("collect")
    c.add_argument("--repo", required=True)
    c.add_argument("--archive", required=True)
    i = commands.add_parser("import")
    i.add_argument("--repo", help="Local repository root; defaults to current working directory")
    i.add_argument("--archive", required=True)
    i.add_argument("--output", required=True)
    args = parser.parse_args()
    if args.command == "collect":
        collect(args.repo, args.archive)
    else:
        import_archive(args.archive, args.output, args.repo or Path.cwd())


if __name__ == "__main__":
    main()
