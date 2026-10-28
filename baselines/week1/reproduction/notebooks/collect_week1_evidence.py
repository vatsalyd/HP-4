"""Collect Week-1 evidence on SSH using only Python's standard library.

No model weights, training audio pool, cache, credentials or dependency installs.
Preserves original CSV/JSON/WAV bytes. Missing files are explicitly inventoried.
"""
import argparse
import csv
import hashlib
import json
import shutil
import zipfile
from pathlib import Path


def digest(path):
    h = hashlib.sha256()
    with path.open('rb') as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b''):
            h.update(block)
    return h.hexdigest()


def verify_archive(archive):
    """Verify every exported byte before importing anything into the handoff."""
    with zipfile.ZipFile(archive) as bundle:
        names = bundle.namelist()
        if len(names) != len(set(names)):
            raise ValueError('Duplicate archive paths')
        for name in names:
            parts = name.split('/')
            if name.startswith('/') or any(part in ('', '.', '..') for part in parts) or '\\' in name or ':' in name:
                raise ValueError(f'Unsafe archive path: {name}')
        inventory = json.loads(bundle.read('remote_evidence_inventory.json'))
        files = inventory['files']
        expected = {item['path'] for item in files}
        if len(expected) != len(files) or set(names) != expected | {'remote_evidence_inventory.json'}:
            raise ValueError('Archive contents differ from inventory')
        for item in files:
            with bundle.open(item['path']) as stream:
                h, count = hashlib.sha256(), 0
                for block in iter(lambda: stream.read(1024 * 1024), b''):
                    h.update(block)
                    count += len(block)
            if count != item['bytes'] or h.hexdigest() != item['sha256']:
                raise ValueError(f"Evidence hash mismatch: {item['path']}")
    print(json.dumps(dict(verified_files=len(files), archive_sha256=digest(archive),
                          missing=inventory['missing']), indent=2))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--repo', default='/home/iitm150/HP-4')
    parser.add_argument('--output', default='artifacts/week1_baseline_evidence')
    parser.add_argument('--verify', type=Path, help='Check a downloaded ZIP; do not collect or change any files')
    args = parser.parse_args()
    if args.verify:
        verify_archive(args.verify)
        return
    repo = Path(args.repo).resolve()
    out = (repo / args.output).resolve()
    if not repo.is_dir() or not out.is_relative_to(repo / 'artifacts') or out == repo / 'artifacts':
        raise ValueError('Export must be a new subdirectory of the repository artifacts folder')
    archive = out.with_suffix('.zip')
    if archive.exists():
        raise FileExistsError(f'Preserving existing archive: {archive}; choose a new --output')
    if out.exists():
        raise FileExistsError(f'Preserving existing export: {out}; choose a new --output')
    out.mkdir(parents=True)
    missing, copied = [], []

    def copy(source, relative, required=True):
        if not source.resolve().is_relative_to(repo):
            raise ValueError(f'Source path escapes the repository: {source}')
        if not source.is_file():
            if required:
                missing.append(str(source.relative_to(repo)))
            return
        target = out / relative
        if not target.resolve().is_relative_to(out):
            raise ValueError('Export path escapes its directory')
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(source, target)
        copied.append(dict(path=target.relative_to(out).as_posix(), bytes=target.stat().st_size,
                           sha256=digest(target), source=source.relative_to(repo).as_posix()))

    def tree(source, relative):
        if not source.is_dir():
            missing.append(source.relative_to(repo).as_posix())
            return
        for path in sorted(source.rglob('*')):
            if path.is_file() and path.suffix.lower() in {'.json', '.csv', '.wav', '.txt', '.md'}:
                copy(path, Path(relative) / path.relative_to(source))

    print('Collecting Part 1 manifest, review and voice evidence...', flush=True)
    base = repo / 'artifacts/part1_maithili_full'
    for name in ('baseline_pipeline_manifest.csv', 'source.json', 'baseline_dev_results.csv', 'baseline_dev_report.md'):
        copy(base / name, 'Part_1/precision/' + name)
    # Root JSONs include summary/results receipts; never copy the training audio pool.
    for path in sorted(base.glob('*.json')):
        if path.name != 'source.json':
            copy(path, 'Part_1/precision/' + path.name)
    tree(base / 'dev_review', 'Part_1/precision/dev_review')
    review = base / 'dev_review/reviewer_A.csv'
    if review.is_file():
        with review.open(encoding='utf-8-sig', newline='') as stream:
            for row in csv.DictReader(stream):
                audio = (base / row['audio_path']).resolve()
                if not audio.is_relative_to(base):
                    raise ValueError('Precision audio path escapes the source directory')
                copy(audio, Path('Part_1/precision') / audio.relative_to(base))

    run = repo / 'artifacts/baseline_tts_3060_minimal_v4'
    for path in sorted(run.glob('*')):
        if path.is_file() and path.suffix.lower() in {'.json', '.txt', '.md', '.csv'}:
            copy(path, 'Part_1/voice/training_metadata/' + path.name)
    copy(run / 'training_completed.json', 'Part_1/voice/training_metadata/training_completed.json')
    for name in ('config.json', 'generation_config.json', 'trainer_state.json'):
        copy(run / 'model' / name, 'Part_1/voice/training_metadata/model/' + name, required=False)
    tree(run / 'evaluations/week1_dev5_v2', 'Part_1/voice/evaluation')
    copy(repo / 'artifacts/maithili_dev_5.csv', 'Part_1/voice/maithili_dev_5.csv')

    print('Collecting Part 2 per-item scores, data and listening evidence...', flush=True)
    p2 = repo / 'artifacts/part2_week1_pretrained'
    for path in sorted(p2.glob('*')):
        if path.is_file() and path.suffix.lower() in {'.json', '.csv', '.yml', '.yaml'}:
            copy(path, 'Part_2/' + path.name)
    for folder in ('enrollments', 'converted', 'tts', 'listening', 'whisper_hi', 'whisper_ta', 'whisper_en'):
        tree(p2 / folder, 'Part_2/' + folder)
    for name in ('samples_all.csv', 'wavlm_items.csv', 'wavlm_dev_results.json', 'part2_listening_results.json'):
        if not (p2 / name).is_file():
            missing.append('artifacts/part2_week1_pretrained/' + name)

    print('Collecting Part 4 predictions, evaluator protocol and ratings...', flush=True)
    p4 = repo / 'artifacts/part4_week1'
    tree(p4, 'Part_4')
    for name in ('manifest.csv', 'predictions.csv', 'part4_dev_results.json', 'evaluator_protocol.json'):
        if not (p4 / name).is_file():
            missing.append('artifacts/part4_week1/' + name)

    unique = {r['path']: r for r in copied}
    manifest = dict(team_id='IIT_9984', files=list(unique.values()), missing=sorted(set(missing)),
                    part3='Deferred; no outputs or scores exist. Do not create substitute evidence.')
    (out / 'remote_evidence_inventory.json').write_text(json.dumps(manifest, indent=2)+'\n', encoding='utf-8')
    print('Packing ZIP (model weights and full training audio are excluded)...', flush=True)
    with zipfile.ZipFile(archive, 'w', zipfile.ZIP_DEFLATED) as bundle:
        for path in sorted(out.rglob('*')):
            if path.is_file():
                bundle.write(path, path.relative_to(out).as_posix())
    print(json.dumps(dict(files=len(unique), missing=manifest['missing'], archive=str(archive),
                          archive_bytes=archive.stat().st_size,
                          archive_sha256=digest(archive)), indent=2))


if __name__ == '__main__':
    main()
