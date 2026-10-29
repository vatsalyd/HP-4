"""Small, dependency-free artifact helpers for the active workspace."""
from contextlib import contextmanager
import csv
import hashlib
import json
import os
from pathlib import Path
import tempfile


def sha256_file(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def json_hash(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, ensure_ascii=False,
                                    allow_nan=False).encode("utf-8")).hexdigest()


def active_path(repo, relative, allowed_parent):
    """Reject absolute paths, traversal and symlinks escaping the allowed tree."""
    repo = Path(repo).resolve()
    relative = Path(relative)
    if relative.is_absolute() or ".." in relative.parts:
        raise ValueError("Output must be a relative active-workspace path")
    target = (repo / relative).resolve()
    allowed = (repo / allowed_parent).resolve()
    protected = Path(__file__).resolve().parents[3] / "baselines"
    if (not allowed.is_relative_to(repo) or allowed == repo
            or target == allowed or not target.is_relative_to(allowed)
            or target.is_relative_to((repo / "baselines").resolve())
            or target.is_relative_to(protected.resolve())):
        raise ValueError(f"Output must be a child of {allowed_parent}")
    return target


@contextmanager
def atomic_stream(path, *, binary=False):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, temporary = tempfile.mkstemp(prefix=f".{path.name}.", suffix=".partial", dir=path.parent)
    try:
        kwargs = {} if binary else {"encoding": "utf-8", "newline": ""}
        with os.fdopen(fd, "wb" if binary else "w", **kwargs) as stream:
            yield stream
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(temporary, path)
    finally:
        Path(temporary).unlink(missing_ok=True)


def write_json(path, value):
    with atomic_stream(path) as stream:
        json.dump(value, stream, ensure_ascii=False, indent=2, allow_nan=False)
        stream.write("\n")


def write_csv(path, rows, columns):
    with atomic_stream(path) as stream:
        writer = csv.DictWriter(stream, fieldnames=columns, lineterminator="\n", extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)


def preserve_bytes(path, blob, expected_hash=None):
    """Reuse identical files. Never silently replace a conflicting artifact."""
    path = Path(path)
    digest = expected_hash or hashlib.sha256(blob).hexdigest()
    if path.exists():
        if sha256_file(path) != digest:
            raise ValueError(f"Existing file hash differs: {path}; preserve it and investigate")
        return
    with atomic_stream(path, binary=True) as stream:
        stream.write(blob)


@contextmanager
def single_writer(directory):
    """OS-released advisory lock: no stale PID-file deletion after a crash."""
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    with (directory / ".writer.lock").open("a+b") as stream:
        if stream.tell() == 0:
            stream.write(b"0")
            stream.flush()
        stream.seek(0)
        try:
            if os.name == "nt":
                import msvcrt
                msvcrt.locking(stream.fileno(), msvcrt.LK_NBLCK, 1)
            else:
                import fcntl
                fcntl.flock(stream, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except OSError as exc:
            raise RuntimeError("Another writer owns this workspace; do not start a second job") from exc
        try:
            yield
        finally:
            stream.seek(0)
            if os.name == "nt":
                import msvcrt
                msvcrt.locking(stream.fileno(), msvcrt.LK_UNLCK, 1)
            else:
                import fcntl
                fcntl.flock(stream, fcntl.LOCK_UN)
