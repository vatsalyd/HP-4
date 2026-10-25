"""Sequential, cached downloads and bounded-memory local Parquet reads.

Avoids datasets/HfFileSystem resolving metadata for every remote shard in parallel.
"""
from __future__ import annotations

import errno
import re
import time
from pathlib import Path

from rime_dev import VAANI_REPO, VAANI_REVISION, VAANI_PREFIX

SOURCE_COLUMNS = ("audio", "transcript", "speakerID", "UtteranceSequenceID", "language")


def transient_network_error(exc):
    seen = set()
    while exc is not None and id(exc) not in seen:
        seen.add(id(exc))
        response = getattr(exc, "response", None)
        status = getattr(response, "status_code", None)
        if status is not None:
            return status == 429 or 500 <= status < 600
        if isinstance(exc, (ConnectionError, TimeoutError)):
            return True
        if isinstance(exc, OSError) and exc.errno in {
            errno.ECONNRESET, errno.ECONNABORTED, errno.ECONNREFUSED,
            errno.ETIMEDOUT, errno.EPIPE, errno.ENETUNREACH, errno.EHOSTUNREACH,
        }:
            return True
        if type(exc).__module__.startswith(("requests", "urllib3")):
            if type(exc).__name__ in {
                "ConnectionError", "ConnectTimeout", "ReadTimeout", "Timeout",
                "ProtocolError", "ChunkedEncodingError", "IncompleteRead",
            }:
                return True
        exc = exc.__cause__ or exc.__context__
    return False


def retry_network_call(operation, *, label, attempts=5):
    if attempts < 1:
        raise ValueError("attempts must be positive")
    for attempt in range(1, attempts + 1):
        try:
            return operation()
        except Exception as exc:
            if not transient_network_error(exc):
                raise  # Authentication, permission, missing-file and data errors need inspection.
            if attempt == attempts:
                raise RuntimeError(
                    f"{label}: network request failed after {attempts} attempts. "
                    "Cached shards are preserved. Check the server's outbound network/proxy "
                    "and rerun the same command; no clips were silently skipped."
                ) from exc
            delay = min(2 ** attempt, 30)
            # Avoid printing exception text, which can include private signed download URLs.
            print(f"{label}: {type(exc).__name__}; retry {attempt + 1}/{attempts} in {delay}s", flush=True)
            time.sleep(delay)


def validate_shard_list(files):
    files = list(files)
    pattern = re.compile(re.escape(VAANI_PREFIX) + r"train-(\d{5})-of-(\d{5})\.parquet$")
    matches = [pattern.fullmatch(name) for name in files]
    if not files or files != sorted(files) or not all(matches):
        raise ValueError("Expected the complete sorted pinned Maithili Parquet shard list")
    totals = {int(match[2]) for match in matches}
    if len(totals) != 1 or totals != {len(files)} or [int(m[1]) for m in matches] != list(range(len(files))):
        raise ValueError("Missing, duplicated or inconsistent source shard; refusing a partial baseline")
    return files


def download_shard(filename, token, *, attempts=5, fetch=None, cache_miss_errors=None):
    if fetch is None:
        from huggingface_hub import hf_hub_download
        from huggingface_hub.utils import LocalEntryNotFoundError
        fetch = hf_hub_download
        cache_miss_errors = (LocalEntryNotFoundError,)
    cache_miss_errors = cache_miss_errors or (FileNotFoundError,)
    kwargs = dict(repo_id=VAANI_REPO, repo_type="dataset", revision=VAANI_REVISION,
                  filename=filename, token=token)
    try:
        # An exact-revision cache hit must not perform an HTTP metadata request.
        return Path(fetch(**kwargs, local_files_only=True))
    except cache_miss_errors:
        pass
    return Path(retry_network_call(
        lambda: fetch(**kwargs, etag_timeout=60),
        label=f"Download {filename}", attempts=attempts,
    ))


def read_local_shard(path):
    import pyarrow.parquet as pq
    parquet = pq.ParquetFile(str(path))
    try:
        missing = set(SOURCE_COLUMNS) - set(parquet.schema_arrow.names)
        if missing:
            raise ValueError(f"Local shard schema is missing {sorted(missing)}: {path}")
        # Audio stays as original bytes. No decoding, casting, resampling or re-encoding.
        for batch in parquet.iter_batches(batch_size=16, columns=list(SOURCE_COLUMNS), use_threads=False):
            yield from batch.to_pylist()
    finally:
        parquet.close()


def iter_source_records(files, token, *, attempts=5, download=None, read_records=None):
    files = validate_shard_list(files)
    download = download or download_shard
    read_records = read_records or read_local_shard
    for i, filename in enumerate(files, 1):
        print(f"Source shard {i}/{len(files)}: {filename}", flush=True)
        local = download(filename, token, attempts=attempts)
        yield from read_records(local)
