"""Synthetic PCM/Parquet fixtures for software tests, never research evidence."""
import io
import json
from pathlib import Path
import struct
import wave


def pcm_bytes(number=1):
    stream = io.BytesIO()
    with wave.open(stream, "wb") as audio:
        audio.setnchannels(1)
        audio.setsampwidth(2)
        audio.setframerate(16000)
        audio.writeframes(struct.pack("<160h", *[number + i % 10 for i in range(160)]))
    return stream.getvalue()


def make_pool(repo, *, shards=3, per_shard=10, broken=False):
    import pyarrow as pa
    import pyarrow.parquet as pq
    repo = Path(repo)
    config = json.loads((Path(__file__).resolve().parents[2] /
                         "configs/part1_data/source_and_dev.json").read_text(encoding="utf-8"))
    config.update(expected_shards=shards, expected_source_rows=shards * per_shard,
                  dev_count=10, calibration_count=5,
                  dev_targets={"empty_original": 6, "nonempty_original": 2, "restricted_marker": 2})
    source = repo / "cache/snapshots" / config["source_revision"] / "audio/Maithili"
    source.mkdir(parents=True)
    records = []
    for shard in range(shards):
        rows = []
        for row in range(per_shard):
            index = shard * per_shard + row
            text = "" if index % 3 == 0 else ("[inaudible]" if index % 3 == 1 else "हम मैथिली बजैत छी")
            blob = b"RIFFbroken" if broken and index == 0 else pcm_bytes(index + 1)
            item = dict(audio={"bytes": blob, "path": "untrusted-path.wav"}, transcript=text,
                        speakerID=f"speaker_{index:03d}", UtteranceSequenceID=str(index), language="Maithili")
            rows.append(item)
        table = pa.Table.from_pylist(rows)
        pq.write_table(table, source / f"train-{shard:05d}-of-{shards:05d}.parquet")
        records.extend(rows)
    return config, source, records
