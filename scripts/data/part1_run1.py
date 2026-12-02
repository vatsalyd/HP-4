#!/usr/bin/env python3
"""Part 1, Run 1 launcher (final): resample -> pyannote VAD -> IndicConformer RNN-T -> parsing -> RESPIN scores.

Per chunk:  items -> vad -> asr -> [purge segment WAVs] -> export (parsing) -> respin (scores, recorded only)
- The team's code (scripts/data/part1_batch.py, src/rime/...) is NOT changed. DFN is switched off in the
  chunk configs ("dfn": {"enabled": false}); the old calibration KenLM ("lm" stage) is not run.
- Each chunk is its own run folder (own lock); chunks run in parallel, strictly --gpus x --per-gpu workers.
- Disk guard on the repo filesystem: below --low-gib (2) it purges only disposable files, then stops starting
  new steps; below --critical-gib (1) it pauses running steps (SIGSTOP) and resumes (SIGCONT) when space is back.
  Never deleted: raw audio, manifests, results (CSV/JSON/ledgers), models, environments, Vaani shards.
- Saved continuously: team stages journal every row; launcher status after every step; partial merge every
  --merge-every finished chunks; final merge at the end. Rerunning the same command resumes.

  python3 scripts/data/part1_run1.py fetch-respin
  python3 scripts/data/part1_run1.py prepare --tag devtest_run1_calib_v1 --source calibration --chunks 4
  python3 scripts/data/part1_run1.py prepare --tag run1_pool_v1 --source pool --chunks 64
  python3 scripts/data/part1_run1.py run    --tag <tag>          (default: GPUs 0,1 x 2 = 4 workers)
  python3 scripts/data/part1_run1.py status --tag <tag>
  python3 scripts/data/part1_run1.py merge  --tag <tag> [--lid-alphas 0.6,0.7,0.8,0.85]
  python3 scripts/data/part1_run1.py report               (time, GPU/CPU hours, peaks for every run)
Logged per run folder: steps.csv (every step: start/end, wall, GPU and CPU seconds, peak RAM, exit, free disk),
resources.csv (every minute: per-GPU load/memory/power, CPU load, RAM, free disk), disk_events.jsonl,
launcher_status.json, logs/<tag>/<chunk>.<stage>.log, and the team compute ledgers.
Python 3.9+ standard library only.
"""
import argparse
import csv
import datetime
import gzip
import hashlib
import json
import os
from pathlib import Path
import platform
import queue
import shutil
import signal
import subprocess
import sys
import threading
import time
import urllib.request

REPO = Path(__file__).resolve().parents[2]
BASE_CONFIG = "configs/part1_data/batch_baseline10k_v1.json"
BASELINE_MANIFEST = "artifacts/part1_maithili_full/baseline_pipeline_manifest.csv"
RESPIN_DIR = REPO / ".cache/models/respin_kenlm"
RESPIN = (("mai", "RESPIN/Language_Model_Maithili", "kenlm_models/mt.bin"),
          ("hin", "RESPIN/Language_Model_Hindi", "kenlm_models/hi.bin"))
STAGES = ("items", "vad", "asr", "export", "respin")
VENV_OF = dict(items="p1-asr", vad="p1-vad", asr="p1-asr", export="p1-asr", respin="p1-asr")
DFN_DECISION = "DFN removed from Run 1 by team decision (2026-11-08); VAD reads the original audio."
UNFINISHED = ("pending_dfn", "pending_vad", "pending_asr", "stale_vad", "stale_asr")  # pending_lm is expected
GIB = 2 ** 30
GPU_STAGES = ("vad", "asr")
STEP_COLUMNS = ["tag", "chunk", "stage", "attempt", "gpu", "start_utc", "end_utc", "wall_seconds", "gpu_seconds",
                "cpu_seconds", "max_rss_mib", "exit", "clips", "free_gib_before", "free_gib_after"]
RESOURCE_COLUMNS = ["utc", "gpu", "gpu_util_pct", "gpu_mem_used_mib", "gpu_power_w", "load_1min", "ram_used_gib",
                    "ram_available_gib", "disk_free_gib", "active_steps"]
# Language-score thresholds. One column per threshold A:  kenlm_keep_A = "keep" if lid_score >= A, else "drop".
# (lid_score < A -> drop; lid_score >= A -> keep; clips without a score -> drop.) Override with --lid-alphas.
LID_ALPHAS = (0.6, 0.7, 0.8, 0.85)


def keep_column(alpha):
    return f"kenlm_keep_{alpha:g}"
csv.field_size_limit(2**31 - 1)


def now():
    return datetime.datetime.now(datetime.timezone.utc).isoformat(timespec="seconds")


def sha256_file(path):
    digest = hashlib.sha256()
    with open(path, "rb") as stream:
        for block in iter(lambda: stream.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def read_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8-sig"))


def write_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name("." + path.name + ".partial")
    with open(tmp, "w", encoding="utf-8") as stream:
        stream.write(json.dumps(value, ensure_ascii=False, indent=2) + "\n")
        stream.flush()
        os.fsync(stream.fileno())
    os.replace(tmp, path)


def read_csv(path):
    with open(path, encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream))


def write_csv(path, rows, columns):
    path = Path(path)
    tmp = path.with_name("." + path.name + ".partial")
    with open(tmp, "w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=columns, lineterminator="\n", extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)
        stream.flush()
        os.fsync(stream.fileno())
    os.replace(tmp, path)


def free_gib():
    return shutil.disk_usage(REPO).free / GIB


def tag_dir(tag):
    return REPO / "runs/part1_data" / tag


# --------------------------------------------------------------------------------------------- fetch-respin
def cmd_fetch_respin(args):
    """Download the RESPIN KenLMs at their current commit once; afterwards only verify the recorded hashes."""
    RESPIN_DIR.mkdir(parents=True, exist_ok=True)
    record_path = RESPIN_DIR / "provenance.json"
    record = read_json(record_path) if record_path.exists() else {}
    for lang, repo, fname in RESPIN:
        target = RESPIN_DIR / f"{lang}.bin"
        if lang in record and target.exists():
            ok = sha256_file(target) == record[lang]["sha256"]
            print(f"{lang}: present, sha256 {'verified' if ok else 'MISMATCH'}")
            if not ok:
                sys.exit("STOP: model file changed after its provenance record; preserve it and investigate")
            continue
        meta = json.load(urllib.request.urlopen(f"https://huggingface.co/api/models/{repo}", timeout=60))
        url = f"https://huggingface.co/{repo}/resolve/{meta['sha']}/{fname}"
        print("downloading", url, flush=True)
        tmp = target.with_name(target.name + ".partial")
        urllib.request.urlretrieve(url, tmp)
        os.replace(tmp, target)
        record[lang] = dict(repo=repo, revision=meta["sha"], file=fname, created=meta.get("createdAt"),
                            license=(meta.get("cardData") or {}).get("license"), sha256=sha256_file(target),
                            bytes=target.stat().st_size, retrieved_utc=now())
        write_json(record_path, record)
        print(lang, record[lang])
    print("RESPIN models ready:", record_path.relative_to(REPO))


# --------------------------------------------------------------------------------------------- prepare
def source_hashes(args, base):
    denoising = read_json(REPO / base["denoising_config"])
    if args.source == "calibration":
        clips = REPO / denoising["dev_dir"] / "calibration" / "clips.csv"
        return clips, sorted({r["audio_sha256"] for r in read_csv(clips)})
    if args.source == "baseline":
        manifest = REPO / args.manifest
        return manifest, sorted({r["audio_sha256"] for r in read_csv(manifest) if r.get("audio_sha256")})
    manifests = REPO / denoising["manifest_dir"]
    inventory = manifests / "source_inventory.csv"
    reserved = {r["audio_sha256"] for r in read_csv(manifests / denoising["reservation_ledger"])}
    usable = {r["audio_sha256"] for r in read_csv(inventory)
              if r.get("audio_sha256") and r.get("extraction_status") == "complete"
              and r.get("audio_status") == "validated_pcm_wav"}
    print(f"pool: {len(usable)} unique validated audio hashes, {len(usable & reserved)} dev-reserved excluded")
    return inventory, sorted(usable - reserved)


def cmd_prepare(args):
    if args.source == "calibration" and "devtest" not in args.tag:
        sys.exit("STOP: calibration runs must have 'devtest' in --tag (development audio, never training data)")
    if args.source != "calibration" and "devtest" in args.tag:
        sys.exit("STOP: 'devtest' tags are only for the calibration source")
    base = read_json(REPO / args.base_config)
    source_file, hashes = source_hashes(args, base)
    if not hashes:
        sys.exit("STOP: empty clip list")
    n = max(1, min(args.chunks, len(hashes)))
    cfg_dir = REPO / "configs/part1_data/chunks" / args.tag
    chunks = []
    for i in range(n):
        name = f"chunk_{i:03d}"
        manifest = cfg_dir / f"{name}.manifest.csv"
        text = "audio_sha256\n" + "".join(h + "\n" for h in hashes[i::n])
        if manifest.exists() and manifest.read_text(encoding="utf-8") != text:
            sys.exit(f"STOP: {manifest} exists with different clips; use a new --tag")
        manifest.parent.mkdir(parents=True, exist_ok=True)
        manifest.write_text(text, encoding="utf-8")
        config = json.loads(json.dumps(base))
        config["selection"] = dict(base["selection"], manifest_sha256=sha256_file(manifest))
        config["dfn"] = dict(enabled=False, decision=DFN_DECISION)
        config["run_dir"] = f"runs/part1_data/{args.tag}/{name}"
        config["output_dir"] = f"data/processed/{args.tag}/{name}"
        cfg = cfg_dir / f"{name}.json"
        if cfg.exists() and read_json(cfg) != config:
            sys.exit(f"STOP: {cfg} exists with different settings; use a new --tag")
        write_json(cfg, config)
        chunks.append(dict(name=name, clips=len(hashes[i::n]), manifest=str(manifest.relative_to(REPO)),
                           manifest_sha256=config["selection"]["manifest_sha256"], config=str(cfg.relative_to(REPO)),
                           config_sha256=sha256_file(cfg), run_dir=config["run_dir"], output_dir=config["output_dir"]))
    plan = dict(tag=args.tag, source=args.source, source_file=str(source_file.relative_to(REPO)),
                source_file_sha256=sha256_file(source_file), unique_clips=len(hashes), base_config=args.base_config,
                base_config_sha256=sha256_file(REPO / args.base_config), dfn="disabled", old_kenlm="not run",
                stages=list(STAGES), items_entry=("scripts/data/part1_batch_devtest.py" if args.source == "calibration"
                                                  else "scripts/data/part1_batch.py"),
                launcher_sha256=sha256_file(Path(__file__)),
                respin_scorer_sha256=sha256_file(REPO / "scripts/data/part1_respin_scores.py"), chunks=chunks)
    path = tag_dir(args.tag) / "plan.json"
    if path.exists():
        old = read_json(path)
        old.pop("created_utc", None)
        if old != plan:
            sys.exit(f"STOP: {path} exists with a different plan; use a new --tag")
        print("Plan already prepared (identical):", path.relative_to(REPO))
        return
    write_json(path, dict(plan, created_utc=now()))
    print(f"Prepared {n} chunks, {len(hashes)} unique clips -> {path.relative_to(REPO)}")
    sizes = sorted({c["clips"] for c in chunks})
    print(f"  clips per chunk: {sizes[0]}-{sizes[-1]}")


# --------------------------------------------------------------------------------------------- chunk state and purges
def chunk_state(chunk):
    run = REPO / chunk["run_dir"]
    if (run / "respin_scores.json").exists():
        return "done"
    if (run / "summary.json").exists():
        outcomes = read_json(run / "summary.json").get("outcome_counts", {})
        return "incomplete" if any(k in UNFINISHED for k in outcomes) else "exported"
    return "started" if (run / "items.csv").exists() else "new"


def purge_segments(chunk):
    """Delete VAD segment WAVs whose ASR row is complete (ASR never needs them again). Failed rows keep theirs."""
    run, files, size = REPO / chunk["run_dir"], 0, 0
    if not (run / "asr.csv").exists():
        return 0, 0
    for row in read_csv(run / "asr.csv"):
        if row.get("status") != "complete" or not row.get("input_path"):
            continue
        path = REPO / row["input_path"]
        if path.is_file():
            size += path.stat().st_size
            path.unlink()
            files += 1
    if files:
        log = run / "purge.json"
        history = read_json(log) if log.exists() else []
        write_json(log, history + [dict(utc=now(), segment_wavs_deleted=files, bytes=size,
                                        note="segment SHA-256 stay in vad.csv/asr.csv")])
    return files, size


def gzip_file(path):
    gz = path.with_name(path.name + ".gz")
    with open(path, "rb") as src, gzip.open(gz, "wb") as dst:
        shutil.copyfileobj(src, dst)
    path.unlink()


# --------------------------------------------------------------------------------------------- launcher
class Launcher:
    def __init__(self, args, plan):
        self.args, self.plan, self.tag = args, plan, plan["tag"]
        self.logs = REPO / "logs" / self.tag
        self.logs.mkdir(parents=True, exist_ok=True)
        self.lock = threading.RLock()
        self.children = {}
        self.gate = threading.Event()
        self.gate.set()
        self.paused = False
        self.stop = threading.Event()
        self.done_since_merge = 0
        self.status_path = tag_dir(self.tag) / "launcher_status.json"
        self.events_path = tag_dir(self.tag) / "disk_events.jsonl"
        self.status = read_json(self.status_path) if self.status_path.exists() else dict(runs=[], chunks={})
        self.status["runs"].append(dict(started_utc=now(), host=platform.node(), gpus=args.gpus, per_gpu=args.per_gpu,
                                        threads=args.threads, low_gib=args.low_gib, critical_gib=args.critical_gib,
                                        free_gib_at_start=round(free_gib(), 2)))
        self.save()

    # ---- bookkeeping (saved after every change)
    def save(self):
        with self.lock:
            write_json(self.status_path, self.status)

    def chunk(self, name):
        return self.status["chunks"].setdefault(name, dict(stages={}))

    def event(self, kind, **fields):
        line = json.dumps(dict(utc=now(), event=kind, free_gib=round(free_gib(), 2), **fields), ensure_ascii=False)
        with self.lock, open(self.events_path, "a", encoding="utf-8") as stream:
            stream.write(line + "\n")
        print(f"[{now()}] DISK {kind} {fields} free={free_gib():.2f} GiB", flush=True)

    # ---- disk guard
    def emergency_purge(self):
        freed = 0
        for c in self.plan["chunks"]:  # 1. segment WAVs of chunks whose ASR finished
            if self.chunk(c["name"])["stages"].get("asr", {}).get("exit") == 0:
                freed += purge_segments(c)[1]
        home = Path.home()
        for p in (home / ".cache/uv", home / ".cache/pip", Path("/tmp/uv.tgz"),
                  Path("/tmp/uv-x86_64-unknown-linux-gnu"), Path("/tmp/t.whl")):  # 2. download caches / leftovers
            try:
                if p.is_dir():
                    freed += sum(f.stat().st_size for f in p.rglob("*") if f.is_file())
                    shutil.rmtree(p, ignore_errors=True)
                elif p.is_file():
                    freed += p.stat().st_size
                    p.unlink()
            except OSError:
                pass
        for d in list((REPO / "scripts").rglob("__pycache__")) + list((REPO / "src").rglob("__pycache__")):
            shutil.rmtree(d, ignore_errors=True)
        for c in self.plan["chunks"]:  # 3. compress (never delete) journals and logs of finished chunks
            if chunk_state(c) != "done":
                continue
            for f in list((REPO / c["run_dir"]).glob("*.journal.csv")) + list(self.logs.glob(f"{c['name']}.*.log")):
                before = f.stat().st_size
                gzip_file(f)
                freed += before - f.with_name(f.name + ".gz").stat().st_size
        self.event("emergency_purge", freed_gib=round(freed / GIB, 3))

    def check_disk(self):
        with self.lock:
            free = free_gib()
            if free < self.args.low_gib:
                self.event("low", threshold_gib=self.args.low_gib)
                self.emergency_purge()
                free = free_gib()
            if free < self.args.low_gib and self.gate.is_set():
                self.gate.clear()
                self.event("hold_new_steps")
            if free < self.args.critical_gib and not self.paused:
                for proc in self.children.values():
                    os.kill(proc.pid, signal.SIGSTOP)
                self.paused = True
                self.event("pause_running_steps", processes=len(self.children))
            if free >= self.args.low_gib + 0.5:
                if self.paused:
                    for proc in self.children.values():
                        os.kill(proc.pid, signal.SIGCONT)
                    self.paused = False
                    self.event("resume_running_steps")
                if not self.gate.is_set():
                    self.gate.set()
                    self.event("allow_new_steps")

    def monitor(self):
        while not self.stop.wait(self.args.disk_interval):
            try:
                self.check_disk()
            except Exception as exc:  # the guard must never die silently
                print(f"[{now()}] disk monitor error: {exc}", flush=True)

    def wait_for_space(self, name):
        self.check_disk()
        while not self.gate.wait(30):
            print(f"[{now()}] {name}: waiting for disk space (free {free_gib():.2f} GiB)", flush=True)
            self.check_disk()

    # ---- steps
    def command(self, chunk, stage):
        py = Path(self.args.venvs) / VENV_OF[stage] / "bin" / "python"
        if not py.exists():
            raise RuntimeError(f"missing environment {py}")
        if stage == "respin":
            return [str(py), "-B", "scripts/data/part1_respin_scores.py", "--run-dir", chunk["run_dir"]]
        entry = self.plan["items_entry"] if stage == "items" else "scripts/data/part1_batch.py"
        cmd = [str(py), "-B", entry, "--config", chunk["config"], stage]
        return cmd + (["--baseline-manifest", chunk["manifest"]] if stage == "items" else [])

    def run_step(self, chunk, stage, gpu):
        env = dict(os.environ, CUDA_VISIBLE_DEVICES=str(gpu), PYTHONDONTWRITEBYTECODE="1")
        for var in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
            env[var] = str(self.args.threads)
        log = self.logs / f"{chunk['name']}.{stage}.log"
        start, start_utc, free_before = time.time(), now(), round(free_gib(), 2)
        with open(log, "a", encoding="utf-8") as stream:
            stream.write(f"\n===== {now()} {stage} GPU {gpu} free {free_gib():.2f} GiB\n")
            stream.flush()
            with self.lock:
                proc = subprocess.Popen(self.command(chunk, stage), cwd=REPO, env=env, stdout=stream,
                                        stderr=subprocess.STDOUT)
                self.children[proc.pid] = proc
                if self.paused:
                    os.kill(proc.pid, signal.SIGSTOP)
            usage = {}
            if hasattr(os, "wait4"):  # Linux: exit code plus the child's CPU time and peak memory
                _, raw, ru = os.wait4(proc.pid, 0)
                code = os.waitstatus_to_exitcode(raw)
                proc.returncode = code
                usage = dict(cpu_seconds=round(ru.ru_utime + ru.ru_stime, 1), max_rss_mib=round(ru.ru_maxrss / 1024, 1))
            else:
                code = proc.wait()
            with self.lock:
                self.children.pop(proc.pid, None)
        wall = round(time.time() - start, 1)
        usage.update(start_utc=start_utc, end_utc=now(), wall_seconds=wall,
                     gpu_seconds=wall if stage in GPU_STAGES else 0, free_gib_before=free_before,
                     free_gib_after=round(free_gib(), 2))
        return code, wall, log, usage

    def log_step(self, chunk, stage, attempt, gpu, code, usage):
        """One row per step in steps.csv, appended and synced immediately."""
        row = dict(usage, tag=self.tag, chunk=chunk["name"], stage=stage, attempt=attempt, gpu=gpu, exit=code,
                   clips=chunk["clips"])
        path = tag_dir(self.tag) / "steps.csv"
        with self.lock:
            new = not path.exists()
            with open(path, "a", encoding="utf-8", newline="") as stream:
                writer = csv.DictWriter(stream, fieldnames=STEP_COLUMNS, extrasaction="ignore", lineterminator="\n")
                if new:
                    writer.writeheader()
                writer.writerow(row)
                stream.flush()
                os.fsync(stream.fileno())

    def sampler(self):
        """Every --sample-interval seconds: GPU load/memory/power, CPU load, RAM, free disk -> resources.csv."""
        path = tag_dir(self.tag) / "resources.csv"
        while not self.stop.wait(self.args.sample_interval):
            try:
                base = dict(utc=now(), disk_free_gib=round(free_gib(), 2), active_steps=len(self.children))
                try:
                    base["load_1min"] = round(os.getloadavg()[0], 2)
                except (AttributeError, OSError):
                    pass
                try:
                    info = dict(line.split(":", 1) for line in open("/proc/meminfo"))
                    total = int(info["MemTotal"].split()[0]) / 2 ** 20
                    avail = int(info["MemAvailable"].split()[0]) / 2 ** 20
                    base.update(ram_used_gib=round(total - avail, 2), ram_available_gib=round(avail, 2))
                except (OSError, KeyError, ValueError):
                    pass
                rows = []
                try:
                    out = subprocess.run(["nvidia-smi", "--query-gpu=index,utilization.gpu,memory.used,power.draw",
                                          "--format=csv,noheader,nounits"], capture_output=True, text=True,
                                         timeout=20).stdout
                    for line in out.strip().splitlines():
                        idx, util, mem, power = [x.strip() for x in line.split(",")]
                        rows.append(dict(base, gpu=idx, gpu_util_pct=util, gpu_mem_used_mib=mem, gpu_power_w=power))
                except (OSError, subprocess.SubprocessError, ValueError):
                    pass
                rows = rows or [base]
                with self.lock:
                    new = not path.exists()
                    with open(path, "a", encoding="utf-8", newline="") as stream:
                        writer = csv.DictWriter(stream, fieldnames=RESOURCE_COLUMNS, extrasaction="ignore",
                                                lineterminator="\n")
                        if new:
                            writer.writeheader()
                        writer.writerows(rows)
            except Exception as exc:
                print(f"[{now()}] resource sampler error: {exc}", flush=True)

    def step_done(self, chunk, stage):
        if stage == "items":
            return (REPO / chunk["run_dir"] / "items.record.json").exists()
        if stage == "respin":
            return (REPO / chunk["run_dir"] / "respin_scores.json").exists()
        return self.chunk(chunk["name"])["stages"].get(stage, {}).get("exit") == 0

    def process(self, chunk, gpu):
        name = chunk["name"]
        with self.lock:
            self.chunk(name).update(state="running", gpu=gpu, started_utc=now())
        self.save()
        print(f"[{now()}] {name}: start on GPU {gpu} ({chunk['clips']} clips)", flush=True)
        for stage in STAGES:
            if self.step_done(chunk, stage):
                continue
            for attempt in (1, 2):
                self.wait_for_space(name)
                code, seconds, log, usage = self.run_step(chunk, stage, gpu)
                self.log_step(chunk, stage, attempt, gpu, code, usage)
                with self.lock:
                    self.chunk(name)["stages"][stage] = dict(usage, exit=code, seconds=seconds, attempt=attempt,
                                                             gpu=gpu, utc=now())
                self.save()
                print(f"[{now()}] {name}: {stage} exit={code} {seconds / 60:.1f} min (attempt {attempt})", flush=True)
                if code == 0:
                    break
            if code != 0:
                with self.lock:
                    self.chunk(name).update(state="failed", failed_stage=stage, ended_utc=now())
                self.save()
                print(f"[{now()}] {name}: FAILED at {stage}; see {log.relative_to(REPO)}", flush=True)
                return
            if stage == "asr":
                files, size = purge_segments(chunk)
                print(f"[{now()}] {name}: purged {files} segment WAVs ({size / GIB:.2f} GiB)", flush=True)
            if stage == "export" and chunk_state(chunk) == "incomplete":
                with self.lock:
                    self.chunk(name).update(state="incomplete", ended_utc=now())
                self.save()
                print(f"[{now()}] {name}: export shows unfinished clips; rerun to resume", flush=True)
                return
        with self.lock:
            self.chunk(name).update(state="done", ended_utc=now())
            self.done_since_merge += 1
            merge_now = self.done_since_merge >= self.args.merge_every
            if merge_now:
                self.done_since_merge = 0
        self.save()
        print(f"[{now()}] {name}: done", flush=True)
        if merge_now:
            try:
                merge(self.plan, partial=True)
            except Exception as exc:
                print(f"[{now()}] partial merge skipped: {exc}", flush=True)

    def worker(self, gpu, slot, jobs):
        time.sleep(slot * self.args.stagger)
        while True:
            try:
                chunk = jobs.get_nowait()
            except queue.Empty:
                return
            try:
                self.process(chunk, gpu)
            except Exception as exc:  # one broken chunk never stops the others
                with self.lock:
                    self.chunk(chunk["name"]).update(state="failed", error=str(exc)[:300], ended_utc=now())
                self.save()
                print(f"[{now()}] {chunk['name']}: ERROR {exc}", flush=True)


# --------------------------------------------------------------------------------------------- run / status / merge
def load_plan(tag):
    path = tag_dir(tag) / "plan.json"
    if not path.exists():
        sys.exit(f"STOP: no plan for {tag}; run prepare first")
    return read_json(path)


def cmd_run(args):
    plan = load_plan(args.tag)
    provenance = RESPIN_DIR / "provenance.json"
    if not provenance.exists() or not all((RESPIN_DIR / f"{k}.bin").exists() for k in ("mai", "hin")):
        sys.exit("STOP: RESPIN models missing; run: python3 scripts/data/part1_run1.py fetch-respin")
    gpus = [g.strip() for g in args.gpus.split(",") if g.strip()]
    todo = [c for c in plan["chunks"] if chunk_state(c) != "done"]
    if not todo:
        print("All chunks already done.")
        merge(plan, partial=False)
        return
    launcher = Launcher(args, plan)
    jobs = queue.Queue()
    for c in todo:
        jobs.put(c)
    slots = [(gpus[i % len(gpus)], i) for i in range(min(len(gpus) * args.per_gpu, len(todo)))]
    print(f"[{now()}] {len(todo)} chunks to run, {len(slots)} workers on GPUs {gpus}, "
          f"free disk {free_gib():.2f} GiB", flush=True)
    guard = threading.Thread(target=launcher.monitor, daemon=True)
    guard.start()
    threading.Thread(target=launcher.sampler, daemon=True).start()
    t0 = time.time()
    threads = [threading.Thread(target=launcher.worker, args=(gpu, slot, jobs)) for gpu, slot in slots]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    launcher.stop.set()
    with launcher.lock:
        launcher.status["runs"][-1].update(ended_utc=now(), wall_seconds=round(time.time() - t0, 1),
                                           free_gib_at_end=round(free_gib(), 2))
    launcher.save()
    cmd_status(args)
    merge(plan, partial=any(chunk_state(c) != "done" for c in plan["chunks"]))


def cmd_status(args):
    plan = load_plan(args.tag)
    status_path = tag_dir(args.tag) / "launcher_status.json"
    info = read_json(status_path)["chunks"] if status_path.exists() else {}
    counts = {}
    for c in plan["chunks"]:
        state = chunk_state(c)
        counts[state] = counts.get(state, 0) + 1
        extra = info.get(c["name"], {})
        failed = f"  failed at {extra.get('failed_stage')}" if extra.get("state") == "failed" else ""
        if args.cmd == "status" or state != "done":
            print(f"  {c['name']}: {c['clips']:6d} clips  {state}{failed}")
    print("  totals:", counts, f"| free disk {free_gib():.2f} GiB")


def run1_status(row):
    """The team's export says pending_lm for every transcribed clip because the old KenLM step is not run."""
    reason = row.get("reason", "")
    if reason == "pending_lm":
        return "asr_complete" if row.get("parsed_text", "").strip() else "empty_hypothesis"
    return reason


def kenlm_keep(score):
    """One keep/drop value per threshold: drop if lid_score < A, keep if lid_score >= A; unscored rows drop."""
    scored = score.get("respin_status") == "scored"
    return {keep_column(a): ("keep" if scored and float(score["lid_score"]) >= a else "drop") for a in LID_ALPHAS}


def merge(plan, partial):
    tag = plan["tag"]
    out = tag_dir(tag) / "merged"
    out.mkdir(parents=True, exist_ok=True)
    drop = {"lm_status", "perplexity", "kenlm_keep", "kenlm_text_role", "candidate", "reason"}
    rows, ledger, columns, missing = [], [], None, []
    timing = {s: [0.0, 0] for s in ("vad", "asr")}
    gpu_hours = 0.0
    for c in plan["chunks"]:
        run = REPO / c["run_dir"]
        if chunk_state(c) != "done":
            missing.append(c["name"])
            continue
        scores = {r["segment_id"]: r for r in read_csv(run / "respin_scores.csv")}
        for r in read_csv(run / "candidates.csv"):
            s = scores.get(r["segment_id"], {})
            merged = {k: v for k, v in r.items() if k not in drop}
            merged.update(team_reason=r.get("reason", ""), run1_status=run1_status(r), chunk=c["name"])
            merged.update(kenlm_keep(s))
            merged.update({k: s.get(k, "") for k in ("respin_status", "words", "mai_lp", "hin_lp", "lid_score",
                                                     "mai_oov", "hin_oov", "mai_ppl")})
            rows.append(merged)
            columns = columns or list(merged.keys())
        if (run / "compute_ledger.csv").exists():
            for r in read_csv(run / "compute_ledger.csv"):
                ledger.append(dict(r, chunk=c["name"]))
                gpu_hours += float(r.get("gpu_hours") or 0)
        for stage in timing:
            attempts = run / f"{stage}.attempts.json"
            if attempts.exists():
                for a in read_json(attempts):
                    timing[stage][0] += a.get("seconds", 0)
                    timing[stage][1] += a.get("processed", 0)
    if not rows:
        print("merge: no finished chunk yet")
        return
    write_csv(out / "candidates_all.csv", rows, columns)
    if ledger:
        write_csv(out / "compute_ledger_all.csv", ledger, list(ledger[0].keys()))
    status_counts, respin_counts, keep_counts = {}, {}, {}
    speech = 0.0
    for r in rows:
        status_counts[r["run1_status"]] = status_counts.get(r["run1_status"], 0) + 1
        respin_counts[r["respin_status"]] = respin_counts.get(r["respin_status"], 0) + 1
        for a in LID_ALPHAS:
            col = keep_counts.setdefault(keep_column(a), dict(keep=0, drop=0))
            col[r[keep_column(a)]] += 1
        if r["run1_status"] == "asr_complete" and r.get("speech_seconds"):
            speech += float(r["speech_seconds"])
    st_path = tag_dir(tag) / "launcher_status.json"
    runs = read_json(st_path).get("runs", []) if st_path.exists() else []
    events = tag_dir(tag) / "disk_events.jsonl"
    summary = dict(
        tag=tag, merged_utc=now(), partial=partial, chunks_done=len(plan["chunks"]) - len(missing),
        chunks_total=len(plan["chunks"]), chunks_missing=missing[:50], clips=len(rows),
        run1_status_counts=status_counts, respin_status_counts=respin_counts,
        kenlm_keep_rule="per column kenlm_keep_A: drop if lid_score < A, keep if lid_score >= A; "
                        "lid_score = mai_lp - hin_lp (per word); clips without a score drop",
        lid_alphas=list(LID_ALPHAS), kenlm_keep_counts=keep_counts,
        transcribed_speech_hours=round(speech / 3600, 2), gpu_hours_total=round(gpu_hours, 3),
        seconds_per_clip_single_process={s: round(v[0] / v[1], 3) for s, v in timing.items() if v[1]},
        launcher_wall_hours=round(sum(r.get("wall_seconds", 0) for r in runs) / 3600, 3),
        disk_events=(sum(1 for _ in open(events, encoding="utf-8")) if events.exists() else 0),
        compute=compute_summary(tag),
        free_gib_now=round(free_gib(), 2), candidates_sha256=sha256_file(out / "candidates_all.csv"),
        note="Run 1 records transcripts, RESPIN scores and kenlm_keep columns (one per threshold); no clip or file is removed. Change the thresholds anytime with: merge --tag <tag> --lid-alphas 0.6,0.7,0.8,0.85")
    write_json(out / "summary_all.json", summary)
    print(f"[{now()}] merged {'(partial) ' if partial else ''}{len(rows)} clips from "
          f"{summary['chunks_done']}/{summary['chunks_total']} chunks -> {out.relative_to(REPO)}", flush=True)
    if not partial:
        print(json.dumps(summary, ensure_ascii=False, indent=2))


def compute_summary(tag):
    """Time, GPU hours, CPU hours and resource peaks for one run tag, from steps.csv, resources.csv and the
    launcher status (runs made with the older part1_chunks.py have only per-stage seconds)."""
    d = tag_dir(tag)
    status = read_json(d / "launcher_status.json") if (d / "launcher_status.json").exists() else {}
    runs = status.get("runs", [])
    out = dict(tag=tag, launcher_wall_hours=round(sum(r.get("wall_seconds", 0) for r in runs) / 3600, 4),
               launcher_runs=len(runs), first_start_utc=runs[0].get("started_utc") if runs else None,
               last_end_utc=runs[-1].get("ended_utc") if runs else None, by_stage={})
    steps = read_csv(d / "steps.csv") if (d / "steps.csv").exists() else []
    if steps:
        for r in steps:
            st = out["by_stage"].setdefault(r["stage"], dict(steps=0, failed=0, wall_hours=0.0, gpu_hours=0.0,
                                                               cpu_hours=0.0, peak_rss_mib=0.0))
            st["steps"] += 1
            st["failed"] += r["exit"] != "0"
            st["wall_hours"] += float(r["wall_seconds"] or 0) / 3600
            st["gpu_hours"] += float(r["gpu_seconds"] or 0) / 3600
            st["cpu_hours"] += float(r["cpu_seconds"] or 0) / 3600
            st["peak_rss_mib"] = max(st["peak_rss_mib"], float(r["max_rss_mib"] or 0))
        out["source"] = "steps.csv: per-step wall time; GPU time = wall time of GPU steps; CPU = user+system time"
    else:
        for c in status.get("chunks", {}).values():
            for stage, v in c.get("stages", {}).items():
                st = out["by_stage"].setdefault(stage, dict(steps=0, failed=0, wall_hours=0.0, gpu_hours=0.0))
                st["steps"] += 1
                st["failed"] += v.get("exit") != 0
                st["wall_hours"] += v.get("seconds", 0) / 3600
                st["gpu_hours"] += v.get("seconds", 0) / 3600 if stage in ("dfn", "vad", "asr") else 0
        out["source"] = "launcher_status.json: older launcher, no CPU time recorded"
    for st in out["by_stage"].values():
        for k in list(st):
            if isinstance(st[k], float):
                st[k] = round(st[k], 4)
    out["totals"] = {k: round(sum(st.get(k, 0) for st in out["by_stage"].values()), 4)
                     for k in ("wall_hours", "gpu_hours", "cpu_hours")}
    res = read_csv(d / "resources.csv") if (d / "resources.csv").exists() else []
    if res:
        gpus = {}
        for r in res:
            if r.get("gpu") not in (None, ""):
                g = gpus.setdefault(r["gpu"], dict(samples=0, util_sum=0.0, util_max=0.0, mem_max_mib=0.0,
                                                   power_max_w=0.0))
                g["samples"] += 1
                g["util_sum"] += float(r["gpu_util_pct"] or 0)
                g["util_max"] = max(g["util_max"], float(r["gpu_util_pct"] or 0))
                g["mem_max_mib"] = max(g["mem_max_mib"], float(r["gpu_mem_used_mib"] or 0))
                try:
                    g["power_max_w"] = max(g["power_max_w"], float(r["gpu_power_w"]))
                except ValueError:
                    pass
        out["gpus"] = {k: dict(avg_util_pct=round(v["util_sum"] / v["samples"], 1), max_util_pct=v["util_max"],
                               max_mem_mib=v["mem_max_mib"], max_power_w=v["power_max_w"], samples=v["samples"])
                       for k, v in gpus.items()}

        def num(key):
            return [float(r[key]) for r in res if r.get(key) not in (None, "")]
        out["peak_ram_used_gib"] = max(num("ram_used_gib"), default=None)
        out["peak_load_1min"] = max(num("load_1min"), default=None)
        out["min_disk_free_gib"] = min(num("disk_free_gib"), default=None)
    events = d / "disk_events.jsonl"
    out["disk_events"] = ([json.loads(line)["event"] for line in open(events, encoding="utf-8")]
                          if events.exists() else [])
    plan = read_json(d / "plan.json") if (d / "plan.json").exists() else {}
    out["clips_planned"] = plan.get("unique_clips")
    if out["clips_planned"] and out["launcher_wall_hours"]:
        out["clips_per_wall_hour"] = round(out["clips_planned"] / out["launcher_wall_hours"])
    return out


def cmd_report(args):
    """Compute report for every run folder under runs/part1_data that has a launcher status."""
    base = REPO / "runs/part1_data"
    rows, full = [], {}
    for d in sorted(p for p in base.iterdir() if (p / "launcher_status.json").exists()):
        c = compute_summary(d.name)
        full[d.name] = c
        rows.append(dict(tag=d.name, clips=c.get("clips_planned"), launcher_runs=c["launcher_runs"],
                         first_start_utc=c["first_start_utc"], last_end_utc=c["last_end_utc"],
                         launcher_wall_hours=c["launcher_wall_hours"], step_wall_hours=c["totals"]["wall_hours"],
                         gpu_hours=c["totals"]["gpu_hours"], cpu_hours=c["totals"]["cpu_hours"],
                         clips_per_wall_hour=c.get("clips_per_wall_hour"),
                         peak_ram_used_gib=c.get("peak_ram_used_gib"), min_disk_free_gib=c.get("min_disk_free_gib"),
                         disk_events=len(c["disk_events"]), record_source=c["source"]))
    if not rows:
        sys.exit("no runs found")
    write_csv(base / "compute_report.csv", rows, list(rows[0].keys()))
    write_json(base / "compute_report.json", dict(generated_utc=now(), host=platform.node(), runs=full))
    for r in rows:
        print(f"  {r['tag']:28s} clips {str(r['clips']):>7s}  wall {r['launcher_wall_hours']:7.3f} h  "
              f"GPU {r['gpu_hours']:7.3f} h  CPU {r['cpu_hours']:7.3f} h")
    print("wrote", (base / "compute_report.csv").relative_to(REPO), "and compute_report.json")


def cmd_merge(args):
    plan = load_plan(args.tag)
    merge(plan, partial=any(chunk_state(c) != "done" for c in plan["chunks"]))


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="cmd", required=True)
    sub.add_parser("fetch-respin")
    p = sub.add_parser("prepare")
    p.add_argument("--tag", required=True)
    p.add_argument("--source", choices=("calibration", "baseline", "pool"), required=True)
    p.add_argument("--chunks", type=int, default=64)
    p.add_argument("--base-config", default=BASE_CONFIG)
    p.add_argument("--manifest", default=BASELINE_MANIFEST)
    r = sub.add_parser("run")
    r.add_argument("--tag", required=True)
    r.add_argument("--gpus", default="0,1")
    r.add_argument("--per-gpu", type=int, default=2)
    r.add_argument("--threads", type=int, default=12)
    r.add_argument("--stagger", type=int, default=30, help="seconds between worker starts")
    r.add_argument("--low-gib", type=float, default=2.0)
    r.add_argument("--critical-gib", type=float, default=1.0)
    r.add_argument("--disk-interval", type=int, default=30, help="seconds between disk checks")
    r.add_argument("--merge-every", type=int, default=8, help="partial merge after this many finished chunks")
    r.add_argument("--venvs", default=str(REPO / ".cache/venvs"))
    r.add_argument("--sample-interval", type=int, default=60, help="seconds between resource samples")
    r.add_argument("--lid-alphas", help="comma list of language-score thresholds, e.g. 0.6,0.7,0.8,0.85")
    sub.add_parser("report")
    for name in ("status", "merge"):
        s = sub.add_parser(name)
        s.add_argument("--tag", required=True)
        if name == "merge":
            s.add_argument("--lid-alphas", help="comma list of language-score thresholds, e.g. 0.6,0.7,0.8,0.85")
    args = parser.parse_args()
    global LID_ALPHAS
    if getattr(args, "lid_alphas", None):
        LID_ALPHAS = tuple(float(x) for x in args.lid_alphas.split(",") if x.strip())
    dict(prepare=cmd_prepare, run=cmd_run, status=cmd_status, merge=cmd_merge,
         **{"fetch-respin": cmd_fetch_respin, "report": cmd_report})[args.cmd](args)


if __name__ == "__main__":
    main()
