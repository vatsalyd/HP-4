#!/usr/bin/env python3
"""
Rewrite Hinglish/Tanglish agent replies into TTS-friendly Indic scripts
using Sarvam-M (24B) in FP16 without quantization (Tesla V100 compatible).

Input order:
  1. hinglish_dev_set_50.jsonl
  2. tanglish_dev_set_50.jsonl
  3. messy_hi_v5.jsonl
  4. messy_ta_v5.jsonl

Outputs are written to ./data/tts_rewritten/ with the same filenames.
Outputs contain exactly: id, lang, messy, clean. A JSON metrics report records timing and GPU usage.

The script resumes safely: if an output file already contains records with an
"id", those records are skipped on the next run.
"""

import argparse
import json
import logging
import os
import threading
import time
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, Iterable, Set

import torch
from tqdm import tqdm
from transformers import AutoModelForCausalLM, AutoTokenizer


MODEL_NAME = "sarvamai/sarvam-m"

# Deliberately explicit order. Do not sort this list alphabetically.
INPUT_FILES = [
    "hinglish_dev_set_50.jsonl",
    "tanglish_dev_set_50.jsonl",
    "messy_hi_v5.jsonl",
    "messy_ta_v5.jsonl",
]

SYSTEM_PROMPT = """Rewrite the agent reply below so that a text-to-speech system can read it aloud correctly.
Rules:
1. Keep the meaning and the word order. Don't add, remove or translate anything.
2. Write Hindi words in Devanagari and Tamil words in Tamil script. English words may stay in Latin letters
or be written as they sound in the reply's Indian script. A word may keep an English stem with a Tamil
suffix, as in meeting-ல.
3. Write every amount, date, time and other number as the words a fluent bilingual speaker would say on a
phone call, using Indian conventions such as lakh and crore.
4. Read IDs character by character: letters as English letter names, digits as number words, "@" as
"at the rate" and "." as "dot".
5. Keep names as they are said, written in the script of the language they come from.
6. Output only the rewritten reply.
Reply:
"""

LOG = logging.getLogger("sarvam_tts_rewriter")



class GPUMonitor:
    """
    Samples NVML device utilization and memory usage while the script runs.

    Note: this is device-level utilization. If GPUs are shared with other jobs,
    NVML utilization cannot reliably attribute all activity to this process.
    """
    def __init__(self, interval_seconds: float = 1.0):
        self.interval = max(0.2, float(interval_seconds))
        self.stop_event = threading.Event()
        self.thread = None
        self.available = False
        self.error = None
        self.samples = []
        self.handles = []
        self.nvml = None

    def start(self):
        try:
            import pynvml
            self.nvml = pynvml
            pynvml.nvmlInit()
            count = pynvml.nvmlDeviceGetCount()
            self.handles = [
                pynvml.nvmlDeviceGetHandleByIndex(i) for i in range(count)
            ]
            self.available = True
            self.thread = threading.Thread(target=self._sample_loop, daemon=True)
            self.thread.start()
            LOG.info("GPU monitoring enabled for %d visible GPU(s).", count)
        except Exception as exc:
            self.error = str(exc)
            LOG.warning(
                "GPU monitoring unavailable (%s). Install with: "
                "python -m pip install nvidia-ml-py",
                exc,
            )

    def _sample_loop(self):
        while not self.stop_event.is_set():
            timestamp = time.time()
            per_gpu = []
            try:
                for index, handle in enumerate(self.handles):
                    util = self.nvml.nvmlDeviceGetUtilizationRates(handle)
                    mem = self.nvml.nvmlDeviceGetMemoryInfo(handle)
                    per_gpu.append({
                        "gpu_index": index,
                        "gpu_util_percent": float(util.gpu),
                        "memory_used_mib": mem.used / (1024 ** 2),
                        "memory_total_mib": mem.total / (1024 ** 2),
                    })
                self.samples.append({"timestamp": timestamp, "gpus": per_gpu})
            except Exception as exc:
                self.error = str(exc)
                LOG.warning("GPU sampling failed: %s", exc)
                break
            self.stop_event.wait(self.interval)

    def stop(self):
        if self.thread is not None:
            self.stop_event.set()
            self.thread.join()
        if self.nvml is not None:
            try:
                self.nvml.nvmlShutdown()
            except Exception:
                pass

    def summary(self):
        if not self.samples:
            return {
                "available": False,
                "error": self.error or "No GPU samples collected",
                "sample_count": 0,
            }

        gpu_count = len(self.samples[0]["gpus"])
        gpu_summaries = []
        # Approximate sample interval from actual timestamps.
        timestamps = [s["timestamp"] for s in self.samples]
        if len(timestamps) > 1:
            durations = [
                max(0.0, timestamps[i + 1] - timestamps[i])
                for i in range(len(timestamps) - 1)
            ]
            tail_duration = self.interval
            durations.append(tail_duration)
        else:
            durations = [self.interval]

        total_gpu_busy_seconds = 0.0
        for gpu_index in range(gpu_count):
            utils = [s["gpus"][gpu_index]["gpu_util_percent"] for s in self.samples]
            memories = [s["gpus"][gpu_index]["memory_used_mib"] for s in self.samples]
            totals = [s["gpus"][gpu_index]["memory_total_mib"] for s in self.samples]
            busy_seconds = sum(
                (u / 100.0) * d for u, d in zip(utils, durations)
            )
            total_gpu_busy_seconds += busy_seconds
            gpu_summaries.append({
                "gpu_index": gpu_index,
                "average_utilization_percent": sum(utils) / len(utils),
                "peak_utilization_percent": max(utils),
                "average_memory_used_mib": sum(memories) / len(memories),
                "peak_memory_used_mib": max(memories),
                "total_memory_mib": max(totals),
                "estimated_busy_seconds": busy_seconds,
            })

        return {
            "available": True,
            "measurement_scope": (
                "GPU device-level NVML samples; may include other users' "
                "activity if the cluster shares GPUs"
            ),
            "sample_interval_seconds": self.interval,
            "sample_count": len(self.samples),
            "per_gpu": gpu_summaries,
            "aggregate_gpu_busy_seconds": total_gpu_busy_seconds,
            "aggregate_gpu_busy_minutes": total_gpu_busy_seconds / 60.0,
        }


def seconds_to_hms(seconds: float) -> str:
    seconds = max(0, int(seconds))
    hours, remainder = divmod(seconds, 3600)
    minutes, seconds = divmod(remainder, 60)
    return f"{hours:02d}:{minutes:02d}:{seconds:02d}"


def read_completed_ids(output_path: Path) -> Set[str]:
    """Read IDs already written, allowing restart after interruption."""
    completed: Set[str] = set()
    if not output_path.exists():
        return completed

    with output_path.open("r", encoding="utf-8") as f:
        for line_number, line in enumerate(f, start=1):
            line = line.strip()
            if not line:
                continue
            try:
                record = json.loads(line)
            except json.JSONDecodeError as exc:
                raise RuntimeError(
                    f"Invalid JSON in existing output {output_path}, "
                    f"line {line_number}: {exc}"
                ) from exc
            if "id" in record:
                completed.add(str(record["id"]))
    return completed


def load_model(model_name: str):
    """Load Sarvam-M in FP16, without quantization (required for Tesla V100)."""
    if not torch.cuda.is_available():
        raise RuntimeError(
            "CUDA is not available. Full-precision 24B inference on CPU is "
            "impractically slow. Run this script on a CUDA-enabled SSH machine."
        )

    LOG.info("Loading tokenizer: %s", model_name)
    tokenizer = AutoTokenizer.from_pretrained(model_name)

    LOG.info("Loading model in FP16 with device_map='auto' (no quantization).")
    model = AutoModelForCausalLM.from_pretrained(
        model_name,
        torch_dtype=torch.float16,
        device_map="auto",
        low_cpu_mem_usage=True,
        attn_implementation="sdpa",
    )
    model.eval()
    return tokenizer, model


def extract_assistant_text(decoded: str) -> str:
    """
    Remove optional reasoning wrappers if present and return only the answer.
    The model is also requested to run with thinking disabled in the chat
    template below.
    """
    if "</think>" in decoded:
        decoded = decoded.rsplit("</think>", 1)[-1]
    return decoded.strip()


@torch.inference_mode()
def rewrite_text(
    text: str,
    tokenizer,
    model,
    max_new_tokens: int = 512,
) -> str:
    messages = [
        {
            "role": "user",
            "content": SYSTEM_PROMPT + str(text),
        }
    ]

    # Sarvam-M's chat template supports disabling its reasoning/thinking mode.
    try:
        rendered = tokenizer.apply_chat_template(
            messages,
            tokenize=False,
            add_generation_prompt=True,
            enable_thinking=False,
        )
    except TypeError:
        # Compatibility fallback for older Transformers/tokenizer versions.
        rendered = tokenizer.apply_chat_template(
            messages,
            tokenize=False,
            add_generation_prompt=True,
        )

    inputs = tokenizer(rendered, return_tensors="pt")
    input_device = model.get_input_embeddings().weight.device
    inputs = {key: value.to(input_device) for key, value in inputs.items()}

    output_ids = model.generate(
        **inputs,
        max_new_tokens=max_new_tokens,
        do_sample=False,
        use_cache=True,
        pad_token_id=tokenizer.eos_token_id,
        eos_token_id=tokenizer.eos_token_id,
    )

    new_tokens = output_ids[0, inputs["input_ids"].shape[1]:]
    decoded = tokenizer.decode(new_tokens, skip_special_tokens=True)
    result = extract_assistant_text(decoded)

    if not result:
        raise RuntimeError("The model returned an empty rewrite.")
    return result


def process_file(
    input_path: Path,
    output_path: Path,
    tokenizer,
    model,
    max_new_tokens: int,
    flush_every: int,
    run_metrics: Dict[str, Any],
) -> None:
    if not input_path.exists():
        raise FileNotFoundError(f"Input file not found: {input_path}")

    output_path.parent.mkdir(parents=True, exist_ok=True)
    completed_ids = read_completed_ids(output_path)
    if completed_ids:
        LOG.info(
            "%s: resuming; %d IDs already present in %s",
            input_path.name,
            len(completed_ids),
            output_path,
        )

    # Count records for a useful progress bar.
    with input_path.open("r", encoding="utf-8") as f:
        total_records = sum(1 for line in f if line.strip())

    file_start = time.perf_counter()
    inference_seconds = 0.0
    processed_since_flush = 0
    skipped = 0
    written = 0

    # Append mode enables resuming without overwriting completed work.
    with input_path.open("r", encoding="utf-8") as source, output_path.open(
        "a", encoding="utf-8"
    ) as destination:
        progress = tqdm(
            source,
            total=total_records,
            desc=input_path.name,
            unit="record",
            dynamic_ncols=True,
        )

        for line_number, line in enumerate(progress, start=1):
            if not line.strip():
                continue

            try:
                record: Dict[str, Any] = json.loads(line)
            except json.JSONDecodeError as exc:
                raise RuntimeError(
                    f"Invalid JSON in {input_path}, line {line_number}: {exc}"
                ) from exc

            # Support both source schemas:
            #   Main datasets: {"text": "..."}
            #   Development sets: {"messy": "..."}
            source_text = record.get("text")
            if source_text is None:
                source_text = record.get("messy")

            if source_text is None:
                raise KeyError(
                    f"Record at {input_path}:{line_number} has neither "
                    "'text' nor 'messy' field."
                )

            record_id = str(record.get("id", f"__line_{line_number}"))
            if record_id in completed_ids:
                skipped += 1
                continue

            try:
                inference_start = time.perf_counter()
                rewritten = rewrite_text(
                    source_text,
                    tokenizer,
                    model,
                    max_new_tokens=max_new_tokens,
                )
                inference_seconds += time.perf_counter() - inference_start
            except Exception:
                LOG.exception(
                    "Failed on %s, line %d, id=%s. "
                    "Already-written records are safe; rerun to resume.",
                    input_path.name,
                    line_number,
                    record_id,
                )
                raise

            # Emit the requested training-pair schema only:
            # {"id": ..., "lang": ..., "messy": original, "clean": rewritten}
            output_record = {
                "id": record.get("id", record_id),
                "lang": record.get("lang", ""),
                "messy": source_text,
                "clean": rewritten,
            }

            destination.write(
                json.dumps(output_record, ensure_ascii=False) + "\n"
            )
            completed_ids.add(record_id)
            written += 1
            processed_since_flush += 1

            if processed_since_flush >= flush_every:
                destination.flush()
                os.fsync(destination.fileno())
                processed_since_flush = 0

            progress.set_postfix(written=written, skipped=skipped)

        destination.flush()
        os.fsync(destination.fileno())

    file_elapsed = time.perf_counter() - file_start
    file_metrics = {
        "input_file": input_path.name,
        "output_file": str(output_path),
        "newly_written": written,
        "skipped_existing_ids": skipped,
        "total_input_records": total_records,
        "wall_time_seconds": file_elapsed,
        "wall_time_hms": seconds_to_hms(file_elapsed),
        "model_inference_seconds": inference_seconds,
        "model_inference_hms": seconds_to_hms(inference_seconds),
    }
    run_metrics["files"].append(file_metrics)

    LOG.info(
        "Finished %s | written=%d | skipped=%d | wall=%s | inference=%s | output=%s",
        input_path.name,
        written,
        skipped,
        seconds_to_hms(file_elapsed),
        seconds_to_hms(inference_seconds),
        output_path,
    )


def main():
    parser = argparse.ArgumentParser(
        description="Rewrite JSONL agent replies with full-precision Sarvam-M."
    )
    parser.add_argument("--data-dir", type=Path, default=Path("./data"))
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("./data/tts_rewritten"),
    )
    parser.add_argument("--model", default=MODEL_NAME)
    parser.add_argument("--max-new-tokens", type=int, default=512)
    parser.add_argument("--gpu-sample-interval", type=float, default=1.0,
                        help="Seconds between NVML GPU utilization samples.")
    parser.add_argument(
        "--flush-every",
        type=int,
        default=1,
        help="Flush output after this many generated records. Default 1 is safest.",
    )
    parser.add_argument(
        "--files",
        nargs="*",
        default=INPUT_FILES,
        help="Optional input filenames. Defaults to the required processing order.",
    )
    args = parser.parse_args()

    if args.flush_every < 1:
        parser.error("--flush-every must be at least 1")

    args.output_dir.mkdir(parents=True, exist_ok=True)
    run_tag = datetime.now().strftime("%Y%m%d_%H%M%S")
    log_path = args.output_dir / f"run_{run_tag}.log"
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s | %(levelname)s | %(message)s",
        handlers=[
            logging.StreamHandler(),
            logging.FileHandler(log_path, encoding="utf-8"),
        ],
        force=True,
    )

    LOG.info("Processing order: %s", " -> ".join(args.files))
    LOG.info("Input directory: %s", args.data_dir.resolve())
    LOG.info("Output directory: %s", args.output_dir.resolve())
    LOG.info("Detailed log file: %s", log_path)

    run_started_at = datetime.now().astimezone().isoformat()
    run_start = time.perf_counter()
    gpu_monitor = GPUMonitor(args.gpu_sample_interval)
    gpu_monitor.start()

    run_metrics: Dict[str, Any] = {
        "model": args.model,
        "started_at": run_started_at,
        "input_directory": str(args.data_dir.resolve()),
        "output_directory": str(args.output_dir.resolve()),
        "requested_files_in_order": list(args.files),
        "precision": "FP16 (no quantization; converted from checkpoint dtype on load)",
        "gpu_visible_count": torch.cuda.device_count(),
        "gpu_names": [
            torch.cuda.get_device_name(i)
            for i in range(torch.cuda.device_count())
        ] if torch.cuda.is_available() else [],
        "files": [],
    }

    model_load_start = time.perf_counter()
    try:
        tokenizer, model = load_model(args.model)
        run_metrics["model_load_seconds"] = time.perf_counter() - model_load_start

        for filename in args.files:
            input_path = args.data_dir / filename
            output_path = args.output_dir / filename
            process_file(
                input_path=input_path,
                output_path=output_path,
                tokenizer=tokenizer,
                model=model,
                max_new_tokens=args.max_new_tokens,
                flush_every=args.flush_every,
                run_metrics=run_metrics,
            )

        if torch.cuda.is_available():
            torch.cuda.synchronize()
    finally:
        gpu_monitor.stop()

    total_elapsed = time.perf_counter() - run_start
    run_metrics["finished_at"] = datetime.now().astimezone().isoformat()
    run_metrics["total_wall_time_seconds"] = total_elapsed
    run_metrics["total_wall_time_hms"] = seconds_to_hms(total_elapsed)
    run_metrics["gpu_monitoring"] = gpu_monitor.summary()
    run_metrics["status"] = "completed"

    metrics_path = args.output_dir / f"run_metrics_{run_tag}.json"
    with metrics_path.open("w", encoding="utf-8") as metrics_file:
        json.dump(run_metrics, metrics_file, ensure_ascii=False, indent=2)

    LOG.info("All requested JSONL files have been processed.")
    LOG.info("Total execution time: %s (%.2f seconds)",
             seconds_to_hms(total_elapsed), total_elapsed)
    LOG.info("GPU metrics and timing report saved to: %s", metrics_path)


if __name__ == "__main__":
    main()
