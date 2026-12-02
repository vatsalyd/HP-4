"""
generate_ambig_data.py
----------------------
Uses Qwen3:14b via ollama to generate JSONL training sentences
for ambiguous Hindi-English words, in the mappings_v5 format.

Usage:
  python generate_ambig_data.py --out ambig_sentences.jsonl
"""

import json, os, re, subprocess, argparse, random, time, urllib.request
from pathlib import Path

# ── Ambiguous words: (word, Hindi meaning, English meaning) ───────────────────
AMBIG_WORDS = [
    ("mat",  "मत (don't)",    "floor/yoga mat"),
    ("me",   "में (in)",       "pronoun me"),
    ("do",   "दो (two/give)", "action verb do"),
    ("hi",   "ही (emphasis)", "greeting hi"),
    ("par",  "पर (on/but)",   "golf par / at par"),
    ("lag",  "लग (seems/apply)", "lag/delay"),
    ("tab",  "तब (then)",     "browser tab"),
    ("jab",  "जब (when)",     "injection/jab"),
    ("din",  "दिन (day)",     "loud noise din"),
    ("ban",  "बन (become)",   "prohibit/ban"),
]

SENTENCES_PER_WORD = 15  # 8 Hindi context + 7 English context

PROMPT_TEMPLATE = """You are a data annotation expert for Hindi-English code-switched (Hinglish) NLP.

Generate exactly {n} labeled sentences for the ambiguous word "{word}".
- {hi_n} sentences where "{word}" is used as Hindi (meaning: {hi_meaning}) — in Hinglish/Hindi context
- {en_n} sentences where "{word}" is used as English (meaning: {en_meaning}) — in Hinglish or English context

Label schema (assign one label per whitespace-separated token):
- E  : English word or loanword
- H  : Hindi romanized word
- T  : Tamil word
- Name : Proper name
- Abbrev : Abbreviation (OTP, KYC, SMS, EMI, UPI)
- ID : Reference/transaction number (alphanumeric, >= 4 chars)
- Amount : Currency amount (₹500, ₹1,000)
- Date : Date (15/03/2025)
- Time : Time (10:30 AM)
- Num : Standalone number (3, 10, 48)

Rules:
- Sentences should be realistic government/banking/healthcare customer service Hinglish
- Each sentence must contain the word "{word}" exactly once
- Label EVERY whitespace-separated token
- Punctuation attached to a word is part of that token (e.g. "hai," gets label H)
- Output ONLY a JSON array, no explanation, no markdown

Output format (JSON array):
[
  {{
    "id": "hi_ambig_{word}_001",
    "lang": "hi",
    "text": "full sentence here",
    "mapping": {{"token1": "LABEL", "token2": "LABEL"}}
  }},
  ...
]"""


def call_ollama(prompt: str, model: str = "qwen3:14b") -> str:
    payload = json.dumps({
        "model": model,
        "prompt": prompt,
        "stream": False,
        "options": {"temperature": 0.7, "num_predict": 8192}
    }).encode("utf-8")
    req = urllib.request.Request(
        os.environ.get("OLLAMA_URL", "http://localhost:11434").rstrip("/") + "/api/generate",
        data=payload,
        headers={"Content-Type": "application/json"},
    )
    with urllib.request.urlopen(req, timeout=300) as resp:
        result = json.loads(resp.read().decode("utf-8"))
    return result.get("response", "").strip()


def extract_json_array(text: str):
    """Extract first JSON array from text, even if surrounded by markdown."""
    # Strip <think>...</think> blocks (Qwen3 chain-of-thought)
    text = re.sub(r"<think>.*?</think>", "", text, flags=re.DOTALL)
    match = re.search(r"\[.*\]", text, re.DOTALL)
    if not match:
        return None
    try:
        return json.loads(match.group())
    except json.JSONDecodeError:
        return None


def validate_example(ex: dict, word: str) -> bool:
    """Basic sanity checks."""
    if not all(k in ex for k in ["id", "lang", "text", "mapping"]):
        return False
    tokens = ex["text"].split()
    # Accept if word appears as a token or as word+punctuation (mat, mat. mat?)
    word_found = any(tok.lower().rstrip(".,!?;:") == word.lower() for tok in tokens)
    if not word_found:
        return False
    return True


def fill_missing_labels(ex: dict) -> dict:
    """Fill any unlabeled tokens with E as default."""
    tokens = ex["text"].split()
    for tok in tokens:
        if tok not in ex["mapping"]:
            ex["mapping"][tok] = "E"
    return ex


def generate_for_word(word: str, hi_meaning: str, en_meaning: str, word_idx: int, model: str = "qwen3:14b") -> list:
    hi_n = 8
    en_n = SENTENCES_PER_WORD - hi_n
    prompt = PROMPT_TEMPLATE.format(
        word=word,
        hi_meaning=hi_meaning,
        en_meaning=en_meaning,
        n=SENTENCES_PER_WORD,
        hi_n=hi_n,
        en_n=en_n,
    )

    print(f"\n[{word_idx+1}/{len(AMBIG_WORDS)}] Generating for '{word}' ...", flush=True)
    raw = call_ollama(prompt, model)

    examples = extract_json_array(raw)
    if not examples:
        print(f"  ✗ Failed to parse JSON for '{word}'. Raw output snippet:\n{raw[:300]}")
        return []

    valid = []
    for i, ex in enumerate(examples):
        # Fix IDs to be unique
        ex["id"] = f"hi_ambig_{word}_{i+1:03d}"
        ex["lang"] = "hi"
        ex = fill_missing_labels(ex)
        if validate_example(ex, word):
            valid.append(ex)
        else:
            print(f"  ⚠ Skipped invalid example {i+1} for '{word}'")

    print(f"  ✓ {len(valid)}/{SENTENCES_PER_WORD} valid examples")
    return valid


def main(args):
    out_path = Path(args.out)
    all_examples = []

    for rnd in range(args.rounds):                    # several calls per word (one call = SENTENCES_PER_WORD rows)
        for idx, (word, hi_meaning, en_meaning) in enumerate(AMBIG_WORDS):
            examples = generate_for_word(word, hi_meaning, en_meaning, idx, args.model)
            for ex in examples:
                ex["id"] = ex["id"].replace(f"hi_ambig_{word}_", f"hi_ambig_{word}_r{rnd:03d}_")
            all_examples.extend(examples)
            time.sleep(1)  # small pause between calls

    print(f"\nTotal generated: {len(all_examples)} examples")

    with open(out_path, "w", encoding="utf-8") as f:
        for ex in all_examples:
            f.write(json.dumps(ex, ensure_ascii=False) + "\n")

    print(f"Saved → {out_path}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", default="ambig_sentences.jsonl")
    parser.add_argument("--rounds", type=int, default=1, help="calls per word")
    parser.add_argument("--model", default="qwen3:14b")
    args = parser.parse_args()
    main(args)
