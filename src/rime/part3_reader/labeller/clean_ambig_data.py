"""
clean_ambig_data.py
-------------------
Cleans ambig_final.jsonl:
  1. Drops garbage examples (repeated tokens, mapping/text mismatch)
  2. Reconciles mapping keys with actual text tokens
  3. Fixes punctuation labeled as T/H
  4. Fixes English words mislabeled as H in hi_ambig_hi examples
  5. Drops examples with two occurrences of the ambiguous word (can't label both)

Usage:
  python clean_ambig_data.py ambig_final.jsonl ambig_clean.jsonl
"""

import json, sys, re

# English words that Qwen sometimes labels as H
ALWAYS_E = {
    "account", "document", "coverage", "registration", "complete",
    "transaction", "deposit", "signature", "policy", "insurance",
    "hospital", "bank", "mobile", "form", "application", "address",
    "balance", "payment", "transfer", "receipt", "update", "upload",
    "download", "verify", "login", "portal", "dashboard", "browser",
    "online", "offline", "error", "status", "details", "summary",
    "required", "available", "pending", "approved", "rejected",
    "card", "proof", "appointment", "delivery", "notification",
}

# Punctuation that should always be E (not T or H)
PUNCT_TOKENS = set(".,!?;:\"'()[]{}")


def clean_label(token: str, label: str) -> str:
    """Fix obviously wrong labels."""
    t = token.strip(".,!?;:")
    if token in PUNCT_TOKENS or all(c in ".,!?;:\"'()[]{} " for c in token):
        return "E"
    if t.lower() in ALWAYS_E:
        return "E"
    return label


def reconcile_mapping(text: str, mapping: dict) -> dict:
    """
    For each whitespace-split token in text, find its label:
    1. Exact match in mapping
    2. Strip trailing punctuation, look up bare form
    3. Default to E
    Then build a clean mapping with only text tokens as keys.
    """
    tokens = text.split()
    clean = {}
    for tok in tokens:
        if tok in mapping:
            lbl = mapping[tok]
        else:
            bare = tok.rstrip(".,!?;:")
            if bare in mapping:
                lbl = mapping[bare]
            else:
                lbl = "E"
        lbl = clean_label(tok, lbl)
        clean[tok] = lbl
    return clean


def is_garbage(ex: dict, word: str) -> tuple[bool, str]:
    tokens = ex["text"].split()

    # Repeated token garbage (jab jab jab...)
    if len(set(tokens)) <= 2 and len(tokens) > 5:
        return True, "repeated tokens"

    # Too short
    if len(tokens) < 3:
        return True, "too short"

    # Ambiguous word appears twice — can't label both correctly with one dict key
    word_count = sum(1 for t in tokens if t.lower().rstrip(".,!?;:") == word.lower())
    if word_count > 1:
        return True, f"word '{word}' appears {word_count} times"

    # Word not in text at all
    if word_count == 0:
        return True, f"word '{word}' not found in text"

    return False, ""


def fix_hi_examples(ex: dict) -> dict:
    """
    In hi_ambig_hi_* examples, 'account', 'document' etc. are
    mislabeled as H by Qwen. Reapply clean_label to all tokens.
    """
    if "hi_ambig_hi_" not in ex["id"]:
        return ex
    new_mapping = {}
    for tok, lbl in ex["mapping"].items():
        new_mapping[tok] = clean_label(tok, lbl)
    ex["mapping"] = new_mapping
    return ex


def clean_file(in_path: str, out_path: str):
    with open(in_path, encoding="utf-8") as f:
        rows = [json.loads(l) for l in f if l.strip()]

    cleaned = []
    dropped = []

    for ex in rows:
        # Extract ambiguous word from id: hi_ambig_<word>_<num>
        parts = ex["id"].split("_")
        # id format: hi_ambig_mat_001 → word = parts[2]
        word = parts[2] if len(parts) >= 3 else ""

        bad, reason = is_garbage(ex, word)
        if bad:
            dropped.append((ex["id"], reason))
            continue

        ex = fix_hi_examples(ex)
        ex["mapping"] = reconcile_mapping(ex["text"], ex["mapping"])
        cleaned.append(ex)

    with open(out_path, "w", encoding="utf-8") as f:
        for ex in cleaned:
            f.write(json.dumps(ex, ensure_ascii=False) + "\n")

    print(f"Input : {len(rows)} examples")
    print(f"Output: {len(cleaned)} examples")
    print(f"Dropped: {len(dropped)}")
    for eid, reason in dropped:
        print(f"  - {eid}: {reason}")


if __name__ == "__main__":
    in_path  = sys.argv[1] if len(sys.argv) > 1 else "ambig_final.jsonl"
    out_path = sys.argv[2] if len(sys.argv) > 2 else "ambig_clean.jsonl"
    clean_file(in_path, out_path)
