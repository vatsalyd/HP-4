"""
gen_esense.py - Qwen3:14b (open weights, ollama) writes Hinglish sentences where an ambiguous word is used in its
ENGLISH sense. Each sentence must contain a required cue phrase (cues come from the approved gold_rules word lists),
and is validated by script. Output: esense_raw.jsonl  {word, cue, text}   (40 sentences per word -> 440 rows)
Labelling of the other tokens happens in label_esense.py (Labeller_v2 predictions; the ambiguous word is forced to E).
    python gen_esense.py --out esense_raw.jsonl --per-word 40
"""
import json, os, random, re, sys, time, urllib.request, argparse

CUES = {
    "me":  ["call me", "send me", "tell me", "give me", "remind me", "help me", "show me", "text me", "contact me", "let me"],
    "to":  ["want to", "need to", "how to", "going to", "have to", "try to", "able to", "ready to", "way to", "time to"],
    "do":  ["do not", "please do", "can do", "will do", "should do", "must do", "did not do", "do you"],
    "hi":  ["Hi,", "Hi!", "Hi Sir,", "Hi team,"],
    "par": ["at par", "on par", "below par", "above par"],
    "mat": ["yoga mat", "floor mat", "door mat", "bath mat", "mouse mat", "prayer mat", "exercise mat"],
    "tab": ["new tab", "browser tab", "close the tab", "open a tab", "Chrome tab", "this tab", "next tab"],
    "jab": ["flu jab", "covid jab", "booster jab", "tetanus jab", "vaccine jab"],
    "din": ["the din", "loud din", "constant din", "such a din"],
    "lag": ["network lag", "video lag", "lag in", "internet lag", "the lag", "a lag"],
    "ban": ["a ban on", "ban on", "IP ban", "account ban", "permanent ban", "temporary ban", "the ban"],
}
PROMPT = """Write ONE realistic customer-service message in Hinglish: Hindi written in Roman letters, mixed with English words. Never use Devanagari.
It must contain this exact English phrase, used in its normal English meaning: "{cue}"
Length: {lo} to {hi_} words. The rest of the sentence should be natural Hinglish (several Hindi words like hai, aap, karo, nahi, ke liye).
Topic: {topic}.
Output ONLY the message on one line. No quotes, no explanation."""
TOPICS = ["bank account", "hospital", "mobile network", "railway booking", "online shopping", "college", "government office", "gym membership"]


MODEL = "qwen3:14b"


def ask(p, seed):
    body = json.dumps({"model": MODEL, "messages": [{"role": "user", "content": p}], "stream": False, "think": False,
                       "options": {"temperature": 0.9, "num_predict": 120, "seed": seed}}).encode()
    req = urllib.request.Request(os.environ.get("OLLAMA_URL", "http://localhost:11434").rstrip("/") + "/api/chat", data=body, headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=300) as r:
        t = json.loads(r.read())["message"]["content"]
    t = re.sub(r"<think>.*?</think>", "", t, flags=re.S).strip()
    return t.splitlines()[-1].strip().strip('"') if t else ""


def valid(text, word, cue):
    if not text.isascii() or "{" in text or "|" in text: return False
    toks = text.split()
    if not 8 <= len(toks) <= 32: return False
    low = " ".join(t.strip(",.;:!?\"'()").lower() for t in toks)
    c = " ".join(x.strip(",.;:!?\"'()").lower() for x in cue.split())
    if f" {c} " not in f" {low} ": return False
    if sum(t.strip(",.;:!?\"'()").lower() == word for t in toks) != 1: return False      # exactly one occurrence
    if word == "hi" and not toks[0].strip(",!").lower() == "hi": return False           # greeting at the start
    return True


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("--out", default="esense_raw.jsonl")
    ap.add_argument("--per-word", type=int, default=40); ap.add_argument("--seed", type=int, default=3)
    ap.add_argument("--words", default=",".join(CUES)); ap.add_argument("--model", default=MODEL); a = ap.parse_args()
    MODEL = a.model
    have = {}
    if os.path.exists(a.out):
        for l in open(a.out, encoding="utf-8"):
            r = json.loads(l); have[r["word"]] = have.get(r["word"], 0) + 1
    rng = random.Random(a.seed); total = 0
    with open(a.out, "a", encoding="utf-8") as f:
        for w in a.words.split(","):
            k, tries = have.get(w, 0), 0
            while k < a.per_word and tries < a.per_word * 6:
                tries += 1
                cue = rng.choice(CUES[w]); lo = rng.choice([10, 14, 18]); topic = rng.choice(TOPICS)
                try: t = ask(PROMPT.format(cue=cue, lo=lo, hi_=lo + 10, topic=topic), rng.randint(0, 10**9))
                except Exception as e: print("ollama error:", e, file=sys.stderr); time.sleep(3); continue
                if valid(t, w, cue):
                    f.write(json.dumps({"word": w, "cue": cue, "text": t}, ensure_ascii=False) + "\n"); f.flush(); k += 1
                    print(f"[{w} {k}/{a.per_word}] {t}", flush=True)
            total += k
    print("total", total)
