"""
build_english_words.py -> lookup_tables/english_words.txt  (used by gold_rules.Lexicon to tell ALL-CAPS words from
abbreviations). The original file (73,604 lowercase words) had no recorded source; this rebuilds an equivalent list
from the MIT-licensed `english-words` package (pip install english-words).
"""
import os
from english_words import get_english_words_set
from rime.part3_reader.labeller import work_dir
H = work_dir()
os.makedirs(os.path.join(H, "lookup_tables"), exist_ok=True)
w = sorted(get_english_words_set(["gcide"], lower=True, alpha=True))
open(os.path.join(H, "lookup_tables", "english_words.txt"), "w", encoding="utf-8").write("\n".join(w) + "\n")
print(len(w), "words")
