"""Run the frozen Part 2 baseline runner unchanged, with one load-time fix for the pinned stack.

transformers 4.46.1 has no sdpa for T5EncoderModel (Parler's text encoder), so the runner's
attn_implementation="sdpa" fails at load. This maps it to what the approved Week-1 baseline used
(baselines/week1/reproduction/notebooks/synthesize_dev.py): decoder sdpa, text encoder eager.
usage: python -B parler_attn_shim.py <runner.py> <runner args...>"""
import runpy
import sys

from parler_tts import ParlerTTSForConditionalGeneration as P

_orig = P.from_pretrained.__func__


def _from_pretrained(cls, *a, **k):
    if k.get("attn_implementation") == "sdpa":
        k["attn_implementation"] = {"decoder": "sdpa", "text_encoder": "eager"}
        print("shim: attn_implementation decoder=sdpa text_encoder=eager (Week-1 setting)", flush=True)
    return _orig(cls, *a, **k)


P.from_pretrained = classmethod(_from_pretrained)
sys.argv = sys.argv[1:]
runpy.run_path(sys.argv[0], run_name="__main__")
