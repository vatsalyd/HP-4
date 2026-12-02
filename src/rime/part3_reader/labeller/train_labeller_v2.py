"""Fine-tune MuRIL+charCNN+CRF labeller. Dev set is NOT used here (only a 5% split of train for checkpointing).

Labeller_v4 was trained with exactly this script:
    python train_labeller_v2.py --train mappings_v9_hi_ta.jsonl --out Labeller_v4
(5 epochs, bs 16, lr 3e-5 encoder / 1e-3 head, 5% val split, casing augmentation 0.5; ~25 min on a 12 GB GPU,
 peak ~4.5 GiB; best val token acc 0.9982 on 35,200 rows.)

--muril accepts a local folder or the Hugging Face id google/muril-base-cased (downloaded on first use).
"""
import argparse, json, logging, os, random, subprocess, sys, time
import torch
from torch.utils.data import DataLoader
from transformers import AutoTokenizer, get_linear_schedule_with_warmup
from rime.part3_reader.labeller.labeller_model import *
from rime.part3_reader.labeller import work_dir

HERE = work_dir()
ap = argparse.ArgumentParser()
ap.add_argument("--train", default=os.path.join(HERE, "mappings_v9_hi_ta.jsonl"))
ap.add_argument("--muril", default=(os.path.join(HERE, "muril-base-cased")
                                    if os.path.isdir(os.path.join(HERE, "muril-base-cased")) else "google/muril-base-cased"))
ap.add_argument("--out", default=os.path.join(HERE, "Labeller_v4"))
ap.add_argument("--epochs", type=int, default=5)
ap.add_argument("--bs", type=int, default=16)
ap.add_argument("--lr", type=float, default=3e-5)
ap.add_argument("--head_lr", type=float, default=1e-3)
ap.add_argument("--val_frac", type=float, default=0.05)
ap.add_argument("--seed", type=int, default=42)
ap.add_argument("--aug", type=float, default=0.5)
a = ap.parse_args()

os.makedirs(a.out, exist_ok=True)
logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s",
                    handlers=[logging.FileHandler(os.path.join(a.out, "train.log")), logging.StreamHandler(sys.stdout)])
log = logging.info
random.seed(a.seed); torch.manual_seed(a.seed)
dev = torch.device("cuda")


def gpu_stat():
    try:
        r = subprocess.check_output(["nvidia-smi", "--query-gpu=utilization.gpu,memory.used,temperature.gpu",
                                     "--format=csv,noheader"], text=True).strip()
        return r
    except Exception:
        return "n/a"


recs = [json.loads(l) for l in open(a.train, encoding="utf-8") if l.strip()]
data, skipped = [], 0
for r in recs:
    w, l = prepare(r)
    if not w or any(x is None for x in l):
        skipped += 1; continue
    data.append((w, l))
labels = sorted({x for _, l in data for x in l})
label2id = {l: i for i, l in enumerate(labels)}
chars = sorted({c for w, _ in data for t in w for c in t})
char2id = {c: i + 2 for i, c in enumerate(chars)}
log(f"rows={len(recs)} used={len(data)} skipped(unlabelled tokens)={skipped} labels={label2id}")
random.shuffle(data)
nv = max(1, int(len(data) * a.val_frac))
val, trn = data[:nv], data[nv:]
log(f"train={len(trn)} val={len(val)}")

tok = AutoTokenizer.from_pretrained(a.muril)
model = Labeller(a.muril, len(label2id), len(char2id) + 2).to(dev)


def augment(w, l):
    """Break the capitalised->Name shortcut: E/H/T words get title-cased (sentence start often, elsewhere rarely)
    or lowercased; Name/Abbrev/ID etc. are left alone except Names are never lowercased."""
    w = list(w)
    for i, (t, y) in enumerate(zip(w, l)):
        if y in ("E", "H", "T") and t.isalpha() and t.islower() and len(t) > 1:
            if random.random() < (a.aug if i == 0 else a.aug * 0.15):
                w[i] = t.capitalize()
        elif y == "E" and t[:1].isupper() and t[1:].islower() and random.random() < a.aug * 0.3:
            w[i] = t.lower()
    return w, l


def collate_train(items):
    return collate([augment(w, l) for w, l in items])


def collate(items):
    b, kept = encode_batch(tok, [w for w, _ in items], char2id)
    W = b["word_mask"].size(1)
    y = torch.zeros(len(items), W, dtype=torch.long)
    for i, (_, l) in enumerate(items):
        for j, k in enumerate(kept[i]):
            y[i, j] = label2id[l[k]]
    return b, y


tl = DataLoader(trn, batch_size=a.bs, shuffle=True, collate_fn=collate_train)
vl = DataLoader(val, batch_size=32, collate_fn=collate)
enc_p = [p for n, p in model.named_parameters() if n.startswith("enc.")]
head_p = [p for n, p in model.named_parameters() if not n.startswith("enc.")]
opt = torch.optim.AdamW([{"params": enc_p, "lr": a.lr}, {"params": head_p, "lr": a.head_lr}], weight_decay=0.01)
total = len(tl) * a.epochs
sch = get_linear_schedule_with_warmup(opt, int(0.06 * total), total)
scaler = torch.cuda.amp.GradScaler()
cfg = dict(label2id=label2id, char2id=char2id)


def to_dev(b): return {k: v.to(dev) for k, v in b.items()}


def validate():
    model.eval(); ok = n = 0
    for b, y in vl:
        b = to_dev(b)
        with torch.autocast("cuda", dtype=torch.float16):
            pred, _ = model.decode(b)
        for i, p in enumerate(pred):
            for j, pl in enumerate(p):
                ok += int(pl == y[i, j].item()); n += 1
    return ok / max(n, 1)


best = -1; t_start = time.time(); c_start = time.process_time()
for ep in range(1, a.epochs + 1):
    model.train(); t0, c0 = time.time(), time.process_time()
    g0 = torch.cuda.Event(enable_timing=True); g1 = torch.cuda.Event(enable_timing=True)
    g0.record(); run = 0.0
    for step, (b, y) in enumerate(tl, 1):
        b, y = to_dev(b), y.to(dev)
        with torch.autocast("cuda", dtype=torch.float16):
            loss = model.loss(b, y)
        opt.zero_grad(set_to_none=True)
        scaler.scale(loss).backward()
        scaler.unscale_(opt); torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        scaler.step(opt); scaler.update(); sch.step()
        run += loss.item()
        if step % 100 == 0:
            log(f"ep{ep} step{step}/{len(tl)} loss={run/100:.4f} gpu[util%,MiB,C]={gpu_stat()}"); run = 0.0
    g1.record(); torch.cuda.synchronize()
    acc = validate()
    log(f"== epoch {ep} val_token_acc={acc:.4f} | wall={time.time()-t0:.0f}s cpu={time.process_time()-c0:.0f}s "
        f"gpu_kernel={g0.elapsed_time(g1)/1000:.0f}s peak_mem={torch.cuda.max_memory_allocated()/2**30:.2f}GiB")
    if acc > best:
        best = acc; save_labeller(model, tok, cfg, a.out); log(f"saved best -> {a.out} (val acc {acc:.4f})")
log(f"DONE best_val={best:.4f} total_wall={time.time()-t_start:.0f}s total_cpu={time.process_time()-c_start:.0f}s")
