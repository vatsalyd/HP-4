"""Shared model + data utils: MuRIL + char-CNN/script embeddings + CRF token labeller.

Labeller_v4 = this model trained by train_labeller_v2.py on mappings_v9_hi_ta.jsonl (Hindi + Tamil, 11 labels:
Abbrev Amount Date E Email H ID Name Num T Time).

Saved layout (save_labeller / load_labeller):
    <out>/config.json   {"label2id": {...}, "char2id": {...}}
    <out>/head.pt       char-CNN + script embeddings + MLP + CRF weights
    <out>/encoder/      MuRIL encoder + tokenizer (save_pretrained)
"""
import json, os
import torch, torch.nn as nn
from torchcrf import CRF
from transformers import AutoModel, AutoTokenizer

STRIP = ",.;:!?\"'"          # punctuation stripped from token edges (train + eval)
MAX_SUBWORDS, MAX_CHARS = 192, 24


def strip_tok(t):
    return t.strip(STRIP)


def prepare(rec):
    """-> (words, labels) ; label is None when the token has no gold label."""
    m = rec["mapping"]
    sm = {strip_tok(k): v for k, v in m.items() if strip_tok(k)}
    words, labels = [], []
    for raw in rec["text"].split():
        w = strip_tok(raw)
        if not w:
            continue
        words.append(w)
        labels.append(m.get(raw, sm.get(w)))
    return words, labels


def script_id(ch):
    o = ord(ch)
    if ch.isdigit(): return 3
    if ch.isalpha() and ch.isascii(): return 1 if ch.isupper() else 2
    if 0x0900 <= o <= 0x097F: return 5
    if ch.isalpha(): return 6
    return 4


def encode_batch(tok, batch_words, char2id):
    enc = tok(batch_words, is_split_into_words=True, truncation=True,
              max_length=MAX_SUBWORDS, padding=True, return_tensors="pt")
    kept = []
    for b in range(len(batch_words)):
        first = {}
        for ti, w in enumerate(enc.word_ids(b)):
            if w is not None and w not in first:
                first[w] = ti
        kept.append(sorted(first))
    W = max(1, max(len(k) for k in kept))
    B = len(batch_words)
    wf = torch.zeros(B, W, dtype=torch.long)
    wm = torch.zeros(B, W, dtype=torch.bool)
    ch = torch.zeros(B, W, MAX_CHARS, dtype=torch.long)
    sc = torch.zeros(B, W, MAX_CHARS, dtype=torch.long)
    for b, k in enumerate(kept):
        wid = enc.word_ids(b)
        pos = {}
        for ti, w in enumerate(wid):
            if w is not None and w not in pos:
                pos[w] = ti
        for i, w in enumerate(k):
            wf[b, i] = pos[w]; wm[b, i] = True
            for j, c in enumerate(batch_words[b][w][:MAX_CHARS]):
                ch[b, i, j] = char2id.get(c, 1)
                sc[b, i, j] = script_id(c)
    return dict(input_ids=enc["input_ids"], attention_mask=enc["attention_mask"],
                word_first=wf, word_mask=wm, chars=ch, scripts=sc), kept


class Labeller(nn.Module):
    def __init__(self, enc_path, num_labels, n_chars, char_dim=64, n_filters=64, drop=0.2):
        super().__init__()
        self.enc = AutoModel.from_pretrained(enc_path)
        H = self.enc.config.hidden_size
        self.cemb = nn.Embedding(n_chars, char_dim, padding_idx=0)
        self.semb = nn.Embedding(7, 16, padding_idx=0)
        self.convs = nn.ModuleList(
            [nn.Conv1d(char_dim + 16, n_filters, k, padding=k // 2) for k in (3, 5)])
        self.drop = nn.Dropout(drop)
        self.mlp = nn.Sequential(nn.Linear(H + 2 * n_filters, 384), nn.GELU(),
                                 nn.Dropout(drop), nn.Linear(384, num_labels))
        self.crf = CRF(num_labels, batch_first=True)

    def emissions(self, input_ids, attention_mask, word_first, word_mask, chars, scripts):
        h = self.enc(input_ids=input_ids, attention_mask=attention_mask).last_hidden_state
        wh = torch.gather(h, 1, word_first.unsqueeze(-1).expand(-1, -1, h.size(-1)))
        B, W, C = chars.shape
        x = torch.cat([self.cemb(chars), self.semb(scripts)], -1).view(B * W, C, -1).transpose(1, 2)
        cf = torch.cat([torch.relu(cv(x)).max(-1).values for cv in self.convs], -1).view(B, W, -1)
        return self.mlp(self.drop(torch.cat([wh, cf], -1))).float()

    def loss(self, batch, labels):
        em = self.emissions(**batch)
        return -self.crf(em, labels, mask=batch["word_mask"], reduction="mean")

    @torch.no_grad()
    def decode(self, batch):
        em = self.emissions(**batch)
        return self.crf.decode(em, mask=batch["word_mask"]), em


def save_labeller(model, tok, cfg, out):
    os.makedirs(out, exist_ok=True)
    model.enc.save_pretrained(os.path.join(out, "encoder"))
    tok.save_pretrained(os.path.join(out, "encoder"))
    head = {k: v for k, v in model.state_dict().items() if not k.startswith("enc.")}
    torch.save(head, os.path.join(out, "head.pt"))
    json.dump(cfg, open(os.path.join(out, "config.json"), "w"), ensure_ascii=False, indent=1)


def load_labeller(out, device):
    cfg = json.load(open(os.path.join(out, "config.json")))
    tok = AutoTokenizer.from_pretrained(os.path.join(out, "encoder"))
    m = Labeller(os.path.join(out, "encoder"), len(cfg["label2id"]), len(cfg["char2id"]) + 2)
    m.load_state_dict(torch.load(os.path.join(out, "head.pt"), map_location="cpu"), strict=False)
    return m.to(device).eval(), tok, cfg
