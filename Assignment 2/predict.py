"""Score new data with the trained detectors (team Deez, DLC Assignment 2).

    python predict.py input.csv output.csv

The input needs a column "url" (scored by the character CNN) or a column "events" such as "E5 E22 E5" (scored by the LSTM).
The output has the same rows plus: score (0 to 1, 1 = phishing / anomaly) and alert (1 if score >= validation threshold).
URLs are only read as text. Nothing is opened or resolved.
"""
import re, sys
from pathlib import Path
import numpy as np, pandas as pd, torch, torch.nn as nn
from torch.nn.utils.rnn import pack_padded_sequence

MODELS = Path(__file__).resolve().parent / "models"


class CharCNN(nn.Module):                                   # same class as in part1_phishing.ipynb
    def __init__(self, V, emb=32, filters=128, k=5, drop=0.3):
        super().__init__()
        self.emb = nn.Embedding(V, emb, padding_idx=0)
        self.conv = nn.Conv1d(emb, filters, kernel_size=k)
        self.drop = nn.Dropout(drop)
        self.fc = nn.Linear(filters, 1)

    def forward(self, x):
        h = torch.relu(self.conv(self.emb(x).transpose(1, 2)))
        return self.fc(self.drop(h.max(dim=2).values)).squeeze(1)


class LogRNN(nn.Module):                                    # same class as in part2_logs.ipynb
    def __init__(self, V, emb=16, hidden=64, cell="LSTM"):
        super().__init__()
        self.emb = nn.Embedding(V, emb, padding_idx=0)
        self.rnn = getattr(nn, cell)(emb, hidden, batch_first=True)
        self.fc = nn.Linear(hidden, 1)

    def forward(self, x, lengths):
        packed = pack_padded_sequence(self.emb(x), lengths.cpu(), batch_first=True, enforce_sorted=False)
        _, h = self.rnn(packed)
        h = h[0] if isinstance(h, tuple) else h
        return self.fc(h[-1]).squeeze(1)


def encode(token_lists, vocab, L):
    """Tokens -> numbers. 0 = padding, 1 = token never seen in training. Keeps the first L tokens."""
    M = np.zeros((len(token_lists), L), dtype=np.int64)
    n = np.ones(len(token_lists), dtype=np.int64)
    for r, toks in enumerate(token_lists):
        ids = [vocab.get(t, 1) for t in toks[:L]]
        M[r, :len(ids)] = ids
        n[r] = max(len(ids), 1)
    return torch.from_numpy(M), torch.from_numpy(n)


@torch.no_grad()
def score_urls(urls):
    ck = torch.load(MODELS / "cnn_url.pt", weights_only=True)
    model = CharCNN(ck["V"]); model.load_state_dict(ck["state"]); model.eval()
    X, _ = encode([str(u).strip() for u in urls], ck["stoi"], ck["L"])
    s = torch.cat([torch.sigmoid(model(X[i:i + 4096])) for i in range(0, len(X), 4096)]).numpy()
    return s, ck["threshold"]


@torch.no_grad()
def score_events(rows):
    ck = torch.load(MODELS / "rnn_logs.pt", weights_only=True)
    model = LogRNN(ck["V"], cell=ck["cell"]); model.load_state_dict(ck["state"]); model.eval()
    toks = [re.findall(r"E\d+", str(r)) for r in rows]      # accepts "E5 E22" and "[E5,E22]"
    X, n = encode(toks, ck["etoi"], ck["L"])
    s = torch.cat([torch.sigmoid(model(X[i:i + 4096], n[i:i + 4096])) for i in range(0, len(X), 4096)]).numpy()
    return s, ck["threshold"]


def main(src, dst):
    df = pd.read_csv(src, encoding="utf-8-sig", keep_default_na=False)
    if df.empty:
        sys.exit("The input file has no rows.")
    names = {c.strip().lower(): c for c in df.columns}
    if "url" in names:
        kind, (score, thr) = "url -> character CNN", score_urls(df[names["url"]])
    elif "events" in names:
        kind, (score, thr) = "events -> LSTM", score_events(df[names["events"]])
    else:
        sys.exit(f'The input needs a column "url" or "events", found: {list(df.columns)}')
    df["score"] = np.round(score.astype(float), 6)
    df["alert"] = (score >= thr).astype(int)
    df.to_csv(dst, index=False, encoding="utf-8")
    print(f"{kind} | threshold {thr:.4f} | rows {len(df)} | alerts {int(df.alert.sum())} | saved {dst}")


if __name__ == "__main__":
    if len(sys.argv) != 3:
        sys.exit("usage: python predict.py input.csv output.csv")
    main(sys.argv[1], sys.argv[2])
