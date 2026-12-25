# Training loop shared by the CNN and the GRU: python train.py cnn|gru
from data import *
from models import *
import sys, json


# Train on a, select the epoch and threshold on validation b.
def train(a, b, col, name, cls):
    # Fix all random seeds.
    random.seed(42)
    np.random.seed(42)
    torch.manual_seed(42)
    # Vocabulary comes from the training split only.
    v = {k: i + 2 for i, k in enumerate(sorted(set(k for s in a[col] for k in s)))}
    # Maximum length is the 95th percentile of training lengths.
    L = int(np.ceil(a.length.quantile(0.95)))
    m = cls(len(v) + 2)
    # Report length, vocabulary size and trainable parameters.
    print(name, L, len(v), sum(p.numel() for p in m.parameters()))
    x, l = encode(a[col], v, L)
    val = encode(b[col], v, L)
    y = torch.tensor(a.label.values, dtype=torch.float)
    # Weight positives by negatives/positives to counter class imbalance.
    loss = nn.BCEWithLogitsLoss(pos_weight=(len(y) - y.sum()) / y.sum())
    opt = torch.optim.Adam(m.parameters(), lr=0.001)
    best = -1
    history = []
    # At most 10 epochs.
    for epoch in range(1, 11):
        m.train()
        total = 0
        # One shuffled pass over train in batches of 256.
        for idx in torch.randperm(len(x)).split(256):
            opt.zero_grad()
            error = loss(m(x[idx], l[idx]), y[idx])
            error.backward()
            opt.step()
            total += error.item() * len(idx)
        # Validation PR-AUC drives model selection.
        p = score(m, val)
        ap = float(average_precision_score(b.label, p))
        history.append([epoch, total / len(y), ap])
        print(*history[-1])
        # Save the best checkpoint with its vocabulary, length and threshold.
        if ap > best:
            best, at = ap, epoch
            torch.save(
                dict(weights=m.state_dict(), v=v, L=L, t=threshold(b.label, p)),
                "checkpoints/" + name + ".pt",
            )
        # Early stopping with patience 2.
        elif epoch - at >= 2:
            break
    json.dump(history, open("results/" + name + ".json", "w"))


if __name__ == "__main__":
    # Only train and validation are passed in; test is never used here.
    if sys.argv[1] == "cnn":
        train(*urls()[:2], "URL", "cnn", CNN)
    else:
        train(*logs()[:2], "events", "gru", GRU)
