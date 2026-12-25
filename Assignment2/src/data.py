# Shared data loading, splitting and metric helpers for both detectors.
import numpy as np, pandas as pd, re
from pathlib import Path
from sklearn.model_selection import GroupShuffleSplit, train_test_split
from sklearn.metrics import *


# Load PhiUSIIL and return train, validation and test frames with no shared domains.
def urls():
    # Keep only the three columns used; the file is expected in the parent folder.
    d = pd.read_csv(
        next(Path("..").glob("PhiUSIIL*.csv")),
        usecols=["URL", "Domain", "label"],
        keep_default_na=False,
    )
    # The source file uses 1 = legitimate, so invert to 1 = phishing.
    d.label = 1 - d.label
    # Lower-case domains so that case variants fall into the same group.
    d.Domain = d.Domain.str.lower()
    # Simple surface features used to look for shortcuts.
    d["length"] = d.URL.str.len()
    d["https"] = d.URL.str.startswith("https://")
    d["www"] = d.URL.str.contains("www.", regex=False)
    print(
        len(d),
        d.Domain.nunique(),
        d.groupby("label").agg(
            {"length": ["size", "mean"], "https": "mean", "www": "mean"}
        ),
    )

    # Group split: every URL of one domain lands on the same side.
    def split(d, size):
        a, b = next(
            GroupShuffleSplit(1, test_size=size, random_state=42).split(
                d, groups=d.Domain
            )
        )
        return d.iloc[a], d.iloc[b]

    # 70% train, then the remaining 30% of domains is halved into validation and test.
    a, b = split(d, 0.30)
    b, c = split(b, 0.5)
    # Row counts and pairwise shared domains, which must all be zero.
    print(
        len(a),
        len(b),
        len(c),
        [len(set(x.Domain) & set(y.Domain)) for x, y in [(a, b), (a, c), (b, c)]],
    )
    return a, b, c


# Return the score cut-off with the highest F1 on the validation split.
def threshold(y, p):
    a, b, t = precision_recall_curve(y, p)
    # The last precision/recall point has no threshold, so it is dropped.
    return float(t[np.argmax((2 * a * b / (a + b + 1e-12))[:-1])])


# Print PR-AUC, F1, precision, recall, FPR and confusion counts at cut-off t.
def metrics(y, p, t):
    h = p >= t
    tn, fp, fn, tp = confusion_matrix(y, h, labels=[0, 1]).ravel()
    print(
        "AP F1 precision recall FPR threshold | TN FP FN TP",
        *[
            round(float(v), 6)
            for v in [
                average_precision_score(y, p),
                f1_score(y, h),
                precision_score(y, h),
                recall_score(y, h),
                fp / (fp + tn),
                t,
            ]
        ],
        "|",
        tn,
        fp,
        fn,
        tp
    )
    return dict(AP=average_precision_score(y, p), F1=f1_score(y, h), Precision=precision_score(y, h),
                Recall=recall_score(y, h), FPR=fp / (fp + tn), Cutoff=t, TN=int(tn), FP=int(fp), FN=int(fn), TP=int(tp))


# Load HDFS block traces, sample 150,000 blocks and split them by block.
def logs():
    root = Path("../preprocessed")
    d = pd.read_csv(root / "Event_traces.csv", usecols=["BlockId", "Features"]).merge(
        pd.read_csv(root / "anomaly_label.csv"), on="BlockId", validate="one_to_one"
    )
    # 1 = anomaly, 0 = normal.
    d["label"] = d.Label.map({"Normal": 0, "Anomaly": 1})

    # Stratified split keeps the anomaly rate equal in every part (seed 42).
    def split(d, n):
        return train_test_split(d, train_size=n, stratify=d.label, random_state=42)

    d, _ = split(d, 150000)
    # Turn the Features text into a tuple of event IDs such as E5, E22.
    d["events"] = d.Features.map(lambda s: tuple(re.findall(r"E\d+", s)))
    d["length"] = d.events.map(len)
    print(
        d.label.value_counts(),
        d.length.quantile([0.5, 0.95, 1]),
        len(set(k for s in d.events for k in s)),
    )
    # 105,000 train, 22,500 validation and 22,500 test blocks.
    a, r = split(d, 105000)
    b, c = split(r, 22500)
    # Mark test blocks whose exact event sequence already occurs in train.
    seen = set(a.events)
    c = c.copy()
    c["seen"] = c.events.map(lambda s: s in seen)
    print(c.seen.value_counts())
    return a, b, c
