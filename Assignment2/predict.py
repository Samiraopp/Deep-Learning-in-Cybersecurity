# Live scoring tool: python predict.py input.csv output.csv
import sys
from pathlib import Path

# the model code lives in src/
sys.path.insert(0, str(Path(__file__).parent / "src"))
from models import *
import pandas as pd, sys, re
from pathlib import Path


# Load a checkpoint: weights, vocabulary, length L and validation threshold t.
def load(name):
    # Model files are found next to this script, whatever the current folder is.
    d = torch.load(Path(__file__).parent / "checkpoints" / (name + ".pt"), map_location="cpu", weights_only=True)
    m = (CNN if name == "cnn" else GRU)(len(d["v"]) + 2)
    m.load_state_dict(d["weights"])
    return m, d


# Return the score (0 to 1) and the alert flag (0 or 1) for every row.
def predict(rows, name):
    m, d = load(name)
    p = score(m, encode(rows, d["v"], d["L"]))
    return p, (p >= d["t"]).astype(int)


# A url column selects the CNN, an events column selects the GRU.
if __name__ == "__main__":
    df = pd.read_csv(sys.argv[1], keep_default_na=False)
    if "url" in df:
        rows, name = df.url.astype(str), "cnn"
    elif "events" in df:
        rows, name = [re.findall(r"E\d+", str(s)) for s in df.events], "gru"
    else:
        raise ValueError("Expected url or events")
    # Keep all input columns and add score and alert.
    df["score"], df["alert"] = predict(rows, name)
    df.to_csv(sys.argv[2], index=False)
    print(df.head().to_string(index=False))
