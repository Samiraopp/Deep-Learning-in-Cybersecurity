# Network definitions, sequence encoding and batched scoring.
import torch, random
from torch import nn
from torch.nn.utils.rnn import pack_padded_sequence

# Fix the number of CPU threads.
torch.set_num_threads(4)


# Character CNN: embedding, width-5 convolution, max pooling, one logit.
class CNN(nn.Module):
    def __init__(self, n):
        super().__init__()
        self.emb = nn.Embedding(n, 32, padding_idx=0)
        # 128 filters, each looking at 5 neighbouring characters.
        self.conv = nn.Conv1d(32, 128, 5, padding=2)
        self.out = nn.Sequential(nn.Dropout(0.3), nn.Linear(128, 1))

    def forward(self, x, l):
        # Conv1d expects (batch, channels, length), hence the transpose.
        h = self.conv(self.emb(x).transpose(1, 2)).relu()
        # Padding positions are set to -1 so they never win the max pooling.
        return self.out(h.masked_fill(x[:, None, :] == 0, -1).amax(2)).flatten()


# Recurrent model that reads the event IDs of one block in order.
class GRU(nn.Module):
    def __init__(self, n):
        super().__init__()
        self.emb = nn.Embedding(n, 16, padding_idx=0)
        self.gru = nn.GRU(16, 64, batch_first=True)
        self.out = nn.Linear(64, 1)

    def forward(self, x, l):
        # Packing makes the GRU skip padding and stop at each true length.
        z = pack_padded_sequence(self.emb(x), l, batch_first=True, enforce_sorted=False)
        # The last hidden state summarises the sequence and gives one logit.
        return self.out(self.gru(z)[1][-1]).flatten()


# Map tokens to indices: 0 = padding, 1 = unknown; cut every row to L.
def encode(rows, v, L):
    x = torch.zeros(len(rows), L, dtype=torch.long)
    lengths = []
    for i, s in enumerate(rows):
        # An empty row becomes one unknown token so packing does not fail.
        ids = [v.get(k, 1) for k in s[:L]] or [1]
        x[i, : len(ids)] = torch.tensor(ids)
        lengths.append(len(ids))
    return x, torch.tensor(lengths)


@torch.no_grad()
# Return probabilities between 0 and 1, in batches of 256, without gradients.
def score(m, data):
    m.eval()
    return torch.cat(
        [m(x, l).sigmoid() for x, l in zip(*(t.split(256) for t in data))]
    ).numpy()
