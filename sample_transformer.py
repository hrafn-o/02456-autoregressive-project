import torch
from protgen.models import build_model
from protgen.data import total_tokens, AA

BOS_ID = total_tokens.index("<BOS>")
EOS_ID = total_tokens.index("<EOS>")
PAD_ID = total_tokens.index("<PAD>")

model_type = "transformer"
seed = 0
checkpoint = f"results/models/{model_type}_seed{seed}.pt"


model = build_model(model_type)
model.load_state_dict(torch.load(checkpoint, map_location="cpu"))
model.eval()

torch.manual_seed(seed)


@torch.no_grad()
def sample(model, n, num_steps=128):
    model.eval()
    allowed = torch.zeros(len(total_tokens), dtype=torch.bool)
    allowed[[total_tokens.index(a) for a in AA] + [EOS_ID]] = True
    x = torch.full((n, 1), BOS_ID)
    for _ in range(num_steps):
        logits = model(x)[:, -1].masked_fill(~allowed, float("-inf"))
        x = torch.cat([x, torch.multinomial(logits.softmax(-1), 1)], dim=1)
    return x[:, 1:]

def decode(tokens):
    sequences = []
    for row in tokens.tolist():
        row = row[:row.index(EOS_ID)] if EOS_ID in row else row
        sequences.append("".join(total_tokens[t] for t in row))
    return sequences

import pandas as pd, os

os.makedirs("results/sequences", exist_ok=True)
path = f"results/sequences/{model_type}.csv"
sequences = decode(sample(model, 1000))
pd.DataFrame({"sequence": sequences}).to_csv(path, index=False)
print(f"wrote {len(sequences)} sequences to {path}")