
import os
import random
import numpy as np
import pandas as pd
import torch
from protgen.data import AA, FAMILIES, total_tokens
from protgen.models import build_model, FamilyClassifier
from protgen.models.conditional import NULL

MODEL = "conditional"
SEED = 0
#FAMILY = "HU"
FAMILY = "HPr"
#WS = [0.0, 1.0, 2.0, 4.0, 8.0, 16.0, 32.0]
WS = [1.0]
NUM_SEQUENCES = 250
CKPT = f"results/models/{MODEL}_seed{SEED}.pt"
OUT_DIR = "results/sequences"


BOS_ID = total_tokens.index("<BOS>")
EOS_ID = total_tokens.index("<EOS>")

device = "cuda" if torch.cuda.is_available() else "cpu"

ALLOWED = torch.zeros(len(total_tokens), dtype=torch.bool, device=device)
ALLOWED[[total_tokens.index(a) for a in AA] + [EOS_ID]] = True
CANDIDATES = ALLOWED.nonzero(as_tuple=True)[0]     # the 21 legal token ids



def decode(tokens):
    sequences = []
    for row in tokens.tolist():
        row = row[:row.index(EOS_ID)] if EOS_ID in row else row
        sequences.append("".join(total_tokens[t] for t in row))
    return sequences


@torch.no_grad()
def sample_cfg(model, target, w, n, num_steps=128):
    """Eq. (12)."""
    model.eval()
    y_cond = torch.full((n,), target, device=device)
    y_null = torch.full((n,), NULL, device=device)

    x = torch.full((n, 1), BOS_ID, device=device)
    for _ in range(num_steps):
        cond = model(x, y_cond)[:, -1].log_softmax(-1)
        if w == 0:
            scores = cond
        else:
            uncond = model(x, y_null)[:, -1].log_softmax(-1)
            scores = (1 + w) * cond - w * uncond
        scores = scores.masked_fill(~ALLOWED, float("-inf"))
        x = torch.cat([x, torch.multinomial(scores.softmax(-1), 1)], dim=1)
    return decode(x[:, 1:])



if __name__ == "__main__":
    os.makedirs(OUT_DIR, exist_ok=True)
    
    model = build_model(MODEL)
    model.load_state_dict(torch.load(CKPT, map_location=device))
    model = model.to(device).eval()

    target = FAMILIES.index(FAMILY)
    print(f"guiding towards {FAMILY} (class {target}), {NUM_SEQUENCES} sequences per lambda, "
          f"device={device}")
    
    for w in WS:
        torch.manual_seed(SEED)      # same noise every w, so only guidance differs
        sequences = sample_cfg(model, target, w, NUM_SEQUENCES)

        path = f"{OUT_DIR}/cfg_{FAMILY}_w{w:g}.csv"
        pd.DataFrame({"sequence": sequences}).to_csv(path, index=False)
