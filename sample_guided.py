
import os
import random
import numpy as np
import pandas as pd
import torch
from protgen.data import AA, FAMILIES, total_tokens
from protgen.models import build_model, FamilyClassifier

MODEL = "transformer"
SEED = 0
FAMILY = "HU"                 
LAMBDAS = [0.0, 1.0, 2.0, 5.0]
NUM_SEQUENCES = 250        
BATCH_SIZE = 1024     
LONGEST_PROTEIN = 127

CKPT = f"results/models/classifier_{MODEL}_seed{SEED}.pt"
OUT_DIR = "results/sequences"
IDS = {token: i for i, token in enumerate(total_tokens)}
BOS_ID = total_tokens.index("<BOS>")
EOS_ID = total_tokens.index("<EOS>")

device = "cuda" if torch.cuda.is_available() else "cpu"

ALLOWED = torch.zeros(len(total_tokens), dtype=torch.bool, device=device)
ALLOWED[[total_tokens.index(a) for a in AA] + [EOS_ID]] = True
CANDIDATES = ALLOWED.nonzero(as_tuple=True)[0]     # the 21 legal token ids



def decode(tokens):
    """[n, L] sampled ids -> residue strings, cut at the first <EOS>."""
    sequences = []
    for row in tokens.tolist():
        row = row[:row.index(EOS_ID)] if EOS_ID in row else row
        sequences.append("".join(total_tokens[t] for t in row))
    return sequences


@torch.no_grad()
def sample_guided(generator, classifier, target, lam, n, num_steps=128):
    """Ancestral sampling under Eq. (9). lam = 0 is plain sampling."""
    generator.eval()
    classifier.eval()
    K = len(CANDIDATES)

    x = torch.full((n, 1), BOS_ID, device=device)
    for _ in range(num_steps):
        generative = generator(x)[:, -1].log_softmax(-1)    # [n, 23]

        if lam == 0:
            guidance = torch.zeros(n, K, device=device)
        else:
            extended = torch.cat([x.repeat_interleave(K, 0),
                                  CANDIDATES.repeat(n).unsqueeze(1)], dim=1)
            scored = []
            for i in range(0, len(extended), BATCH_SIZE):
                out = classifier(extended[i:i + BATCH_SIZE])[:, -1]
                scored.append(out.log_softmax(-1)[:, target])
            guidance = torch.cat(scored).view(n, len(CANDIDATES))

        scores = torch.full_like(generative, float("-inf"))
        scores[:, CANDIDATES] = generative[:, CANDIDATES] + lam * guidance
        x = torch.cat([x, torch.multinomial(scores.softmax(-1), 1)], dim=1)
    return decode(x[:, 1:])


@torch.no_grad()
def predicted_membership(classifier, sequences, target):
    hits = 0
    for sequence in sequences:
        sequence = sequence[:LONGEST_PROTEIN]       # a sample that never emitted <EOS>
        tokens = [BOS_ID] + [IDS[c] for c in sequence] + [EOS_ID]
        logits = classifier(torch.tensor([tokens], device=device))
        if logits[0, -1].argmax().item() == target:
            hits += 1
    return hits / len(sequences)


if __name__ == "__main__":
    os.makedirs(OUT_DIR, exist_ok=True)

    classifier = FamilyClassifier(build_model(MODEL))
    classifier.load_state_dict(torch.load(CKPT, map_location=device))
    classifier = classifier.to(device).eval()
    generator = classifier.backbone

    target = FAMILIES.index(FAMILY)
    print(f"guiding towards {FAMILY} (class {target}), {NUM_SEQUENCES} sequences per lambda, "
          f"device={device}")
    
    for lam in LAMBDAS:
        random.seed(SEED); np.random.seed(SEED); torch.manual_seed(SEED)
        sequences = sample_guided(generator, classifier, target, lam, NUM_SEQUENCES)

        path = f"{OUT_DIR}/guided_{FAMILY}_lam{lam:g}.csv"
        pd.DataFrame({"sequence": sequences}).to_csv(path, index=False)

        lengths = pd.Series([len(s) for s in sequences])
        in_range = ((lengths >= 68) & (lengths <= 127)).mean()
        print(f"lambda {lam:>4g}  predicted {FAMILY} "
              f"{predicted_membership(classifier, sequences, target):.3f}  "
              f"median length {lengths.median():5.1f}  in range {in_range:.2f}  -> {path}")
