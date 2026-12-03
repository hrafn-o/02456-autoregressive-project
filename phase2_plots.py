import os

import pandas as pd
import torch
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from torch.utils.data import DataLoader

from protgen.data import FAMILIES, ProteinDataset, total_tokens
from protgen.models import build_model, FamilyClassifier

MODEL = "transformer"
FAMILY = "HU"
LAMBDAS = [0.0, 1.0, 2.0, 5.0]
KS = [0, 1, 2, 3, 5, 10, 15, 20, 30, 40, 50, 60, 68]
CONFUSION_KS = [1, 10, 68]
SET_NAMES = {0.0: "lam0", 1.0: "lam1", 2.0: "lam2", 5.0: "lam5"}
STRUCT = "results/guided_structures/summary.csv"
OUT = "results/figures"

BOS_ID = total_tokens.index("<BOS>")
EOS_ID = total_tokens.index("<EOS>")
IDS = {token: i for i, token in enumerate(total_tokens)}
LONGEST_PROTEIN = 127

device = "cuda" if torch.cuda.is_available() else "cpu"


def load_classifier(seed):
    model = FamilyClassifier(build_model(MODEL))
    ckpt = f"results/models/classifier_{MODEL}_seed{seed}.pt"
    model.load_state_dict(torch.load(ckpt, map_location=device))
    return model.to(device).eval()


@torch.no_grad()
def predictions(model, loader):
    preds, labels, lengths = [], [], []
    for x, _, y, n in loader:
        preds.append(model(x.to(device)).argmax(-1).cpu())
        labels.append(y)
        lengths.append(n)
    return torch.cat(preds), torch.cat(labels), torch.cat(lengths)


def accuracy_table(pred, y, lengths):
    rows = []
    for k in KS:
        usable = lengths >= k
        row = {"k": k, "n": int(usable.sum()),
               "all": (pred[usable, k] == y[usable]).float().mean().item()}
        for i, family in enumerate(FAMILIES):
            pick = usable & (y == i)
            row[family] = (pred[pick, k] == i).float().mean().item()
        rows.append(row)
    return pd.DataFrame(rows).set_index("k")


def confusion(pred, y, k):
    true = pd.Series([FAMILIES[i] for i in y.tolist()], name="true")
    guess = pd.Series([FAMILIES[i] for i in pred[:, k].tolist()], name="predicted")
    return pd.crosstab(true, guess).reindex(index=FAMILIES, columns=FAMILIES, fill_value=0)


@torch.no_grad()
def membership(model, sequences, target):
    hits = 0
    for sequence in sequences:
        tokens = [BOS_ID] + [IDS[c] for c in sequence[:LONGEST_PROTEIN]] + [EOS_ID]
        logits = model(torch.tensor([tokens], device=device))
        hits += int(logits[0, -1].argmax().item() == target)
    return hits / len(sequences)


def plot_accuracy(acc, path):
    plt.figure(figsize=(8, 4))
    plt.plot(acc.index, acc["all"], marker="o", linewidth=2.5,
             color="black", label="all families")
    for family in FAMILIES:
        plt.plot(acc.index, acc[family], marker=".", linewidth=1.5, label=family)
    plt.axhline(1 / len(FAMILIES), color="grey", linestyle="--")
    plt.text(KS[-1], 1 / len(FAMILIES) + 0.02, "chance", ha="right",
             fontsize=8, color="grey")
    plt.xlabel("residues observed")
    plt.ylabel("accuracy")
    plt.ylim(0, 1.02)
    plt.title("Classifier accuracy vs. residues observed")
    plt.legend()
    plt.tight_layout()
    plt.savefig(path, dpi=200)
    plt.close()


def plot_tradeoff(points, real_plddt, path):
    plt.figure(figsize=(6, 5))
    plt.plot(points.membership_seed1, points.mean_plddt, "-o", color="tab:blue")
    for lam, row in points.iterrows():
        plt.annotate(f"$\\lambda$={lam:g}", (row.membership_seed1, row.mean_plddt),
                     textcoords="offset points", xytext=(8, 4), fontsize=9)
    plt.axhline(real_plddt, color="grey", linestyle="--")
    plt.text(points.membership_seed1.min(), real_plddt + 0.5,
             f"real {FAMILY} proteins", fontsize=8, color="grey")
    plt.xlabel(f"fraction classified {FAMILY} (independent head)")
    plt.ylabel("mean pLDDT")
    plt.title(f"Classifier guidance towards {FAMILY}: membership vs. mean pLDDT")
    plt.tight_layout()
    plt.savefig(path, dpi=200)
    plt.close()


os.makedirs(OUT, exist_ok=True)
target = FAMILIES.index(FAMILY)

test_loader = DataLoader(ProteinDataset("data/test.csv"), batch_size=64, shuffle=False)
guiding = load_classifier(0)
independent = load_classifier(1)

pred, y, lengths = predictions(guiding, test_loader)

acc = accuracy_table(pred, y, lengths)
print("accuracy against observed context")
print(acc.to_string(float_format=lambda v: f"{v:.3f}"))
acc.to_csv("results/phase2_prefix_accuracy.csv")

for k in CONFUSION_KS:
    print(f"\nconfusion matrix at {k} residues observed")
    print(confusion(pred, y, k).to_string())

rows = []
for lam in LAMBDAS:
    sequences = pd.read_csv(f"results/sequences/guided_{FAMILY}_lam{lam:g}.csv").sequence
    sequences = sequences.fillna("").astype(str).tolist()
    lengths_lam = pd.Series([len(s) for s in sequences])
    rows.append({"lam": lam,
                 "membership_seed0": membership(guiding, sequences, target),
                 "membership_seed1": membership(independent, sequences, target),
                 "median_length": lengths_lam.median(),
                 "sd_length": lengths_lam.std()})
points = pd.DataFrame(rows).set_index("lam")

struct = pd.read_csv(STRUCT, index_col="set")
for column in ["mean_plddt", "frac_same_fold_tm_gt0.5"]:
    points[column] = [struct.loc[SET_NAMES[lam], column] for lam in points.index]

print("\nguided generation")
print(points.to_string(float_format=lambda v: f"{v:.3f}"))
points.to_csv("results/phase2_guidance.csv")

plot_accuracy(acc, f"{OUT}/phase2_accuracy.png")
plot_tradeoff(points, struct.loc[f"real_{FAMILY}", "mean_plddt"],
              f"{OUT}/phase2_tradeoff.png")
print(f"\nwrote figures to {OUT}")