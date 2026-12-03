import os
import time

import pandas as pd
import torch
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from protgen.data import FAMILIES, total_tokens
from protgen.models import build_model, FamilyClassifier

FAMILY = "HU"
WS = [0.0, 1.0, 2.0, 4.0, 8.0, 16.0, 32.0]
LAMBDAS = [0.0, 1.0, 2.0, 5.0]
FLIP_W = 1.0
MEASURE_COST = True

CFG_DIR = "results/cfg_structures"
CG_DIR = "results/guided_structures"
OUT = "results/figures"

BOS_ID = total_tokens.index("<BOS>")
EOS_ID = total_tokens.index("<EOS>")
IDS = {token: i for i, token in enumerate(total_tokens)}
LONGEST_PROTEIN = 127

device = "cuda" if torch.cuda.is_available() else "cpu"


def load_classifier(seed):
    model = FamilyClassifier(build_model("transformer"))
    model.load_state_dict(torch.load(f"results/models/classifier_transformer_seed{seed}.pt",
                                     map_location=device))
    return model.to(device).eval()


def read_sequences(path):
    column = pd.read_csv(path).sequence
    return column.fillna("").astype(str).tolist()


@torch.no_grad()
def predict_families(model, sequences):
    """The family the classifier assigns to each whole sequence."""
    predicted = []
    for sequence in sequences:
        tokens = [BOS_ID] + [IDS[c] for c in sequence[:LONGEST_PROTEIN]] + [EOS_ID]
        logits = model(torch.tensor([tokens], device=device))
        predicted.append(logits[0, -1].argmax().item())
    return predicted


def membership(model, sequences, target):
    predicted = predict_families(model, sequences)
    return sum(p == target for p in predicted) / len(predicted)


def lookup(summary, name, column):
    """One number from a summary.csv, or NaN when that set was never folded."""
    if name in summary.index:
        return summary.loc[name, column]
    return float("nan")


def sweep(classifier, prefix, values, summary, structures, label):
    """One row per guidance strength: membership, structure, length spread, memorisation."""
    rows = []
    for value in values:
        name = f"{prefix}{value:g}"
        sequences = read_sequences(f"results/sequences/{SEQ_NAMES[label](value)}")
        lengths = pd.Series([len(s) for s in sequences])
        same_set = structures[structures.set == name]
        rows.append({label: value,
                     "membership": membership(classifier, sequences, target),
                     "mean_plddt": lookup(summary, name, "mean_plddt"),
                     "same_fold": lookup(summary, name, "frac_same_fold_tm_gt0.5"),
                     "median_length": lengths.median(),
                     "sd_length": lengths.std(),
                     "memorised": (same_set.nearest_identity > 0.9).mean()
                                  if len(same_set) else float("nan")})
    return pd.DataFrame(rows).set_index(label)


SEQ_NAMES = {"w": lambda w: f"cfg_{FAMILY}_w{w:g}.csv",
             "lam": lambda l: f"guided_{FAMILY}_lam{l:g}.csv"}


def plot_saturation(cfg, path):
    fig, ax = plt.subplots(figsize=(7, 4.5))
    ax.plot(cfg.index, cfg.membership, "-o", color="tab:blue",
            label="classified HU (sequence level)")
    ax.plot(cfg.index, cfg.same_fold, "-s", color="tab:red",
            label="folds like HU (structure level)")
    ax.set_xscale("symlog", linthresh=1)
    ax.set_xlabel("guidance weight w")
    ax.set_ylabel("fraction")
    ax.set_ylim(0, 1.02)
    twin = ax.twinx()
    twin.plot(cfg.index, cfg.mean_plddt, "--^", color="grey", label="mean pLDDT")
    twin.set_ylabel("mean pLDDT")
    lines = ax.get_lines() + twin.get_lines()
    ax.legend(lines, [l.get_label() for l in lines], loc="lower left", fontsize=9)
    ax.set_title("The cheap metric saturates while the structures collapse")
    fig.tight_layout()
    fig.savefig(path, dpi=200)
    plt.close(fig)


def plot_methods(cg, cfg, path):
    fig, axes = plt.subplots(1, 2, figsize=(10, 4.2))
    series = [("classifier guidance", cg.index, cg, "tab:orange", "o"),
              ("classifier-free guidance", cfg.index + 1, cfg, "tab:blue", "s")]
    for ax, column, name in zip(axes, ["membership", "same_fold"],
                                ["classified HU", "folds like HU"]):
        for label, x, frame, colour, marker in series:
            ax.plot(x, frame[column], marker=marker, color=colour, label=label)
        ax.set_xlabel("$\\lambda = 1 + w$")
        ax.set_ylabel(f"fraction {name}")
        ax.set_ylim(0, 1.02)
        ax.set_xscale("symlog", linthresh=2)
        ax.legend(fontsize=9)
    fig.suptitle("The two methods on a common guidance scale")
    fig.tight_layout()
    fig.savefig(path, dpi=200)
    plt.close(fig)


os.makedirs(OUT, exist_ok=True)
target = FAMILIES.index(FAMILY)
classifier = load_classifier(1)          # the independent head, not the one CG steered with

cfg_summary = pd.read_csv(f"{CFG_DIR}/summary.csv", index_col="set")
cg_summary = pd.read_csv(f"{CG_DIR}/summary.csv", index_col="set")
cfg_structures = pd.read_csv(f"{CFG_DIR}/structures.csv")
cg_structures = pd.read_csv(f"{CG_DIR}/structures.csv")

cfg = sweep(classifier, "cfg_w", WS, cfg_summary, cfg_structures, "w")
cg = sweep(classifier, "lam", LAMBDAS, cg_summary, cg_structures, "lam")

print("classifier-free guidance")
print(cfg.to_string(float_format=lambda v: f"{v:.3f}"))
print("\nclassifier guidance")
print(cg.to_string(float_format=lambda v: f"{v:.3f}"))

real_sequences = read_sequences(f"results/sequences/control_real_{FAMILY}.csv")
real_lengths = pd.Series([len(s) for s in real_sequences])
print(f"\nreal {FAMILY}: median length {real_lengths.median():.0f}  "
      f"sd {real_lengths.std():.2f}  "
      f"mean pLDDT {lookup(cfg_summary, f'real_{FAMILY}', 'mean_plddt'):.1f}")

print(f"\nlabel flip at w={FLIP_W:g} (rows: asked for, columns: classified as)")
flip = {}
for asked in FAMILIES:
    sequences = read_sequences(f"results/sequences/cfg_{asked}_w{FLIP_W:g}.csv")
    predicted = predict_families(classifier, sequences)
    flip[asked] = pd.Series(predicted).map(dict(enumerate(FAMILIES))).value_counts()
flip = pd.DataFrame(flip).T.reindex(index=FAMILIES, columns=FAMILIES).fillna(0).astype(int)
print(flip.to_string())

cfg.to_csv("results/phase3_cfg.csv")
cg.to_csv("results/phase3_cg.csv")
flip.to_csv("results/phase3_label_flip.csv")

plot_saturation(cfg, f"{OUT}/phase3_saturation.png")
plot_methods(cg, cfg, f"{OUT}/phase3_methods.png")

if MEASURE_COST:
    from sample_cfg import sample_cfg
    from sample_guided import sample_guided

    conditional = build_model("conditional")
    conditional.load_state_dict(torch.load("results/models/conditional_seed0.pt",
                                           map_location=device))
    conditional = conditional.to(device).eval()
    guiding = load_classifier(0)

    n = 16
    start = time.perf_counter()
    sample_guided(guiding.backbone, guiding, target, 2.0, n)
    cg_seconds = (time.perf_counter() - start) / n

    start = time.perf_counter()
    sample_cfg(conditional, target, 1.0, n)
    cfg_seconds = (time.perf_counter() - start) / n

    print(f"\ncost per sequence ({device})")
    print(f"  classifier guidance      {cg_seconds:.3f} s   "
          f"({len(FAMILIES) and 21} predictor evaluations per token)")
    print(f"  classifier-free guidance {cfg_seconds:.3f} s   (2 forward passes per token)")
    print(f"  ratio                    {cg_seconds / cfg_seconds:.1f}x")

print(f"\nwrote figures to {OUT}")