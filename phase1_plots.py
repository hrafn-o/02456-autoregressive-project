import os

import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

SETTINGS = ["control_real", "control_shuffled", "mlp", "transformer"]
PLDDT_SETTINGS = ["control_real", "mlp", "transformer"]
OUT = "results/figures"
MIN_REAL, MAX_REAL = 68, 127


def read_folded():
    frames = []
    for name in SETTINGS:
        df = pd.read_csv(f"results/eval/{name}/eval.csv")
        df["setting"] = name
        frames.append(df)
    return pd.concat(frames, ignore_index=True)


def read_summaries():
    frames = []
    for name in SETTINGS:
        df = pd.read_csv(f"results/eval/{name}/summary.csv")
        df["setting"] = name
        frames.append(df)
    return pd.concat(frames, ignore_index=True).set_index("setting")


def duplicates(folded):
    rows = []
    for name, group in folded.groupby("setting"):
        counts = group.sequence.value_counts()
        rows.append({"setting": name,
                     "n": len(group),
                     "unique": counts.size,
                     "frac_unique": counts.size / len(group),
                     "most_common": counts.iloc[0]})
    return pd.DataFrame(rows).set_index("setting")


def plot_lengths(folded, path):
    plt.figure(figsize=(8, 4))
    bins = range(0, 132, 4)
    for name in SETTINGS:
        lengths = folded[folded.setting == name].drop_duplicates("sequence").length
        plt.hist(lengths, bins=bins, density=True, histtype="step",
                 linewidth=2, label=name)
    plt.axvline(MIN_REAL, color="grey", linestyle="--")
    plt.axvline(MAX_REAL, color="grey", linestyle="--")
    plt.xlabel("length (residues)")
    plt.ylabel("density")
    plt.title("Length distributions (each distinct sequence counted once)")
    plt.legend()
    plt.tight_layout()
    plt.savefig(path, dpi=200)
    plt.close()


def plot_plddt(folded, path):
    plt.figure(figsize=(8, 4))
    for name in PLDDT_SETTINGS:
        g = folded[(folded.setting == name) & folded.mean_plddt.notna()]
        plt.scatter(g.length, g.mean_plddt, s=10, alpha=0.4, label=name)
    plt.axhline(70, color="grey", linestyle="--")
    plt.xlabel("length (residues)")
    plt.ylabel("mean pLDDT")
    plt.title("Shorter samples get higher pLDDT")
    plt.legend()
    plt.tight_layout()
    plt.savefig(path, dpi=200)
    plt.close()


os.makedirs(OUT, exist_ok=True)
folded = read_folded()

print("summary")
print(read_summaries().to_string(float_format=lambda v: f"{v:.3f}"))

print("\nduplicates")
print(duplicates(folded).to_string(float_format=lambda v: f"{v:.3f}"))

print("\nlength vs pLDDT")
for name, group in folded[folded.mean_plddt.notna()].groupby("setting"):
    print(f"{name:18s} corr = {group.length.corr(group.mean_plddt):.3f}  "
          f"median length {group.length.median():.0f}  "
          f"mean pLDDT {group.mean_plddt.mean():.1f}")

plot_lengths(folded, f"{OUT}/phase1_lengths.png")
plot_plddt(folded, f"{OUT}/phase1_plddt.png")
print(f"\nwrote figures to {OUT}")