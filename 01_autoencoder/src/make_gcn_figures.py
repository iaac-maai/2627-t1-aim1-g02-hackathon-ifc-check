"""Figures for the deployed GCN graph autoencoder (the model the server uses).

Evaluates the saved best checkpoint (data/gcn_autoencoder.pt) on the IFC test graphs,
with the same rules as ifcautoencoder.ipynb section 9, and writes:

    figures/gcn_01_training.png    train / validation Chamfer loss per epoch
    figures/gcn_02_scores.png      score histogram normal vs unusual + threshold, ROC curve
    figures/gcn_03_similarity.png  query elements and their 5 most similar test elements

No training. Needs data/ifc_graphs/{val,test}.pt and data/gcn_autoencoder.pt.
Run from the repo root:
    python 01_autoencoder/src/make_gcn_figures.py
"""
import json
import re
import sys
import warnings
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from sklearn.metrics import pairwise_distances, roc_auc_score, roc_curve

warnings.filterwarnings("ignore", message=".*torch.jit.script.*")
ROOT = Path(__file__).resolve().parents[1]          # 01_autoencoder/
REPO = ROOT.parent
sys.path.insert(0, str(ROOT / "src"))
from torch_geometric.loader import DataLoader  # noqa: E402
from graph_autoencoder import GraphAutoencoder, LazyGraphDataset, chamfer_distance  # noqa: E402

FIG = ROOT / "figures"
DATA = REPO / "data"
ANOMALY_CLASSES = {"IfcStair", "IfcRailing"}
NORMAL_C, UNUSUAL_C = "#257de0", "#f47230"          # blue = normal, orange = unusual
INK, INK2, GRID = "#191919", "#666666", "#e6e6e6"
plt.rcParams.update({"font.size": 10, "axes.edgecolor": INK2, "axes.labelcolor": INK,
                     "xtick.color": INK2, "ytick.color": INK2, "axes.spines.top": False,
                     "axes.spines.right": False})

split = pd.read_csv(ROOT / "splits" / "ifc_split.csv")
class_of = dict(zip(split["object_id"], split["ifc_class"]))
val_ids = set(split.loc[split["split"] == "val", "object_id"])

ckpt = torch.load(DATA / "gcn_autoencoder.pt", map_location="cpu", weights_only=False)
model = GraphAutoencoder(latent_dim=ckpt.get("latent_dim", 32), hidden_dim=64)
model.load_state_dict(ckpt["model"]); model.eval()
LOSS_POINTS = ckpt.get("loss_points", 256)


@torch.no_grad()
def run(graphs):
    """Anomaly score (Chamfer on the loss subset) and latent vector for each graph."""
    s, z = [], []
    for batch in DataLoader(graphs, batch_size=8, shuffle=False):
        pred, latent = model(batch)
        target = batch.pos.reshape(-1, 1024, 3)[:, :LOSS_POINTS]
        s += [float(chamfer_distance(pred[i:i + 1, :LOSS_POINTS], target[i:i + 1]))
              for i in range(batch.num_graphs)]
        z.append(latent.numpy())
    return np.array(s), np.concatenate(z)


# ---------- 1. training curve (logged by ifcautoencoder.ipynb, section 8.2) ----------
nb = json.loads((ROOT / "notebook" / "ifcautoencoder.ipynb").read_text())
log = "".join("".join(o.get("text", "")) for c in nb["cells"] if c["cell_type"] == "code"
              and "train_chamfer" in "".join(c["source"]) and "run_epoch" in "".join(c["source"])
              for o in c.get("outputs", []))
hist = pd.DataFrame([(int(e), float(t), float(v)) for e, t, v in
                     re.findall(r"(\d+): train=([\d.]+) val=([\d.]+)", log)],
                    columns=["epoch", "train", "val"])
best = hist.loc[hist["val"].idxmin()]

fig, ax = plt.subplots(figsize=(8, 4))
ax.plot(hist["epoch"], hist["train"], color=NORMAL_C, lw=2, label="training")
ax.plot(hist["epoch"], hist["val"], color=UNUSUAL_C, lw=2, label="validation")
ax.scatter([best["epoch"]], [best["val"]], s=60, color=UNUSUAL_C, edgecolor="white", lw=2, zorder=3)
ax.annotate(f"saved checkpoint\nepoch {int(best['epoch'])}, val {best['val']:.4f}",
            (best["epoch"], best["val"]), xytext=(-120, 45), textcoords="offset points",
            color=INK, fontsize=9, arrowprops=dict(arrowstyle="-", color=INK2, lw=0.8))
ax.set_xlabel("epoch"); ax.set_ylabel("Chamfer distance (lower = better)")
ax.set_title("GCN autoencoder: loss per epoch (18 normal classes, CPU)", loc="left", color=INK)
ax.grid(axis="y", color=GRID); ax.legend(frameon=False)
fig.tight_layout(); fig.savefig(FIG / "gcn_01_training.png", dpi=150); plt.close(fig)
print("training: best epoch", int(best["epoch"]), "val", best["val"])

# ---------- 2. anomaly scores on the test set ----------
val_graphs = LazyGraphDataset(DATA / "ifc_graphs" / "val.pt", val_ids)
val_labels = np.array([class_of[val_graphs.object_ids[i]] for i in val_graphs.indices])
normal_val = [val_graphs[i] for i, c in enumerate(val_labels) if c not in ANOMALY_CLASSES]
val_scores, _ = run(normal_val)
threshold = float(np.quantile(val_scores, 0.95))     # same rule as the model server

test_graphs = LazyGraphDataset(DATA / "ifc_graphs" / "test.pt")
test_labels = np.array([class_of[test_graphs.object_ids[i]] for i in test_graphs.indices])
is_unusual = np.isin(test_labels, list(ANOMALY_CLASSES))
scores, latents = run(test_graphs)
auc = roc_auc_score(is_unusual, scores)
flag = scores > threshold
recall = flag[is_unusual].mean()
false_alarm = flag[~is_unusual].mean()
print(f"threshold {threshold:.6f}  AUC {auc:.4f}  recall {recall:.3f}  false alarms {false_alarm:.3f}")

fig, (a1, a2) = plt.subplots(1, 2, figsize=(13, 4.4), gridspec_kw={"width_ratios": [1.7, 1]})
bins = np.linspace(0, np.quantile(scores, 0.99), 45)
a1.hist(scores[~is_unusual], bins=bins, density=True, color=NORMAL_C, alpha=0.6,
        label=f"normal test elements (n={(~is_unusual).sum()})")
a1.hist(scores[is_unusual], bins=bins, density=True, color=UNUSUAL_C, alpha=0.6,
        label=f"unusual: IfcStair + IfcRailing, never seen (n={is_unusual.sum()})")
a1.axvline(threshold, color=INK, ls="--", lw=1.2)
a1.text(threshold, a1.get_ylim()[1] * 0.45, f"  threshold {threshold:.4f}\n  (95th pct of normal val)",
        va="top", fontsize=9, color=INK)
a1.set_xlabel("anomaly score = Chamfer reconstruction error"); a1.set_ylabel("density")
a1.set_title("The two distributions overlap almost completely", loc="left", color=INK)
a1.legend(frameon=False, fontsize=9, loc="lower left", bbox_to_anchor=(0.17, 0.62)); a1.grid(axis="y", color=GRID)

fpr, tpr, _ = roc_curve(is_unusual, scores)
a2.plot([0, 1], [0, 1], color=INK2, ls="--", lw=1, label="chance (AUC 0.50)")
a2.plot(fpr, tpr, color=UNUSUAL_C, lw=2, label=f"GCN (AUC {auc:.2f})")
a2.scatter([false_alarm], [recall], s=50, color=UNUSUAL_C, edgecolor="white", lw=2, zorder=3)
a2.annotate(f"at the threshold:\nrecall {recall:.2f}, false alarms {false_alarm:.2f}",
            (false_alarm, recall), xytext=(45, -8), textcoords="offset points", fontsize=9, color=INK,
            arrowprops=dict(arrowstyle="-", color=INK2, lw=0.8))
a2.set_xlabel("false alarm rate (normal flagged)"); a2.set_ylabel("recall (unusual flagged)")
a2.set_title("ROC on unseen classes: near chance", loc="left", color=INK)
a2.set_aspect("equal"); a2.legend(frameon=False, fontsize=9, loc="upper left")
fig.tight_layout(); fig.savefig(FIG / "gcn_02_scores.png", dpi=150); plt.close(fig)

# ---------- 3. similarity: 5 nearest neighbours in latent space (cosine) ----------
d = pairwise_distances(latents, metric="cosine"); np.fill_diagonal(d, np.inf)
nn = np.argsort(d, axis=1)[:, :5]
hits = (test_labels[nn] == test_labels[:, None]).mean(1)
p5 = hits.mean()
raw = test_graphs.points[test_graphs.indices].reshape(len(test_graphs), -1).numpy()
dr = pairwise_distances(raw); np.fill_diagonal(dr, np.inf)
p5_raw = (test_labels[np.argsort(dr, axis=1)[:, :5]] == test_labels[:, None]).mean()
print(f"P@5 {p5:.4f}  raw-geometry baseline {p5_raw:.4f}")

rng = np.random.default_rng(42)
QUERY_CLASSES = ["IfcDoor", "IfcSanitaryTerminal", "IfcDuctFitting", "IfcStair"]
queries = [int(rng.choice(np.where(test_labels == c)[0])) for c in QUERY_CLASSES]


def draw(ax, idx, title, colour):
    p = test_graphs.points[test_graphs.indices[idx]].numpy()
    ax.scatter(p[:, 0], p[:, 1], p[:, 2], s=1.2, c=p[:, 2], cmap="Greys", vmin=-1.6, vmax=1)
    ax.set_title(title, fontsize=8.5, color=colour); ax.set_axis_off()
    ax.set_box_aspect((1, 1, 1)); ax.view_init(22, -60)
    lim = np.abs(p).max(); ax.set_xlim(-lim, lim); ax.set_ylim(-lim, lim); ax.set_zlim(-lim, lim)


fig = plt.figure(figsize=(14, 2.6 * len(queries)))
for r, q in enumerate(queries):
    ax = fig.add_subplot(len(queries), 6, r * 6 + 1, projection="3d")
    draw(ax, q, f"QUERY\n{test_labels[q]}", INK)
    for k, j in enumerate(nn[q]):
        same = test_labels[j] == test_labels[q]
        ax = fig.add_subplot(len(queries), 6, r * 6 + k + 2, projection="3d")
        draw(ax, j, f"#{k + 1} {test_labels[j]}\n{'same class' if same else 'other class'}",
             INK if same else INK2)
fig.suptitle(f"5 most similar test elements by latent vector (cosine). "
             f"P@5 over the whole test set = {p5:.2f} (raw coordinates: {p5_raw:.2f}, chance 0.06)",
             x=0.01, ha="left", color=INK)
fig.tight_layout(rect=(0, 0, 1, 0.97)); fig.savefig(FIG / "gcn_03_similarity.png", dpi=130); plt.close(fig)
print("wrote", *(FIG / f for f in ["gcn_01_training.png", "gcn_02_scores.png", "gcn_03_similarity.png"]))
