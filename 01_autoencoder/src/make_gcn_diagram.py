"""Draw figures/gcn_00_network.png: how one IFC element becomes a graph and goes through
the GCN autoencoder to an anomaly score and a shape vector. No data needed.
Run from the repo root:
    python 01_autoencoder/src/make_gcn_diagram.py
"""
from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch

OUT = Path(__file__).resolve().parents[1] / "figures" / "gcn_00_network.png"
INK, INK2 = "#191919", "#666666"
FILL = {"data": "#eef4fc", "enc": "#dbe9fa", "lat": "#fde6d9", "dec": "#e3f6f1", "out": "#f4f4f4"}
EDGE = {"data": "#257de0", "enc": "#257de0", "lat": "#f47230", "dec": "#00b894", "out": INK2}

fig, ax = plt.subplots(figsize=(16, 6.2))
ax.set_xlim(0, 16); ax.set_ylim(0, 6.2); ax.axis("off")


def box(x, y, w, h, title, body, kind):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.02,rounding_size=0.12",
                                fc=FILL[kind], ec=EDGE[kind], lw=1.4))
    ax.text(x + w / 2, y + h - 0.22, title, ha="center", va="top", fontsize=10.5, weight="bold", color=INK)
    ax.text(x + w / 2, y + h - 0.62, body, ha="center", va="top", fontsize=8.8, color=INK2, linespacing=1.45)


def arrow(x1, y1, x2, y2, label=None):
    ax.add_patch(FancyArrowPatch((x1, y1), (x2, y2), arrowstyle="-|>", mutation_scale=14, color=INK2, lw=1.2))
    if label:
        ax.text((x1 + x2) / 2, (y1 + y2) / 2 + 0.12, label, ha="center", va="bottom", fontsize=8, color=INK2)


Y, H, W = 3.0, 2.3, 1.85
ax.text(0.1, 6.0, "1  Preprocessing (ifc_graph.py)", fontsize=11, color=EDGE["data"], weight="bold")
ax.text(6.25, 6.0, "2  GCN autoencoder (1.75 M parameters, trained on 18 normal classes)", fontsize=11,
        color=EDGE["enc"], weight="bold")
box(0.1, Y, W, H, "IFC element", "one .ifc file\nIfcOpenShell →\ntriangle mesh\n(geometry only,\nno class / name)", "data")
box(2.15, Y, W, H, "Point cloud", "1,024 points\nsampled on the\nsurface, centred\nand scaled to\nthe unit sphere", "data")
box(4.2, Y, W, H, "kNN graph", "node = point (x, y, z)\nedge = link to its\n16 nearest points\n\nx [1024, 3]\nedges [2, 16384]", "data")
box(6.25, Y, 2.1, H, "Encoder", "GCNConv 3 → 64\nGCNConv 64 → 128\nGCNConv 128 → 128\n(ReLU)\nglobal mean pool\nlinear → 32", "enc")
box(8.6, Y + 0.45, 1.4, 1.4, "Latent", "32 numbers\n= shape vector", "lat")
box(10.25, Y, 2.1, H, "Decoder", "MLP\n32 → 256 → 512\n→ 1,024 × 3\n\nrebuilt point\ncloud", "dec")
for x1, x2 in [(1.95, 2.15), (4.0, 4.2), (6.05, 6.25), (8.35, 8.6), (10.0, 10.25)]:
    arrow(x1, Y + H / 2, x2, Y + H / 2)

# outputs
box(12.75, 3.55, 3.1, 1.75, "Anomaly score",
    "Chamfer distance, first 256\ninput vs rebuilt points.\nscore > 0.0393 → Unusual\n(95th pct of normal val)", "out")
box(12.75, 0.35, 3.1, 1.75, "5 most similar elements",
    "cosine similarity of the\nshape vector with a gallery\nof IFCNet test elements", "out")
arrow(12.35, Y + H / 2 + 0.1, 12.75, 4.42)
ax.add_patch(FancyArrowPatch((9.3, Y + 0.45), (12.75, 1.22), connectionstyle="arc3,rad=0.25",
                             arrowstyle="-|>", mutation_scale=14, color=EDGE["lat"], lw=1.2))
ax.add_patch(FancyArrowPatch((5.1, Y), (14.3, 3.55), connectionstyle="arc3,rad=0.32",
                             arrowstyle="-|>", mutation_scale=14, color=INK2, lw=1, ls="--"))
ax.text(9.5, 1.55, "input points (compared with the rebuild)", fontsize=8, color=INK2, ha="center")
ax.text(0.1, 0.4, "Training: Adam, lr 1e-3, 30 epochs on CPU, loss = Chamfer distance on 256 points;\n"
        "best epoch by validation loss is exported to ONNX and served by 02_model_server.",
        fontsize=8.8, color=INK2, va="bottom")
fig.savefig(OUT, dpi=150, bbox_inches="tight", facecolor="white")
print("wrote", OUT)
