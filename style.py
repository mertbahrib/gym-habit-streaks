import matplotlib.pyplot as plt
from matplotlib import font_manager

from common import FIG

NAVY = "#1F3A5F"
CORAL = "#E07A5F"
TEAL = "#3D9A8B"
SAND = "#F2CC8F"
GREY = "#8A8F98"
LIGHT = "#E9ECF1"
INK = "#2B2B2B"

SOURCE = "Data: Endomondo workouts from FitRec (Ni, Muhlstein & McAuley, WWW 2019)  ·  Analysis: Mert Bahri Bekar"
MAC = "MACFit benchmark: Demirci, Tüzün, Ün, Sönmez & Varol, arXiv:2501.01779 (2025)"

installed = {f.name for f in font_manager.fontManager.ttflist}
FONT = next((f for f in ["Segoe UI", "Inter", "Helvetica", "Arial"] if f in installed), "DejaVu Sans")

plt.rcParams.update({
    "font.family": FONT,
    "font.size": 10,
    "text.color": INK,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.spines.left": False,
    "axes.edgecolor": "#B5B5B5",
    "axes.labelcolor": "#444444",
    "axes.labelsize": 10,
    "axes.titlesize": 15,
    "axes.titleweight": "bold",
    "axes.titlelocation": "left",
    "axes.titlepad": 30,
    "axes.grid": True,
    "axes.grid.axis": "y",
    "axes.axisbelow": True,
    "grid.color": "#E6E6E6",
    "grid.linewidth": 0.8,
    "xtick.color": "#555555",
    "ytick.color": "#555555",
    "ytick.left": False,
    "legend.frameon": False,
    "figure.dpi": 150,
    "savefig.dpi": 200,
    "savefig.bbox": "tight",
    "savefig.facecolor": "white",
})


def subtitle(ax, text):
    ax.text(0, 1.03, text, transform=ax.transAxes, fontsize=10, color="#555555")


def footer(fig, extra=None):
    text = SOURCE if extra is None else SOURCE + "\n" + extra
    fig.text(0.01, -0.04, text, fontsize=7.5, color=GREY, va="top")


def save(fig, name):
    fig.savefig(FIG / name)
    plt.close(fig)
