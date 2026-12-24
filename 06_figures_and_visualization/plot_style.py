# De-identified public-release copy for npm1-lamc3-etp-all-precision-oncology.
# Local absolute paths and case identifiers were replaced with portable relative
# defaults (./workspace, ./clinical_data_restricted, SCH-ETP-01). Configure paths for local execution.

"""Unified BMC Cancer Cell International Figure Styling & Dual-Format Exporter.

Features:
- Lowercase bold multi-panel labels (a, b, c, ...) per BMC / Springer Nature house style.
- Clean despined axes, print-legible Arial/DejaVu Sans typography, Okabe-Ito/NPG colorblind-safe palette.
- Simultaneous export to 300 DPI LZW-compressed TIFF (BMC production upload), 300 DPI PNG (visual QC), and vector PDF.
"""
from __future__ import annotations

import hashlib
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

NPG_PALETTE = {
    "navy": "#3C5488",
    "red": "#E64B35",
    "teal": "#00A087",
    "blue": "#4DBBD5",
    "salmon": "#F39B7F",
    "slate": "#8491B4",
    "forest": "#006D2C",
    "amber": "#D95F02",
    "purple": "#756BB1",
    "grey": "#7F7F7F",
    "lightgrey": "#D9D9D9",
    "dark": "#222222",
}


def apply_cci_style() -> None:
    plt.rcParams.update({
        "font.family": "sans-serif",
        "font.sans-serif": ["Arial", "DejaVu Sans", "Helvetica"],
        "font.size": 8.8,
        "axes.titlesize": 9.8,
        "axes.titleweight": "bold",
        "axes.labelsize": 9.0,
        "axes.labelweight": "normal",
        "xtick.labelsize": 8.2,
        "ytick.labelsize": 8.2,
        "legend.fontsize": 7.9,
        "axes.linewidth": 0.85,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.edgecolor": "#222222",
        "axes.labelcolor": "#111111",
        "xtick.color": "#222222",
        "ytick.color": "#222222",
        "xtick.major.width": 0.75,
        "ytick.major.width": 0.75,
        "savefig.facecolor": "white",
        "figure.facecolor": "white",
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
        "axes.unicode_minus": False,
    })


def add_panel_label(ax: plt.Axes, letter: str, x: float = -0.10, y: float = 1.07) -> None:
    """Render BMC Cancer Cell International lowercase bold panel tag (a, b, c, ...)."""
    ax.text(
        x, y, letter.lower(),
        transform=ax.transAxes,
        fontsize=13.0,
        fontweight="bold",
        va="bottom",
        ha="left",
        color="#111111",
    )


def sha256_file(p: Path) -> str:
    h = hashlib.sha256()
    with p.open("rb") as f:
        for chunk in iter(lambda: f.read(8 * 1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def export_cci_figure(fig: plt.Figure, fig_dir: Path, stem: str) -> dict:
    fig_dir.mkdir(parents=True, exist_ok=True)
    meta = {}
    specs = [
        ("png", 300, {}),
        ("tiff", 300, {"pil_kwargs": {"compression": "tiff_lzw"}}),
        ("pdf", 180, {}),
    ]
    for ext, dpi, extra in specs:
        out = fig_dir / f"{stem}.{ext}"
        fig.savefig(
            out,
            dpi=dpi,
            bbox_inches="tight",
            facecolor="white",
            pad_inches=0.08,
            **extra,
        )
        meta[ext] = {"path": str(out), "sha256": sha256_file(out), "bytes": out.stat().st_size}
    plt.close(fig)
    return meta
