"""Спільні налаштування графіків і збереження таблиць/виводу як PNG."""
from __future__ import annotations

import textwrap
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd

# Валідована категоріальна палітра (перші три слоти проходять перевірку для всіх пар, у т.ч. дальтонізм)
C3 = ["#257de0", "#f47230", "#00b894"]
ACT_COLORS = {"stand": C3[0], "walk": C3[1], "run": C3[2]}
AXIS_COLORS = {"x": C3[0], "y": C3[1], "z": C3[2]}
ACT_UA = {"stand": "стояння", "walk": "ходьба", "run": "біг"}
INK = "#191919"
INK2 = "#666666"
GRID = "#e6e6e6"


def setup_style():
    plt.rcParams.update({
        "figure.dpi": 110, "savefig.dpi": 200, "savefig.bbox": "tight",
        "font.size": 11, "axes.titlesize": 12, "axes.labelsize": 11,
        "axes.edgecolor": "#bdbdbd", "axes.labelcolor": INK, "text.color": INK,
        "xtick.color": INK2, "ytick.color": INK2,
        "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.8,
        "axes.spines.top": False, "axes.spines.right": False,
        "legend.frameon": False, "lines.linewidth": 1.2,
    })


def savefig(fig, path: Path):
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, facecolor="white")


def df_png(df: pd.DataFrame, path: Path, title: str | None = None, col_width: float = 1.6,
           row_height: float = 0.36, fontsize: int = 10, index: bool = True, float_fmt: str = "{:.3f}"):
    """Зберігає DataFrame як зображення таблиці (для вставки у звіт)."""
    d = df.copy()
    if index:
        d = d.reset_index()
    for c in d.columns:
        if pd.api.types.is_float_dtype(d[c]):
            d[c] = d[c].map(lambda v: "" if pd.isna(v) else float_fmt.format(v))
    d = d.astype(str)
    ncol, nrow = d.shape[1], d.shape[0]
    widths = [max(len(str(c)), d[c].str.len().max() if nrow else 0) for c in d.columns]
    total = sum(widths)
    fig_w = max(4.0, min(16.0, col_width * ncol * 0.6 + total * 0.075))
    fig, ax = plt.subplots(figsize=(fig_w, row_height * (nrow + 1) + (0.5 if title else 0.1)))
    ax.axis("off")
    tbl = ax.table(cellText=d.values, colLabels=[str(c) for c in d.columns], loc="center", cellLoc="center",
                   colWidths=[w / total for w in widths])
    tbl.auto_set_font_size(False)
    tbl.set_fontsize(fontsize)
    tbl.scale(1, 1.35)
    for (r, c), cell in tbl.get_celld().items():
        cell.set_edgecolor("#cfcfcf")
        if r == 0:
            cell.set_facecolor("#eef3fb")
            cell.set_text_props(weight="bold")
        elif r % 2 == 0:
            cell.set_facecolor("#fafafa")
    if title:
        ax.set_title(title, fontsize=fontsize + 1, pad=6)
    savefig(fig, path)
    plt.close(fig)


def text_png(text: str, path: Path, width: int = 110, fontsize: int = 9):
    """Зберігає текстовий вивід програми як «скріншот термінала»."""
    lines = []
    for ln in text.rstrip("\n").split("\n"):
        lines.extend(textwrap.wrap(ln, width, replace_whitespace=False, drop_whitespace=False) or [""])
    h = 0.19 * len(lines) + 0.4
    w = min(16, max(5, 0.075 * max(len(l) for l in lines) + 0.6))
    fig = plt.figure(figsize=(w, h))
    fig.patch.set_facecolor("#1e1e1e")
    fig.text(0.02, 0.98, "\n".join(lines), family="monospace", fontsize=fontsize, color="#d4d4d4",
             va="top", ha="left", linespacing=1.25)
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, facecolor=fig.get_facecolor())
    plt.close(fig)
