"""Build the paper's six single-column figures from the results folder.

Usage: python make_figures.py <results-dir> <figures-dir>
"""
import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

BLUE, ORANGE, AQUA = "#257de0", "#f47230", "#00b894"
INK, MUTED, GRID, AXIS = "#1a1a1a", "#5c5c5c", "#e7e7e7", "#c2c2c2"
W = 3.45  # IEEE single-column width in inches

plt.rcParams.update({
    "font.family": "serif", "font.size": 8, "axes.titlesize": 8, "axes.labelsize": 8,
    "xtick.labelsize": 7, "ytick.labelsize": 7, "legend.fontsize": 7,
    "axes.edgecolor": AXIS, "axes.labelcolor": INK, "xtick.color": MUTED, "ytick.color": MUTED,
    "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True,
    "grid.color": GRID, "grid.linewidth": 0.6, "axes.axisbelow": True,
    "savefig.dpi": 300, "svg.fonttype": "none", "savefig.bbox": "tight", "savefig.pad_inches": 0.02,
})


def save(fig, out, name):
    fig.savefig(out / f"{name}.pdf")
    fig.savefig(out / f"{name}.png")
    fig.savefig(out / f"{name}.svg")
    plt.close(fig)


def fig_class_distribution(s, out):
    counts = pd.Series(s["class_counts"]).reindex(["DDoS", "Malware", "Intrusion"])
    fig, ax = plt.subplots(figsize=(W, 1.9))
    bars = ax.bar(counts.index, counts.values, color=BLUE, width=0.55)
    for b, v in zip(bars, counts.values):
        ax.text(b.get_x() + b.get_width() / 2, v + 150, f"{v:,} ({v / counts.sum():.1%})",
                ha="center", va="bottom", fontsize=7, color=INK)
    ax.set_ylabel("Records")
    ax.set_ylim(0, 16500)
    ax.grid(axis="x", visible=False)
    save(fig, out, "fig1_class_distribution")


def fig_model_comparison(res, out):
    models = ["Majority baseline", "Logistic Regression", "Random Forest", "Gradient Boosting", "MLP (neural net)"]
    short = ["Majority", "LR", "RF", "GB", "MLP"]
    fig, ax = plt.subplots(figsize=(W, 2.2))
    x = np.arange(len(models))
    for i, (fs, col) in enumerate([("Restricted", BLUE), ("Expanded", ORANGE)]):
        d = res[res.feature_set == fs].set_index("model").loc[models]
        err = np.vstack([d.test_macro_f1 - d.ci_low, d.ci_high - d.test_macro_f1])
        ax.bar(x + (i - 0.5) * 0.36, d.test_macro_f1, width=0.34, color=col, label=f"{fs} features",
               yerr=err, error_kw={"elinewidth": 0.8, "capsize": 2, "ecolor": INK})
    ax.axhline(1 / 3, color=INK, lw=0.9, ls="--")
    ax.text(4.45, 0.375, "dashed line: chance level (0.333)", ha="right", fontsize=7, color=INK)
    ax.set_xticks(x, short)
    ax.set_ylabel("Test macro-F1 (95% CI)")
    ax.set_ylim(0, 0.48)
    ax.grid(axis="x", visible=False)
    ax.legend(loc="upper center", frameon=False, ncol=2, bbox_to_anchor=(0.5, 1.08))
    save(fig, out, "fig2_model_comparison")


def fig_confusion(s, out):
    cm = np.array(s["confusion_matrix"], dtype=float)
    norm = cm / cm.sum(axis=1, keepdims=True)
    labels = s["labels"]
    fig, ax = plt.subplots(figsize=(W * 0.8, 2.4))
    im = ax.imshow(norm, cmap="Blues", vmin=0, vmax=0.6)
    for i in range(3):
        for j in range(3):
            ax.text(j, i, f"{int(cm[i, j])}\n({norm[i, j]:.2f})", ha="center", va="center",
                    fontsize=7, color="white" if norm[i, j] > 0.45 else INK)
    ax.set_xticks(range(3), labels)
    ax.set_yticks(range(3), labels)
    ax.set_xlabel("Predicted label")
    ax.set_ylabel("True label")
    ax.grid(False)
    for sp in ax.spines.values():
        sp.set_visible(False)
    cb = fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    cb.set_label("Row-normalised rate", fontsize=7)
    cb.ax.tick_params(labelsize=6)
    save(fig, out, "fig3_confusion_matrix")


def pretty(name):
    name = name.replace("num__", "").replace("cat__", "")
    return {"dayofweek": "Day of week", "hour": "Hour", "month": "Month", "year": "Year"}.get(name, name.replace("_", " = ", 1) if name.startswith(("browser_", "Packet Type_", "Action Taken_", "Protocol_", "Traffic Type_", "Severity Level_", "Attack Signature_", "Network Segment_", "Log Source_")) else name)


def fig_shap(res_dir, out):
    d = pd.read_csv(res_dir / "shap_importance.csv").head(10).iloc[::-1]
    fig, ax = plt.subplots(figsize=(W, 2.5))
    ax.barh([pretty(n) for n in d.feature], d.mean_abs_shap, color=BLUE, height=0.6)
    ax.set_xlabel("Mean |SHAP value| (log-odds), 500 held-out records")
    ax.grid(axis="y", visible=False)
    save(fig, out, "fig4_shap_importance")


def fig_feature_selection(s, out):
    d = pd.DataFrame(s["feature_selection_curve"])
    fig, ax = plt.subplots(figsize=(W, 1.9))
    ax.plot(d.k, d.test_macro_f1, color=BLUE, lw=2, marker="o", ms=4)
    ax.axhline(1 / 3, color=INK, lw=0.9, ls="--")
    ax.text(d.k.min(), 1 / 3 + 0.002, "chance level", ha="left", va="bottom", fontsize=7)
    ax.set_xlabel("Top-k encoded features (ranked by mutual information)")
    ax.set_ylabel("Test macro-F1")
    ax.set_ylim(0.30, 0.36)
    save(fig, out, "fig5_feature_selection")


def fig_crypto(res_dir, out):
    d = pd.read_csv(res_dir / "crypto_benchmark.csv")
    fig, ax = plt.subplots(figsize=(W, 1.9))
    y = np.arange(len(d))
    ax.barh(y - 0.18, d.enc_MBps, height=0.34, color=BLUE, label="Encrypt")
    ax.barh(y + 0.18, d.dec_MBps, height=0.34, color=ORANGE, label="Decrypt")
    for yi, v in zip(y, d.enc_MBps):
        ax.text(v * 1.15, yi - 0.18, f"{v:,.0f}", va="center", fontsize=6.5)
    for yi, v in zip(y, d.dec_MBps):
        ax.text(v * 1.15, yi + 0.18, f"{v:,.0f}", va="center", fontsize=6.5)
    ax.set_xscale("log")
    ax.set_xlim(5, 40000)
    ax.set_yticks(y, d.algorithm)
    ax.invert_yaxis()
    ax.set_xlabel("Throughput on the 17.9 MB dataset (MB/s, log scale)")
    ax.grid(axis="y", visible=False)
    ax.legend(frameon=False, loc="lower right")
    save(fig, out, "fig6_crypto_throughput")


def main(res_dir, fig_dir):
    res_dir, out = Path(res_dir), Path(fig_dir)
    out.mkdir(parents=True, exist_ok=True)
    s = json.loads((res_dir / "summary.json").read_text())
    res = pd.read_csv(res_dir / "model_results.csv")
    fig_class_distribution(s, out)
    fig_model_comparison(res, out)
    fig_confusion(s, out)
    fig_shap(res_dir, out)
    fig_feature_selection(s, out)
    fig_crypto(res_dir, out)


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
