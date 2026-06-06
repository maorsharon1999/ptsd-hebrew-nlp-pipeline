"""Generate the 3 missing deck charts from eval_results.json and log data."""
import json
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import numpy as np
from pathlib import Path

ROOT = Path(__file__).parent.parent
ARTIFACTS = ROOT / "artifacts"
VISUALS = ROOT / "visuals"
VISUALS.mkdir(exist_ok=True)

GRID_COLOR = "#E5E7EB"

# Reference test-set support counts per label (from the modeling run); used only
# to annotate bars with sample counts when reading metrics dynamically.
_SUPPORT_REF: dict[str, int] = {
    "sleep_disturbance": 118,
    "hypervigilance": 106,
    "anger_irritability": 55,
    "avoidance": 73,
    "guilt_shame": 32,
    "emotional_numbing": 33,
    "functional_impairment": 22,
    "intrusive_memories": 47,
}


def save_fig(path, dpi=300):
    """Tighten layout, save the current figure to ``path`` at ``dpi``, then close it."""
    plt.tight_layout()
    plt.savefig(path, dpi=dpi, bbox_inches="tight")
    plt.close()
    print(f"Saved: {path}")


# ── load eval results ─────────────────────────────────────────────────────────
_EVAL_PATH = ARTIFACTS / "eval_results.json"
if not _EVAL_PATH.exists():
    raise FileNotFoundError(
        f"{_EVAL_PATH} not found. Run the modeling stage first: "
        "python run_pipeline.py --stages 5"
    )
with open(_EVAL_PATH, encoding="utf-8") as f:
    ev = json.load(f)


# ── Chart 1: 3-model comparison (Slide 13) ───────────────────────────────────
def chart_model_comparison():
    """Grouped bar chart comparing the 3 models across 4 test-set metrics (Slide 13)."""
    models = ["TF-IDF + LR", "Fine-Tuned\nMiniLM", "Zero-Shot\nmDeBERTa"]
    keys = ["tfidf_test", "finetuned_test", "zeroshot_test"]
    metrics = ["f1_macro", "f1_micro", "precision_micro", "recall_micro"]
    labels = ["F1-Macro", "F1-Micro", "Precision", "Recall"]

    x = np.arange(len(models))
    width = 0.18
    offsets = [-1.5, -0.5, 0.5, 1.5]

    colors = ["#2563EB", "#16A34A", "#D97706", "#DC2626"]

    fig, ax = plt.subplots(figsize=(10, 6))
    for i, (metric, label, color) in enumerate(zip(metrics, labels, colors)):
        vals = [ev[k][metric] for k in keys]
        bars = ax.bar(x + offsets[i] * width, vals, width, label=label,
                      color=color, edgecolor="white", linewidth=0.5)
        for bar, v in zip(bars, vals):
            ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.01,
                    f"{v:.3f}", ha="center", va="bottom", fontsize=7.5, color="#374151")

    ax.set_xticks(x)
    ax.set_xticklabels(models, fontsize=11)
    ax.set_ylim(0, 1.08)
    ax.set_ylabel("Score", fontsize=11)
    ax.set_title("3-Model Comparison — Test Set", fontsize=13, fontweight="bold", pad=12)
    ax.yaxis.grid(True, color=GRID_COLOR, zorder=0)
    ax.set_axisbelow(True)
    ax.spines[["top", "right"]].set_visible(False)
    ax.legend(fontsize=9, framealpha=0.7)

    save_fig(VISUALS / "09_model_comparison.png")


# ── Chart 2: TF-IDF train / val / test F1 (Slide 14) ────────────────────────
def chart_tfidf_splits():
    """Grouped bar chart of TF-IDF+LR macro/micro F1 across train/val/test (Slide 14)."""
    splits = ["Train", "Validation", "Test"]
    keys = ["tfidf_train", "tfidf_val", "tfidf_test"]
    macro = [ev[k]["f1_macro"] for k in keys]
    micro = [ev[k]["f1_micro"] for k in keys]

    x = np.arange(len(splits))
    width = 0.35

    fig, ax = plt.subplots(figsize=(7, 5))
    b1 = ax.bar(x - width / 2, macro, width, label="F1-Macro",
                color="#2563EB", edgecolor="white")
    b2 = ax.bar(x + width / 2, micro, width, label="F1-Micro",
                color="#16A34A", edgecolor="white")

    for bars in [b1, b2]:
        for bar in bars:
            ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.005,
                    f"{bar.get_height():.3f}", ha="center", va="bottom",
                    fontsize=9, color="#374151")

    ax.set_xticks(x)
    ax.set_xticklabels(splits, fontsize=11)
    ax.set_ylim(0, 1.08)
    ax.set_ylabel("F1 Score", fontsize=11)
    ax.set_title("TF-IDF + LR — Train / Val / Test F1", fontsize=13,
                 fontweight="bold", pad=12)
    ax.yaxis.grid(True, color=GRID_COLOR, zorder=0)
    ax.set_axisbelow(True)
    ax.spines[["top", "right"]].set_visible(False)
    ax.legend(fontsize=10)

    save_fig(VISUALS / "10_tfidf_splits.png")


# ── Chart 3: Per-label fine-tuned F1 (Slide 15) ──────────────────────────────
def chart_perlabel_finetuned():
    """
    Horizontal bar chart of per-label fine-tuned F1 on the test set (Slide 15).

    Reads ``finetuned_test.per_label_f1`` from eval_results.json when available
    (sorted by F1 descending); falls back to last-known hardcoded values otherwise.
    """
    per_label = ev.get("finetuned_test", {}).get("per_label_f1")
    if per_label:
        ordered = sorted(per_label.items(), key=lambda kv: kv[1], reverse=True)
        labels = [k for k, _ in ordered]
        f1 = [float(v) for _, v in ordered]
    else:
        # Fallback: last-known values transcribed from a prior run
        labels = [
            "sleep_disturbance", "hypervigilance", "anger_irritability", "avoidance",
            "guilt_shame", "emotional_numbing", "functional_impairment", "intrusive_memories",
        ]
        f1 = [0.84, 0.74, 0.42, 0.18, 0.06, 0.00, 0.00, 0.00]

    support = [_SUPPORT_REF.get(l, 0) for l in labels]

    colors = ["#16A34A" if v >= 0.5 else "#D97706" if v > 0 else "#DC2626"
              for v in f1]

    fig, ax = plt.subplots(figsize=(8, 6))
    y = np.arange(len(labels))
    bars = ax.barh(y, f1, color=colors, edgecolor="white", height=0.6)

    for bar, v, n in zip(bars, f1, support):
        annotation = f"{v:.2f}  (n={n})" if n else f"{v:.2f}"
        ax.text(max(v + 0.01, 0.02), bar.get_y() + bar.get_height() / 2,
                annotation, va="center", fontsize=9, color="#374151")

    ax.set_yticks(y)
    ax.set_yticklabels([l.replace("_", " ") for l in labels], fontsize=10)
    ax.set_xlim(0, 1.05)
    ax.set_xlabel("F1 Score (Test)", fontsize=11)
    ax.set_title("Fine-Tuned MiniLM — Per-Label F1 (Test Set)", fontsize=13,
                 fontweight="bold", pad=12)
    ax.xaxis.grid(True, color=GRID_COLOR, zorder=0)
    ax.set_axisbelow(True)
    ax.spines[["top", "right"]].set_visible(False)
    ax.axvline(0.5, color="#6B7280", linestyle="--", linewidth=1, label="F1=0.5 threshold")

    legend_patches = [
        mpatches.Patch(color="#16A34A", label="F1 ≥ 0.5 (usable)"),
        mpatches.Patch(color="#D97706", label="F1 0–0.5 (weak)"),
        mpatches.Patch(color="#DC2626", label="F1 = 0 (failed)"),
    ]
    ax.legend(handles=legend_patches, fontsize=9, loc="lower right")

    save_fig(VISUALS / "11_perlabel_finetuned.png")


if __name__ == "__main__":
    chart_model_comparison()
    chart_tfidf_splits()
    chart_perlabel_finetuned()
    print("\nDone. Files saved to:", VISUALS)
    print("  09_model_comparison.png  → Slide 13")
    print("  10_tfidf_splits.png      → Slide 14")
    print("  11_perlabel_finetuned.png → Slide 15")
