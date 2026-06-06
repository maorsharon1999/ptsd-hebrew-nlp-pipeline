"""
modeling.py
===========
STEP 5 — Neural Model Training & Evaluation.

Fine-tunes a multilingual SBERT-based transformer on the synthetic Hebrew training
data for multi-label PTSD symptom classification.

  Fine-tuned:
    sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2 (SBERT)
    fine-tuned end-to-end on the synthetic Hebrew training data.

TF-IDF + LR baseline has been moved to src/eda.py (run_tfidf_lr_baseline).
Zero-shot mDeBERTa baseline has been removed.

Pipeline stages
---------------
1. load_data()                – Read train/test JSON from splitting.py
2. preprocess()               – Binarise labels, carve validation split
3. fine_tune_transformer()    – Fine-tuned SBERT on training data + evaluation
4. run_modeling_pipeline()    – Orchestrator; saves eval_results.json
"""

from __future__ import annotations

import json
import logging
import sys
from pathlib import Path
from typing import Any

logger = logging.getLogger(__name__)

# gpu_check.py lives in the project root; make it importable when run directly
_PROJECT_ROOT = Path(__file__).parent.parent
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))
from gpu_check import get_device  # noqa: E402  (intentional late import)

import numpy as np
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    f1_score,
    precision_score,
    recall_score,
)
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import MultiLabelBinarizer

from src.config import (
    TRAIN_DATASET_PATH,
    TEST_DATASET_PATH,
    VAL_SIZE,
    FINETUNE_MODEL,
    FINETUNE_EPOCHS,
    FINETUNE_LR,
    FINETUNE_BATCH_SIZE,
    FINETUNE_MAX_LEN,
    FINETUNE_THRESHOLD,
    RANDOM_SEED,
    EVAL_RESULTS_PATH,
    ERROR_EXPORT_PATH,
    ZS_MODEL,
    ZS_THRESHOLD,
    ZS_BATCH_SIZE,
)

# ---------------------------------------------------------------------------
# Stage 1: Data Loading
# ---------------------------------------------------------------------------

def load_data(
    train_path: Path = TRAIN_DATASET_PATH,
    test_path: Path = TEST_DATASET_PATH,
) -> tuple[list[dict], list[dict]]:
    """
    Load the train and test JSON datasets produced by splitting.py.

    Returns
    -------
    tuple[list[dict], list[dict]]
        ``(train_data, test_data)`` — each element is a sample dict with at
        minimum the keys ``"text"`` (str) and ``"labels"`` (list[str]).

    Raises
    ------
    FileNotFoundError
        If either dataset file does not exist.
    """
    for path in (train_path, test_path):
        if not path.exists():
            raise FileNotFoundError(
                f"Dataset not found at '{path}'. "
                "Run 'python run_pipeline.py' or src/splitting.py first to produce the split."
            )

    with train_path.open(encoding="utf-8-sig") as fh:
        train_data = json.load(fh)
    with test_path.open(encoding="utf-8-sig") as fh:
        test_data = json.load(fh)

    logger.info(
        "Loaded %d train + %d test samples from '%s' / '%s'.",
        len(train_data), len(test_data), train_path.name, test_path.name,
    )
    return train_data, test_data


# ---------------------------------------------------------------------------
# Stage 2: Preprocessing
# ---------------------------------------------------------------------------

def preprocess(
    train_data: list[dict],
    test_data: list[dict],
    val_size: float = VAL_SIZE,
    random_seed: int = RANDOM_SEED,
) -> tuple[
    list[str], list[str], list[str],        # texts_train, texts_val, texts_test
    np.ndarray, np.ndarray, np.ndarray,     # y_train, y_val, y_test
    MultiLabelBinarizer,                    # fitted binariser (needed for label names)
]:
    """
    Extract texts and labels from the raw data, binarise the label lists,
    and perform a two-way train / val split on the training fold.

    The test set is already held out by splitting.py; the validation set is
    carved from the train fold here and used exclusively for threshold tuning.

    Parameters
    ----------
    train_data : list[dict]
        Training samples from splitting stage.
    test_data : list[dict]
        Test samples from splitting stage.
    val_size : float
        Fraction of training samples reserved for validation (default 0.15).
    random_seed : int
        Seed for reproducible splits.

    Returns
    -------
    tuple
        ``(texts_train, texts_val, texts_test, y_train, y_val, y_test, mlb)``
    """
    texts_all_train: list[str] = [s["text"] for s in train_data]
    labels_all_train: list[list[str]] = [s["labels"] for s in train_data]
    texts_test: list[str] = [s["text"] for s in test_data]
    labels_test: list[list[str]] = [s["labels"] for s in test_data]

    # Fit binariser on training labels; transform test labels with same schema
    mlb = MultiLabelBinarizer()
    y_all_train: np.ndarray = mlb.fit_transform(labels_all_train)
    y_test: np.ndarray = mlb.transform(labels_test)

    # Carve validation set from training fold
    texts_train, texts_val, y_train, y_val = train_test_split(
        texts_all_train, y_all_train,
        test_size=val_size,
        random_state=random_seed,
    )

    logger.info(
        "Train: %d | Val: %d | Test: %d | Labels (%d): %s",
        len(texts_train), len(texts_val), len(texts_test),
        len(mlb.classes_), list(mlb.classes_),
    )
    return texts_train, texts_val, texts_test, y_train, y_val, y_test, mlb



# ---------------------------------------------------------------------------
# Fine-tuned Transformer (Multilingual SBERT)
# ---------------------------------------------------------------------------

def fine_tune_transformer(
    texts_train: list[str],
    y_train: np.ndarray,
    texts_test: list[str],
    y_test: np.ndarray,
    mlb: MultiLabelBinarizer,
    model_id: str = FINETUNE_MODEL,
    num_epochs: int = FINETUNE_EPOCHS,
    learning_rate: float = FINETUNE_LR,
    batch_size: int = FINETUNE_BATCH_SIZE,
    max_length: int = FINETUNE_MAX_LEN,
    threshold: float = FINETUNE_THRESHOLD,
    device=None,
) -> tuple[dict[str, Any], np.ndarray]:
    """
    Fine-tune a multilingual SBERT-based transformer on the synthetic training
    data for multi-label PTSD symptom classification.

    Uses ``sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2`` by
    default. A classification head is randomly initialised on top of the
    pretrained backbone and trained end-to-end with BCEWithLogitsLoss.

    Parameters
    ----------
    texts_train, y_train : training texts and binary label matrix.
    texts_test, y_test   : held-out test texts and label matrix.
    mlb                  : fitted MultiLabelBinarizer (provides label names).
    model_id             : HuggingFace model hub identifier.
    num_epochs           : number of full training passes.
    learning_rate        : AdamW learning rate.
    batch_size           : per-device training and inference batch size.
    max_length           : tokeniser truncation / padding length.
    threshold            : sigmoid score threshold for positive prediction.
    device               : torch.device from the pipeline orchestrator.

    Returns
    -------
    tuple[dict[str, Any], np.ndarray]
        ``(metrics, y_pred)`` where ``metrics`` holds the evaluation scores and
        ``y_pred`` is the binary prediction matrix on the test set. On import or
        model-load failure, returns ``({}, empty array)`` so callers can still
        unpack the result safely.
    """
    _empty = np.empty((0, 0), dtype=int)
    try:
        import torch
        import torch.nn as nn
        from torch.utils.data import Dataset, DataLoader
        from transformers import AutoTokenizer, AutoModelForSequenceClassification
        import warnings as _warnings
    except ImportError:
        logger.warning(
            "'transformers' or 'torch' not installed — skipping fine-tuning. "
            "Run: pip install transformers torch"
        )
        return {}, _empty

    n_labels = y_train.shape[1]
    _device = device if device is not None else torch.device("cpu")

    # ---- Tokenise --------------------------------------------------------
    logger.info("Fine-tune: tokenising with '%s' (max_length=%d) …", model_id, max_length)
    try:
        tokenizer = AutoTokenizer.from_pretrained(model_id)
    except Exception as exc:
        logger.error("Fine-tune: failed to load tokenizer — %s", exc)
        return {}, _empty

    def _tokenise(texts: list[str]) -> dict:
        return tokenizer(
            texts,
            padding="max_length",
            truncation=True,
            max_length=max_length,
        )

    train_enc = _tokenise(texts_train)
    test_enc  = _tokenise(texts_test)

    # ---- Dataset ---------------------------------------------------------
    class _MLDataset(Dataset):
        def __init__(self, enc: dict, labels: np.ndarray) -> None:
            self.input_ids      = enc["input_ids"]
            self.attention_mask = enc["attention_mask"]
            self.labels         = labels.astype(float)

        def __len__(self) -> int:
            return len(self.labels)

        def __getitem__(self, idx: int) -> dict:
            return {
                "input_ids":      torch.tensor(self.input_ids[idx],      dtype=torch.long),
                "attention_mask": torch.tensor(self.attention_mask[idx], dtype=torch.long),
                "labels":         torch.tensor(self.labels[idx],         dtype=torch.float),
            }

    train_ds = _MLDataset(train_enc, y_train)
    test_ds  = _MLDataset(test_enc,  y_test)
    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True,  num_workers=0)
    test_loader  = DataLoader(test_ds,  batch_size=batch_size, shuffle=False, num_workers=0)

    # ---- Model -----------------------------------------------------------
    logger.info("Fine-tune: loading backbone '%s' → %d-label head …", model_id, n_labels)
    try:
        with _warnings.catch_warnings():
            _warnings.simplefilter("ignore")
            model = AutoModelForSequenceClassification.from_pretrained(
                model_id,
                num_labels=n_labels,
                ignore_mismatched_sizes=True,   # new classification head
            )
    except Exception as exc:
        logger.error("Fine-tune: failed to load model — %s", exc)
        return {}, _empty

    model = model.to(_device)
    criterion = nn.BCEWithLogitsLoss()
    optimizer = torch.optim.AdamW(model.parameters(), lr=learning_rate, weight_decay=0.01)

    total_steps  = len(train_loader) * num_epochs
    warmup_steps = max(1, int(0.1 * total_steps))

    def _lr_lambda(step: int) -> float:
        if step < warmup_steps:
            return step / warmup_steps
        return max(0.0, 1.0 - (step - warmup_steps) / max(1, total_steps - warmup_steps))

    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, _lr_lambda)

    # ---- Training loop ---------------------------------------------------
    logger.info(
        "Fine-tune: training for %d epoch(s) on %d samples …",
        num_epochs, len(texts_train),
    )
    for epoch in range(num_epochs):
        model.train()
        epoch_loss = 0.0
        for batch in train_loader:
            input_ids      = batch["input_ids"].to(_device)
            attention_mask = batch["attention_mask"].to(_device)
            labels         = batch["labels"].to(_device)

            optimizer.zero_grad()
            outputs = model(input_ids=input_ids, attention_mask=attention_mask)
            loss    = criterion(outputs.logits, labels)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            scheduler.step()
            epoch_loss += loss.item()

        logger.info(
            "  Epoch %d/%d — avg loss: %.4f",
            epoch + 1, num_epochs, epoch_loss / len(train_loader),
        )

    # ---- Inference on test set -------------------------------------------
    model.eval()
    all_logits: list = []
    with torch.no_grad():
        for batch in test_loader:
            outputs = model(
                input_ids=batch["input_ids"].to(_device),
                attention_mask=batch["attention_mask"].to(_device),
            )
            all_logits.append(outputs.logits.cpu())

    probs  = torch.sigmoid(torch.cat(all_logits, dim=0)).numpy()
    y_pred = (probs >= threshold).astype(int)

    # ---- Metrics ---------------------------------------------------------
    def _score(fn, average):
        return fn(y_test, y_pred, average=average, zero_division=0)

    label_names = list(mlb.classes_)
    metrics: dict = {
        "accuracy":        float(accuracy_score(y_test, y_pred)),
        "precision_micro": _score(precision_score, "micro"),
        "precision_macro": _score(precision_score, "macro"),
        "recall_micro":    _score(recall_score,    "micro"),
        "recall_macro":    _score(recall_score,    "macro"),
        "f1_micro":        _score(f1_score,        "micro"),
        "f1_macro":        _score(f1_score,        "macro"),
        # Per-label breakdown — used by eda.py chart 11
        "per_label_f1": {
            label_names[i]: float(f1_score(y_test[:, i], y_pred[:, i], zero_division=0))
            for i in range(len(label_names))
        },
        "per_label_precision": {
            label_names[i]: float(precision_score(y_test[:, i], y_pred[:, i], zero_division=0))
            for i in range(len(label_names))
        },
        "per_label_recall": {
            label_names[i]: float(recall_score(y_test[:, i], y_pred[:, i], zero_division=0))
            for i in range(len(label_names))
        },
    }

    model_name = f"Fine-tuned ({model_id.split('/')[-1]})"
    sep = "=" * 62
    logger.info(sep)
    logger.info("  EVALUATION RESULTS — %s", model_name)
    logger.info(sep)
    logger.info("  %-28s%10s%10s", "Metric", "Micro", "Macro")
    logger.info("  %s", "-" * 48)
    for base in ("precision", "recall", "f1"):
        logger.info(
            "  %-28s%10.4f%10.4f",
            base.capitalize(), metrics[f"{base}_micro"], metrics[f"{base}_macro"],
        )
    logger.info(sep)

    logger.info("  Per-label Classification Report:")
    report = classification_report(y_test, y_pred, target_names=mlb.classes_, zero_division=0)
    for line in report.splitlines():
        logger.info("  %s", line)

    return metrics, y_pred


# ---------------------------------------------------------------------------
# Zero-Shot Baseline (mDeBERTa via HuggingFace zero-shot-classification)
# ---------------------------------------------------------------------------

# Human-readable label names for the zero-shot candidate labels
_ZS_LABEL_NAMES: dict[str, str] = {
    "sleep_disturbance":    "sleep problems or nightmares",
    "hypervigilance":       "hypervigilance or anxiety",
    "avoidance":            "avoidance of people or places",
    "intrusive_memories":   "intrusive memories or flashbacks",
    "anger_irritability":   "anger or irritability",
    "emotional_numbing":    "emotional numbness or detachment",
    "guilt_shame":          "guilt or shame",
    "functional_impairment": "difficulty functioning in daily life",
}


def zero_shot_baseline(
    texts_test: list[str],
    y_test: np.ndarray,
    mlb: MultiLabelBinarizer,
    model_id: str = ZS_MODEL,
    threshold: float = ZS_THRESHOLD,
    batch_size: int = ZS_BATCH_SIZE,
) -> dict:
    """
    Zero-shot multi-label classification using mDeBERTa-v3 textual entailment.

    For each text the pipeline scores all 8 candidate labels; predictions are
    positive when the entailment score >= threshold.

    Returns metric dict (accuracy, f1_micro, f1_macro, per_label_f1, …).
    Returns {} on import failure so the pipeline can continue non-fatally.
    """
    try:
        from transformers import pipeline as hf_pipeline
    except ImportError:
        logger.warning("'transformers' not installed — skipping zero-shot baseline.")
        return {}

    label_names = list(mlb.classes_)
    candidate_labels = [_ZS_LABEL_NAMES.get(l, l) for l in label_names]

    logger.info(
        "Zero-shot: loading '%s' for %d test samples (batch=%d) …",
        model_id, len(texts_test), batch_size,
    )
    try:
        zs = hf_pipeline(
            "zero-shot-classification",
            model=model_id,
            multi_label=True,
            batch_size=batch_size,
            device=-1,  # CPU
        )
    except Exception as exc:
        logger.error("Zero-shot: failed to load model — %s", exc)
        return {}

    y_pred = np.zeros((len(texts_test), len(label_names)), dtype=int)
    for i in range(0, len(texts_test), batch_size):
        batch = texts_test[i : i + batch_size]
        try:
            results = zs(batch, candidate_labels=candidate_labels)
            if isinstance(results, dict):
                results = [results]
            for j, res in enumerate(results):
                scores = dict(zip(res["labels"], res["scores"]))
                for k, cl in enumerate(candidate_labels):
                    if scores.get(cl, 0.0) >= threshold:
                        y_pred[i + j, k] = 1
        except Exception as exc:
            logger.warning("Zero-shot batch %d failed: %s", i // batch_size, exc)

    metrics: dict = {
        "accuracy":        float(accuracy_score(y_test, y_pred)),
        "f1_micro":        float(f1_score(y_test, y_pred, average="micro",  zero_division=0)),
        "f1_macro":        float(f1_score(y_test, y_pred, average="macro",  zero_division=0)),
        "precision_micro": float(precision_score(y_test, y_pred, average="micro", zero_division=0)),
        "recall_micro":    float(recall_score(y_test, y_pred, average="micro",    zero_division=0)),
        "per_label_f1": {
            label_names[i]: float(f1_score(y_test[:, i], y_pred[:, i], zero_division=0))
            for i in range(len(label_names))
        },
    }

    logger.info(
        "Zero-shot results — Accuracy: %.4f | F1-Micro: %.4f | F1-Macro: %.4f",
        metrics["accuracy"], metrics["f1_micro"], metrics["f1_macro"],
    )
    return metrics


# ---------------------------------------------------------------------------
# Error Export (False Positives / False Negatives → Excel)
# ---------------------------------------------------------------------------


def export_errors(
    texts_test: list[str],
    y_test: np.ndarray,
    y_pred: np.ndarray,
    mlb: MultiLabelBinarizer,
    output_path: Path = ERROR_EXPORT_PATH,
) -> None:
    """
    Export misclassified test samples to Excel for manual error analysis.

    Columns: text | true_labels | pred_labels | false_positives | false_negatives | error_type
    Only rows with at least one FP or FN are written.
    """
    try:
        import pandas as pd
    except ImportError:
        logger.warning("'pandas' not installed — skipping error export.")
        return

    label_names = list(mlb.classes_)
    rows = []
    for text, true_row, pred_row in zip(texts_test, y_test, y_pred):
        true_set = {l for l, v in zip(label_names, true_row) if v}
        pred_set = {l for l, v in zip(label_names, pred_row) if v}
        fp = sorted(pred_set - true_set)
        fn = sorted(true_set - pred_set)
        if not fp and not fn:
            continue
        rows.append({
            "text":            text,
            "true_labels":     ", ".join(sorted(true_set)),
            "pred_labels":     ", ".join(sorted(pred_set)),
            "false_positives": ", ".join(fp),
            "false_negatives": ", ".join(fn),
            "error_type":      "FP+FN" if fp and fn else ("FP" if fp else "FN"),
        })

    df = pd.DataFrame(rows, columns=[
        "text", "true_labels", "pred_labels", "false_positives", "false_negatives", "error_type",
    ])

    with pd.ExcelWriter(output_path, engine="openpyxl") as writer:
        df.to_excel(writer, index=False, sheet_name="errors")
        ws = writer.sheets["errors"]
        ws.freeze_panes = "A2"
        for col_idx, width in enumerate([80, 30, 30, 30, 30, 10], start=1):
            ws.column_dimensions[ws.cell(1, col_idx).column_letter].width = width

    logger.info(
        "Error export: %d / %d test samples misclassified → %s",
        len(df), len(texts_test), output_path,
    )


# ---------------------------------------------------------------------------
# Callable stage function for the pipeline orchestrator
# ---------------------------------------------------------------------------

def run_modeling_pipeline(device=None) -> None:
    """
    Full modeling pass: zero-shot baseline + fine-tuned SBERT.

    Stage 4 (zero-shot) and Stage 5 (fine-tuning) are both executed here.
    TF-IDF + LR baseline is handled by src/eda.py (run_tfidf_lr_baseline).

    Parameters
    ----------
    device : torch.device | None
        GPU/CPU device forwarded to the fine-tuned transformer. Resolved by
        the pipeline orchestrator before calling this function.
    """
    train_data, test_data = load_data()

    texts_train, texts_val, texts_test, y_train, y_val, y_test, mlb = preprocess(
        train_data, test_data
    )

    # ---- Zero-shot baseline (Stage 4) ----------------------------------------
    logger.info("=" * 62)
    logger.info("  Zero-Shot: mDeBERTa-v3 (multilingual NLI)")
    logger.info("=" * 62)
    zeroshot_metrics = zero_shot_baseline(texts_test, y_test, mlb)

    # ---- Fine-tuned SBERT (Stage 5) ------------------------------------------
    logger.info("=" * 62)
    logger.info("  Fine-tuned: Multilingual SBERT")
    logger.info("=" * 62)
    finetuned_metrics, y_pred = fine_tune_transformer(
        texts_train, y_train, texts_test, y_test, mlb, device=device
    )

    sep = "=" * 62
    logger.info(sep)
    logger.info("  EVALUATION RESULTS -- Fine-tuned SBERT")
    logger.info(sep)
    logger.info("  %-28s%10s%10s", "Metric", "Micro", "Macro")
    logger.info("  %s", "-" * 48)
    logger.info("  %-28s%10.4f", "Accuracy", finetuned_metrics.get("accuracy", float("nan")))
    for base in ("precision", "recall", "f1"):
        logger.info(
            "  %-28s%10.4f%10.4f",
            base.capitalize(),
            finetuned_metrics.get(f"{base}_micro", float("nan")),
            finetuned_metrics.get(f"{base}_macro", float("nan")),
        )
    logger.info(sep)

    eval_output: dict = {"finetuned_test": finetuned_metrics}
    if zeroshot_metrics:
        eval_output["zeroshot_test"] = zeroshot_metrics
    with EVAL_RESULTS_PATH.open("w", encoding="utf-8") as fh:
        json.dump(eval_output, fh, indent=2, ensure_ascii=False)
    logger.info("Evaluation results saved to %s", EVAL_RESULTS_PATH)

    # ---- Error export (Stage 6) ----------------------------------------------
    try:
        export_errors(texts_test, y_test, y_pred, mlb)
    except Exception as exc:
        logger.warning("Error export failed (non-fatal): %s", exc)

    # ---- Regenerate comparison charts ----------------------------------------
    try:
        from src.eda import plot_model_comparison, plot_perlabel_finetuned
        plot_model_comparison()
        plot_perlabel_finetuned()
    except Exception as exc:
        logger.warning("EDA chart generation after modeling failed (non-fatal): %s", exc)


def main() -> None:
    """Standalone entry point -- resolves device then runs the full modeling pipeline."""
    device = get_device()
    run_modeling_pipeline(device=device)


if __name__ == "__main__":
    main()
