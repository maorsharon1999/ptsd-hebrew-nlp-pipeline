# Changelog — Project Sasha

All modifications to this pipeline are documented here. Each entry includes the file changed, the nature of the change, and the supervisor/clinical source that motivated it.

---

## 2026-06-05 — Architectural Refactor Based on Supervisor Feedback

### Added
- **`CHANGELOG.md`** (this file) — established to track all pipeline modifications going forward.
- **`src/validation.py`** (new) — Stage 3.5 validation pipeline: realism test (LLM-based synthetic detection), annotation export (100-sentence CSV), and Cohen's Kappa inter-rater agreement calculator. Motivated by supervisor requirement to empirically validate synthetic data quality before committing to the training set.
- **`src/config.py`** — Added `GOLDEN_DATASET_PATH`, `REALISM_TEST_PATH`, `ANNOTATION_EXPORT_PATH`, `KAPPA_RESULTS_PATH`, `BASELINE_EVAL_PATH` path constants.

### Modified — `src/data_generation.py`
- Added `DSM5_CRITERIA` dictionary mapping all 8 PTSD symptom labels to their exact DSM-5 criterion cluster (B/C/D/E), sub-criterion codes, clinical definition, and — critically — hardcoded Hebrew linguistic markers and slang phrases extracted directly from the clinical mapping document (`זיהוי סימפטומים של PTSD בשיח.docx`). **Rationale:** supervisor mandated that synthetic data be grounded in formal DSM-5 literature, not generated from intuition.
- Added `dsm5_criterion: str` field to `DatasetScenario` and `DatasetExample` dataclasses to trace which DSM-5 sub-criterion was used to generate each sentence.
- Added `_pick_dsm5_criterion()` helper that selects the most specific DSM-5 sub-criterion for a given label set.
- Updated `DatasetPromptBuilder.build()` to inject Hebrew markers from `DSM5_CRITERIA` into the generation prompt — the LLM now receives explicit Hebrew words/phrases to use rather than translating English definitions at runtime.
- Updated `generate_dataset()` to log the DSM-5 criterion per example and include `dsm5_criterion` in all JSON serializations (dataset output + checkpoint).

### Modified — `src/quality_judge.py`
- **Critical change:** Removed `LABEL_MISMATCH` and `CLINICAL_LEAK` from `FAILURE_CODES`. The judge no longer evaluates whether text contains PTSD indicators or matches its labels. **Rationale:** this conflated two distinct tasks (realism evaluation vs. clinical classification). PTSD classification is the model's job, not the quality filter's.
- Replaced `_JUDGE_PROMPT_TEMPLATE` and `_JUDGE_PROMPT_OLLAMA` with realism-only prompts that evaluate ONLY: platform register match, naturalness, slang accuracy, and Hebrew grammar.
- Removed clinical term check from `rule_based_prefilter()` — clinical-adjacent language is now expected and should not be rejected.
- Removed `CLINICAL_LEAK` handling from `compute_feedback()`.

### Modified — `src/eda.py`
- Added `run_tfidf_lr_baseline()` — trains TF-IDF + OneVsRest(LogisticRegression) on split data and evaluates on train/test sets. Saves `artifacts/baseline_eval.json`. **Rationale:** supervisor directed that simple models belong in EDA, not in the main modeling stage.
- Added `plot_tfidf_splits()` → `visuals/10_tfidf_splits.png` (per-label F1 train vs test comparison).
- Added `plot_model_comparison()` → `visuals/09_model_comparison.png` (TF-IDF+LR vs other models, reads from `eval_results.json` if available).
- Added `plot_perlabel_finetuned()` → `visuals/11_perlabel_finetuned.png` (per-label P/R/F1 for fine-tuned model, reads from `eval_results.json`).
- Updated `run_eda_pipeline()` to call `run_tfidf_lr_baseline()` when split data exists.

### Modified — `src/modeling.py`
- **Removed** `train_baseline()` (TF-IDF + LR) — moved to `src/eda.py`.
- **Removed** `tune_thresholds()` — threshold tuning for TF-IDF moved to `src/eda.py`.
- **Removed** `evaluate()` (TF-IDF vectorizer-based) — replaced by inline evaluation in `eda.py`'s baseline function.
- **Removed** `zero_shot_llm_baseline()` — zero-shot mDeBERTa evaluation removed per supervisor directive to focus modeling stage on advanced neural models.
- **Renamed** `run_baseline()` → `run_modeling_pipeline()` to reflect its new singular focus on fine-tuned transformer training.
- Updated `fine_tune_transformer()` to return per-label precision/recall/F1 metrics alongside aggregate metrics.
- `eval_results.json` now only contains `finetuned_test` with per-label breakdown.

### Modified — `run_pipeline.py`
- Added `run_stage_3_5()` — orchestrates the validation pipeline (realism test + annotation export) between EDA and split stages.
- Added `--skip-validation` CLI flag to bypass Stage 3.5.
- Updated Stage 5 to call `run_modeling_pipeline()` (neural-only).
- Updated docstrings to reflect new pipeline structure.
