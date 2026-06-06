# Project Sasha — PTSD Symptom Detection in Hebrew
### Deck Content · 16 Slides · Run Date: 2026-06-02

---

## Slide 1 · Title Slide

**Title:** Project Sasha — Multi-Label PTSD Symptom Detection in Hebrew Military Text

**Subtitle:** End-to-end NLP pipeline · Synthetic data · 3-model comparison

> *(Add your name, course/institution, date)*

---

## Slide 2 · Problem Statement

- PTSD affects ~20–30% of combat veterans; informal self-disclosure is often the only signal
- No existing Hebrew NLP tool detects specific symptom types in informal text
- Goal: classify 8 PTSD symptom labels in Hebrew military-slang utterances
- Approach: build a fully synthetic labeled dataset + baseline classifier

**Key number:** 8 clinical labels · 4 informal platforms

> **No figure needed** (text slide)

---

## Slide 3 · Pipeline Overview

- 6-stage automated pipeline: Generate → Judge → EDA → Split → Model → Report
- Input: LLM prompt factory (synthetic Hebrew texts)
- Output: trained multi-label classifier + quality metrics + evaluation report
- Fully reproducible (seed 1240; all artifacts saved)

**Key number:** 6 pipeline stages · Runtime: single Python entry point (`run_pipeline.py`)

> **No figure needed** — or add a pipeline flow diagram if you have one

---

## Slide 4 · Synthetic Data Generation

- 2,000 synthetic Hebrew utterances generated via LLM (prompt_factory · seed 1240)
- 4 social platforms: WhatsApp, Tweet, Reddit, Diary (~500 each)
- 4 example types: positive_clear, implicit, hard_negative, ambiguous
- Severity levels: mild (53%), medium (29%), strong (18%)

**Numbers:**
- Total generated: **2,000**
- Platforms: WhatsApp=551 · Tweet=489 · Reddit=483 · Diary=475

> **📌 ADD FIGURE:**
> `visuals/05_platform_x_type.png`
> *(Stacked bar — record counts by platform × example type)*

---

## Slide 5 · Data Quality — LLM-as-Judge Filter

- G-Eval judge (Ollama llama3, temperature=0.1) reviewed all 2,000 samples
- Only 2 rejected (both flagged: UNNATURAL_ROBOTIC speech patterns)
- SHA1 cache enables fast re-runs without re-calling the LLM
- Recommended generation temperature set to 0.75 based on feedback

**Numbers:**
- Accepted: **1,998 / 2,000 (99.9%)**
- Rejection rate: **0.1%**
- Rejection cause: UNNATURAL_ROBOTIC (both cases)

> **No figure needed** — use a large "99.9%" callout number on the slide

---

## Slide 6 · Dataset — Label Distribution

- 8 PTSD symptom labels; multi-label (samples can have 0–3+ labels)
- Most frequent: sleep_disturbance (459), hypervigilance (416)
- Least frequent: functional_impairment (120), guilt_shame (145)
- 621 hard negatives (no label) included to train "none of the above"

**Numbers:**
| Label | Count |
|-------|-------|
| sleep_disturbance | 459 |
| hypervigilance | 416 |
| avoidance | 297 |
| anger_irritability | 249 |
| intrusive_memories | 181 |
| emotional_numbing | 159 |
| guilt_shame | 145 |
| functional_impairment | 120 |

> **📌 ADD FIGURE:**
> `visuals/01_label_marginals.png`
> *(Bar chart — per-label frequency sorted descending)*

---

## Slide 7 · Label Co-occurrence & Correlation

- Labels are largely independent — model must learn to distinguish each separately
- Mild co-occurrence between sleep_disturbance and hypervigilance
- Phi correlation matrix shows no dominant clusters
- Dataset designed to be discriminative, not redundant

**Numbers:** 8×8 co-occurrence matrix · phi range ≈ −0.1 to +0.3

> **📌 ADD FIGURE:**
> `visuals/02_label_cooccurrence.png` — heatmap of label pair counts
> *(OR use `visuals/02b_label_correlation.png` — phi correlation heatmap)*

---

## Slide 8 · Label Cardinality Distribution

- 40% of samples carry exactly 1 label (single symptom focus)
- 25% carry 2 labels; only 4% carry 3+
- 31% are hard negatives (0 labels)
- Low mean cardinality (1.01) reflects realistic informal self-disclosure

**Numbers:**
- 0 labels: **621 (31.1%)**
- 1 label: **805 (40.3%)**
- 2 labels: **495 (24.8%)**
- 3+ labels: **77 (3.9%)**
- Mean cardinality: **1.014**

> **📌 ADD FIGURE:**
> `visuals/03_cardinality.png`
> *(Histogram — label count per sample)*

---

## Slide 9 · Text Profile & Military Slang

- Short informal texts: mean 16.8 words, range 7–31 words per sample
- Lengths are consistent across platforms (controlled generation)
- 60.7% of samples contain at least one military slang token
- Top-20 slang terms reflect authentic IDF/combat-veteran register

**Numbers:**
- Mean words: **16.8** (σ=4.86) · Median: 17 · Range: 7–31
- Mean characters: **85.7**
- Slang coverage: **60.7%**

> **📌 ADD FIGURE:**
> `visuals/08_slang_top20.png` — top-20 military slang tokens
> *(Also consider `visuals/04_length_by_platform.png` — violin plot of word/char length by platform)*

---

## Slide 10 · Severity & Explicitness

- Mild severity dominates (53%) — realistic for social media
- Strong severity = 18% — clearest clinical signal
- Explicitness heatmap shows which symptoms appear more implicitly vs. explicitly
- Severity and explicitness vary independently across symptom types

**Numbers:**
- Mild: **1,057** · Medium: **585** · Strong: **356**

> **📌 ADD FIGURE:**
> `visuals/06_severity_x_label.png` — label frequency by severity
> *(OR `visuals/07_explicitness_x_label.png` — label frequency by explicitness)*

---

## Slide 11 · Train / Test Split

- Iterative Stratification (Sechidis et al., 2011) — multi-label aware
- JS divergence between train and test = 0.0019 (well below 0.05 threshold)
- All 8 labels present in both folds; all 3 sanity gates passed
- Fully reproducible: seed 1240

**Numbers:**
- Train: **1,499 (75%)** · Test: **499 (25%)**
- JS divergence: **0.0019**
- Seed: **1240**

> **No figure needed** — display the split table on slide

---

## Slide 12 · Modeling Approach

- Three-model bracket tests the full spectrum from classical to neural
- **Model A:** TF-IDF (unigrams+bigrams) + OneVsRest Logistic Regression
- **Model B:** Zero-shot · mDeBERTa-v3-base-mnli-xnli · no training required
- **Model C:** Fine-tuned · paraphrase-multilingual-MiniLM-L12-v2 · 5 epochs

**Key params:**
- TF-IDF: ngram (1,2), min_df=2, class_weight=balanced
- Fine-tune: lr=2e-5, batch=16, max_len=128, threshold=0.3, 5 epochs

> **No figure needed** (text/diagram slide)

---

## Slide 13 · Results — 3-Model Comparison

| Model | F1-Micro | F1-Macro | Precision | Recall |
|-------|----------|----------|-----------|--------|
| **TF-IDF + LR** | **0.919** | **0.889** | **0.921** | **0.916** |
| Fine-Tuned MiniLM | 0.571 | 0.280 | 0.661 | 0.502 |
| Zero-Shot mDeBERTa | 0.255 | 0.265 | 0.149 | 0.883 |

- TF-IDF dominates — classical NLP wins on a small synthetic dataset
- Zero-shot has excellent recall but floods with false positives (15% precision)
- Fine-tuned transformer collapses on rare labels despite training

> **📌 ADD FIGURE:**
> `visuals/09_model_comparison.png`
> *(Run `python src/generate_deck_charts.py` to generate)*

---

## Slide 14 · TF-IDF Deep Dive — Train / Val / Test

- Minimal overfitting: F1-macro spans only 7.7 points across splits
- Precision and recall are closely balanced (no precision–recall tradeoff needed)
- Strong generalization for a classical model on synthetic data

**Numbers (TF-IDF):**
| Split | F1-Macro | F1-Micro | Precision | Recall |
|-------|----------|----------|-----------|--------|
| Train | 0.966 | 0.970 | 0.942 | 0.994 |
| Val | 0.901 | 0.914 | 0.875 | 0.942 |
| Test | **0.889** | **0.919** | 0.921 | 0.916 |

> **📌 ADD FIGURE:**
> `visuals/10_tfidf_splits.png`
> *(Run `python src/generate_deck_charts.py` to generate)*

---

## Slide 15 · Fine-Tuned Per-Label Results

- Only 2 of 8 labels reach usable performance (F1 > 0.5)
- Collapse on 4 labels (F1=0.00) tied to small support in test set
- Model over-predicts frequent labels; ignores rare ones
- Confirms: N=1,998 too small for transformer fine-tuning on rare classes

**Numbers:**
| Label | F1 | Support |
|-------|----|---------|
| sleep_disturbance | **0.84** | 118 |
| hypervigilance | **0.74** | 106 |
| anger_irritability | 0.42 | 55 |
| avoidance | 0.18 | 73 |
| guilt_shame | 0.06 | 32 |
| emotional_numbing | **0.00** | 33 |
| functional_impairment | **0.00** | 22 |
| intrusive_memories | **0.00** | 47 |

> **📌 ADD FIGURE:**
> `visuals/11_perlabel_finetuned.png`
> *(Run `python src/generate_deck_charts.py` to generate)*

---

## Slide 16 · Limitations & Next Steps

- Dataset fully synthetic — no real patient or veteran data validated yet
- No inter-annotator agreement (IAA) measured — planned Week 10
- Rare labels need more samples (functional_impairment: only 120 total)
- Fine-tuned transformer needs significantly larger dataset to compete with TF-IDF

**Next steps:**
1. Scale dataset (target: 5,000–10,000 samples)
2. Human-in-the-loop validation (clinical expert review)
3. IAA measurement (Week 10)
4. Test on real Hebrew social-media text

> **No figure needed** — roadmap / next steps slide

---

# FIGURES CHECKLIST

## ✅ All 9 EDA charts — saved, ready to insert
All files are at:
`C:\Users\maor1\Desktop\newptsd0206\02.6\02.06\ptsd_pipeline\visuals\`

| File | Slide | Status |
|------|-------|--------|
| `01_label_marginals.png` | Slide 6 | ✅ Ready |
| `02_label_cooccurrence.png` | Slide 7 | ✅ Ready |
| `02b_label_correlation.png` | Slide 7 (alt) | ✅ Ready |
| `03_cardinality.png` | Slide 8 | ✅ Ready |
| `04_length_by_platform.png` | Slide 9 (alt) | ✅ Ready |
| `05_platform_x_type.png` | Slide 4 | ✅ Ready |
| `06_severity_x_label.png` | Slide 10 | ✅ Ready |
| `07_explicitness_x_label.png` | Slide 10 (alt) | ✅ Ready |
| `08_slang_top20.png` | Slide 9 | ✅ Ready |

## ⚠️ Missing charts — run this once to generate

```
cd C:\Users\maor1\Desktop\newptsd0206\02.6\02.06\ptsd_pipeline
python src/generate_deck_charts.py
```

| File produced | Slide | What it shows |
|--------------|-------|---------------|
| `visuals/09_model_comparison.png` | Slide 13 | Grouped bar — all 3 models × 4 metrics |
| `visuals/10_tfidf_splits.png` | Slide 14 | TF-IDF F1 across train / val / test |
| `visuals/11_perlabel_finetuned.png` | Slide 15 | Per-label F1 horizontal bar (color-coded pass/fail) |
