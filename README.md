# Low-Resource Aspect-Based Sentiment Analysis on Noisy Drug Reviews via Instruction-Tuned LLMs

A parameter-efficient, instruction-tuned **Qwen2.5-7B-Instruct + 4-bit QLoRA** framework for extracting **both implicit and explicit medical aspects** and their sentiment polarity from **noisy patient drug reviews** — trained on only **120 noisy reviews** and runnable completely on a **free Kaggle GPU (T4 16GB)**.

---

## 1. Research Motivation & Why Qwen2.5 + QLoRA?

### Base Paper Reference
- **Paper:** *Semantic-Enhanced Aspect-Based Sentiment Analysis (SEM-EABSA) for Drug Reviews* — R. Meena et al., *Intelligence-Based Medicine* (2026)
- **Dataset:** DrugRev (392,510 English reviews)
- **Reported Results (on 392,510 cleaned reviews):**
  | Model | Accuracy (%) | Precision | Recall | F1-Score |
  |---|---|---|---|---|
  | **BERT (SEM-EABSA)** | 93.5 ± 0.8 | 0.94 ± 0.01 | 0.93 ± 0.01 | 0.93 ± 0.01 |
  | **GAN-Based** | 80.0 ± 1.5 | 0.82 ± 0.02 | 0.78 ± 0.02 | 0.80 ± 0.02 |

### Key Gaps Addressed by Our System
| Limitation in Base Paper / Closed APIs | Our Proposed Solution (Qwen2.5-7B + QLoRA) |
|---|---|
| **Keyword-based aspect matching (Table 1)** misses implicit aspects (e.g., *"puking at 4am"*, *"lifesaver"*) | **Instruction-tuned LLM** semantically detects both explicit & implicit medical aspects |
| **BERT degrades heavily** on small, noisy datasets (drops to **66.67%** on 120 noisy samples) | **Few-shot QLoRA fine-tuning** reaches **85.71%** sentiment accuracy using only **120 noisy reviews** (3,200× less data) |
| **ChatGPT / closed APIs** violate medical privacy, cost money at scale, and are non-reproducible | **Open-source (Apache 2.0)**, runs **100% offline/locally** on a free 16 GB GPU with frozen **~165 MB** LoRA weights |
| **Untuned base LLMs** drift from strict medical schemas & rules (e.g., *"zero side effects"* → `Positive`) | **Completion-only QLoRA fine-tuning** locks outputs to the exact 5 SEM-EABSA aspects & `Aspect:Sentiment` format |

---

## 2. System Architecture

```mermaid
flowchart TD
    A["DrugRev Dataset (392,510 Reviews)\nNoisy Review Sampling (150 Real Noisy English Reviews)"] --> B["Stratified 80/20 Split\n(Zero Review Overlap)"]

    B --> C["Training Set\ntrain_en_120.csv (120 reviews)"]
    B --> D["Test Set\ntest_en_30.csv (30 reviews)"]

    C --> E["Completion-Only Instruction Formatter\n(System Prompt + 5 Medical Aspects + Loss Masked on Prompt)"]
    D --> F["Inference Prompt Formatter\n(Greedy Decoding, max_new_tokens=96)"]

    subgraph FT ["QLoRA Fine-Tuning Engine (Free Kaggle T4 16GB GPU)"]
        G["Base Model: Qwen/Qwen2.5-7B-Instruct\n(4-bit NF4 Quantization via bitsandbytes)"]
        H["LoRA Adapters\n(r=16, alpha=32, fp16, 4 Epochs, Attention + MLP Projections)"]
        G --> H
    end

    E --> FT
    FT --> I["Saved LoRA Weights\nqwen25_absa_lora (~165 MB)"]

    F --> I
    I --> J["Structured Aspect-Sentiment Output\n(Aspect1:Sentiment1 | Aspect2:Sentiment2)"]

    J --> K["Evaluation & Fair Benchmarking\n- vs Fair BERT (bert-base-uncased) on same 120/30 split\n- vs Fair SEM-EABSA (Table 1 Keywords + BERT) on same split"]
    I --> L["2-Cell Live Gradio Demo\n(live_demo_kaggle.ipynb — Zero Retraining)"]
```

---

## 3. Dataset Specification (English Phase — 150 Noisy Reviews)

Extracted directly from the **DrugRev** dataset (`DrugReviews.csv`, exact source used in SEM-EABSA), filtered for real-world patient noise (typos, informal contractions like `dont`/`didnt`/`wks`/`w/`, ALL CAPS, slang, mixed sentiments):

- **Total Reviews:** **150** (**342** labeled `(aspect, sentiment)` pairs, ~2.3 aspects per review)
- **Train Split:** `data/train_en_120.csv` (**120 reviews**)
- **Test Split:** `data/test_en_30.csv` (**30 reviews**, stratified, zero overlap)
- **CSV Format:** `review_id,review_text,aspect_sentiments`
- **Target Aspects (5 exact categories from SEM-EABSA Table 1):**
  - `Effectiveness` (105 pairs)
  - `Duration of Use` (86 pairs)
  - `Side Effects` (77 pairs)
  - `Dosage and Administration` (47 pairs)
  - `Cost and Insurance` (27 pairs)
- **Sentiment Polarities:** `Negative` (171) | `Positive` (89) | `Neutral` (82)

---

## 4. Experimental Results (Fair Apples-to-Apples Comparison)

All models below were trained on the **exact same `train_en_120.csv` (120 noisy reviews)** and evaluated on the **exact same `test_en_30.csv` (30 noisy reviews)** on Kaggle's free GPU:

### A. Overall Performance Comparison
| Model (Same 120 Train / 30 Noisy Test) | Accuracy / F1 (%) | Precision | Recall | F1-Score | Exact Match |
|---|---|---|---|---|---|
| **Fair BERT (`bert-base-uncased`) — Sentiment** | 66.67% | 0.67 | 0.67 | 0.67 | — |
| **Qwen2.5-7B QLoRA (Ours) — Sentiment** | **85.71%** *(+19.04%)* | **0.86** | **0.86** | **0.86** | — |
| **Fair SEM-EABSA (Table 1 Keywords + BERT) — E2E** | 52.43% | 0.68 | 0.43 | 0.52 | 8/30 (26.67%) |
| **Qwen2.5-7B QLoRA (Ours) — E2E ABSA** | **78.83%** *(+26.40%)* | **0.76** | **0.82** | **0.79** | **15/30 (50.00%)** |

### B. Per-Aspect F1 Breakdown (End-to-End Extraction on 30 Noisy Reviews)
| Medical Aspect | Fair SEM-EABSA (Keywords + BERT) F1 | Qwen2.5-7B QLoRA (Ours) F1 | Improvement |
|---|---|---|---|
| **Side Effects** | 0.38 *(Recall: 0.33)* | **0.93** *(Recall: 1.00)* | **+0.55** 🔥 |
| **Effectiveness** | 0.44 *(Recall: 0.30)* | **0.86** *(Recall: 0.86)* | **+0.42** 🚀 |
| **Cost and Insurance** | 0.67 *(Recall: 0.67)* | **0.80** *(Recall: 1.00)* | **+0.13** |
| **Dosage and Administration** | 0.71 *(Recall: 0.62)* | **0.74** *(Recall: 0.78)* | **+0.03** |
| **Duration of Use** | 0.53 *(Recall: 0.45)* | **0.59** *(Recall: 0.59)* | **+0.06** |

### Key Takeaways
- **Implicit Aspect Extraction:** SEM-EABSA's keyword rules missed **67% of Side Effects** and **70% of Effectiveness** mentions in noisy reviews. Our QLoRA-tuned Qwen2.5-7B achieved **100% recall on Side Effects (0.93 F1)** and **86% F1 on Effectiveness**.
- **Low-Resource Robustness:** With only **120 noisy training reviews**, Qwen2.5-7B outperformed fine-tuned BERT by **+19.04%** in sentiment accuracy and **+26.40%** in end-to-end ABSA F1.
- **Identified Bottleneck:** `Duration of Use` (0.59 F1) showed cross-aspect sentiment leakage (predicting `Positive`/`Negative` instead of `Neutral` on factual duration mentions when overall review sentiment is strong).

---

## 5. Project Structure

```text
research project/
├── README.md                                  # Project documentation & results (this file)
├── Low_Resource_ABSA_Noisy_Drug_Reviews.pptx  # Project presentation (slides)
├── absa drug reviews .pdf                     # Base reference paper (SEM-EABSA, 2026)
├── data/
│   ├── drug_reviews_en_150.csv                # Full 150 annotated noisy DrugRev reviews
│   ├── train_en_120.csv                       # 120 noisy training reviews
│   └── test_en_30.csv                         # 30 noisy test reviews (zero overlap)
└── notebooks/
    ├── qwen25_english_absa_kaggle.ipynb       # Main QLoRA fine-tuning & evaluation notebook
    ├── fair_bert_baseline_kaggle.ipynb        # Fair BERT + SEM-EABSA keyword baseline notebook
    └── live_demo_kaggle.ipynb                 # 2-cell Gradio live demo (loads saved LoRA weights)
```

---

## 6. Kaggle Environment & How to Run

| Setting | Value |
|---|---|
| Platform | Kaggle Notebooks (Free Tier) |
| Accelerator | **GPU T4 x2** (or P100 16GB) |
| Internet | **ON** |
| Hugging Face Token | **Not Required** (`Qwen/Qwen2.5-7B-Instruct` is ungated, Apache 2.0) |
| Training Runtime | ~10–15 minutes (4 epochs on 120 noisy reviews) |
| Live Demo Load Time | ~1 minute load + ~2 seconds per review (no retraining needed) |

---

## 7. Planned Next Improvements
1. **v2 Pipeline Upgrade (Same 120 Samples):** Multi-task instruction tuning (whole-review extraction + per-aspect focused sentiment verification) and 4-shot `Duration of Use` rules to eliminate cross-aspect sentiment leakage and push sentiment accuracy toward **93%+**.
2. **Phase 2 Multilingual Expansion:** Extend the verified pipeline across **5 languages** (English, Telugu, Spanish, German, Chinese).
