# CSB306: Natural Language Processing — Project Report & 6-Slide Deck

**Project ID**: NLP-14 · **Title**: Medical Research Abstract Plain-Language Simplifier (*MedPlain AI*)  
**Author**: Ashmit Thakur · **Repository**: `https://github.com/AshmitThakur23/Medical-Research-Abstract-Plain-Language-Simplifier`  
**Core Stack**: TypeScript · React 19 · Express · Local Hugging Face ONNX (`LaMini-Flan-T5-248M`, `DistilBART-CNN-6-6`) · Classical TF-IDF Baseline · `unpdf`

---

## Slide 1 — Problem Statement & Healthcare Motivation

### The Clinical Readability Gap
- **Real-World Barrier**: Peer-reviewed clinical abstracts on **PubMed** and **PLOS Medicine** are written at **Flesch-Kincaid Grade 18.9–21.5** (doctoral/specialist level) with a **Flesch Reading Ease of ~1 / 100**.
- **Patient Communication Standard**: The **NIH** and **American Medical Association (AMA)** recommend **Grade 6–10** for patient-facing health summaries so non-specialists can grasp treatment efficacy, sample sizes, and side effects.
- **Why Trivial Keyword Rules Fail**: Naive find-and-replace leaves dense academic sentence structures (`25–40` words/sentence), buried results, and statistical parentheticals (`hazard ratio, 0.79; 95% CI, 0.69–0.90; P<0.001`) intact.

### Project Objective
Build a **stateless, privacy-preserving, 100% local NLP workstation** that:
1. Accepts pasted abstracts, curated PubMed/PLOS trials, or multi-page `.pdf` papers.
2. Compares a **Classical TF-IDF Extractive Baseline** against two **Local Seq2Seq Transformers (`DistilBART` & `Flan-T5`)**.
3. Proves accessibility impact quantitatively via **ROUGE-1/2/L**, **BLEU-4**, **OOV Jargon Reduction**, **Flesch-Kincaid Grade Drop**, and **Flesch Reading Ease Gain**.

---

## Slide 2 — Dataset Construction & Exploratory Text Analysis (EDA)

### Curated Paired Simplification Corpus (`data/biomedical_simplification_dataset.json`)
- **Size & Split**: **16 paired clinical trial abstracts + plain-language reference summaries**, partitioned strictly with zero leakage:
  - **Train Split**: `8` abstracts (`50%`) — used for linguistic pattern analysis & prompt/rule design.
  - **Validation Split**: `4` abstracts (`25%`) — used for iterative error analysis & hyperparameter/rule tuning.
  - **Held-Out Test Split**: `4` abstracts (`25%`) — untouched Phase 3 clinical trials (PubMed/PLOS) for final benchmarking.
- **Domain Imbalance Check**: Perfectly balanced across **8 medical specialties** (`2 abstracts = 13%` each): *Cardiology, Oncology, Neurology, Immunology, Endocrinology, Pulmonology, Infectious Disease, Nephrology*.

### Key EDA Findings (`npm run eda`)
| Metric | Technical Abstracts (`n=16`) | Plain-Language References (`n=16`) | Complexity Gap |
| :--- | :---: | :---: | :---: |
| **Mean Word Count** | `117.4` words (`186.5` on Test) | `45.4` words (`55.0` on Test) | `~61%` compression |
| **Mean Flesch-Kincaid Grade** | **`18.93`** (`20.08` on Test) | **`11.49`** | **`-7.4` Grade Levels** |
| **Mean Flesch Reading Ease** | **`1.58`** (`0.75` on Test) | **`41.09`** | **`+39.5` Ease Points** |
| **OOV / Specialized Jargon Rate** | **`74.41%`** | **`43.32%`** | **`-31.1%` OOV Jargon** |
| **Acronym Density** | `5.50–9.25` acronyms/abstract | Near-zero specialized acronyms | Heavy acronym burden |

---

## Slide 3 — Preprocessing & End-to-End NLP Architecture

### Handling Real-World Biomedical Edge Cases
1. **Multi-Page PDF Page-Break Scrubber (`POST /api/extract-pdf`)**:
   - Uses `unpdf` with `mergePages: false` to preserve page boundaries.
   - Fingerprints repeating top-3/bottom-3 lines across pages and strips `ISSN`, `Vol.`, `No.`, `DOI`, URLs (`www.macrothink.org/ijl34`), and standalone page numbers before isolating the `ABSTRACT` block.
2. **Decimal-Safe Tokenization & Readability (`src/lib/readability.ts`)**:
   - Masks statistical decimals (`13.8%`, `P<0.001`, `+1.21`) and abbreviations (`et al.`, `vs.`, `Dr.`) before sentence splitting so Flesch-Kincaid scores are never distorted.
3. **Pre-Encoder Grounding + 3 Linguistic Simplification Rules (`server.ts`)**:
   - **Rule 1 — Inverted Pyramid**: Reorders `CONCLUSIONS` before `RESULTS` in the encoder copy so Sentence #1 states the primary clinical outcome.
   - **Rule 2 — Acronym Expansion**: Expands dense acronyms (`NSCLC`, `SGLT2`, `ARIA-E`, `CF`) while keeping universal ones (`DNA`, `HIV`, `AIDS`, `MRI`).
   - **Rule 3 — Jargon Substitution**: Swaps specialist terms (`hematuria` → `blood in the urine`, `salicylic acid` → `aspirin`) using domain-neutral phrasing.

### Stateless Local Inference Architecture
- **No Database · No Auth · No Paid Cloud APIs**: ONNX `q8` models are downloaded once into `.hf-cache/` and cached in Express RAM (`pipelineCache`), serving local CPU inference in **`~2.1–5.4 s`**.

---

## Slide 4 — Classical Baseline vs. Transformer Models Comparison

### Why We Compare Three Distinct Architectures

| Dimension | Classical Baseline: **TF-IDF Extractive** (`src/lib/tfidfBaseline.ts`) | Transformer 1: **DistilBART-CNN-6-6** (ONNX `q8`) | Transformer 2: **LaMini-Flan-T5-248M** (ONNX `q8`, Default) |
| :--- | :--- | :--- | :--- |
| **Paradigm** | Statistical Bag-of-Words Extractive IR | Pretrained Abstractive Seq2Seq | Instruction-Tuned Abstractive Seq2Seq |
| **Mechanism** | Smoothed IDF + normalized TF sentence scoring + light Results/Conclusions position prior | 6-layer encoder / 6-layer decoder with beam search (`num_beams=4`) | Pre-encoder grounding + Inverted Pyramid + beam search (`num_beams=4`, `repetition_penalty=1.25`) |
| **Jargon Handling** | **Copies jargon verbatim** (high IDF favors rare medical words!) | Paraphrases & compresses clauses + 3 plain-language rules | Aggressive plain-English rewriting + 3 plain-language rules |
| **Avg Latency** | **`7–9 ms`** | `5.37 s` (Test) / `7.17 s` (Val) | **`3.12 s`** (Test) / **`2.05 s`** (Val) |
| **Best Use Case** | Lower-bound scientific baseline | Highest lexical precision on unseen specialties | Best patient readability (`Grade 9.6`, `-10.5` drop) |

---

## Slide 5 — Quantitative Evaluation & 5 Concrete Error Cases

### Live Measured Results (`npm run evaluate` → `evaluation_results.json`)

**Held-Out Test Split (`n = 4`: Cardiology, Oncology, Neurology, Immunology)**
| Model | Orig FK → Simp FK | Grade Drop | FRE Gain | ROUGE-1 | ROUGE-2 | ROUGE-L | BLEU-4 | OOV % After |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **TF-IDF (Baseline)** | `20.1 → 19.8` | `-0.3` | `+2.3` | `0.342` | `0.110` | `0.223` | `0.102` | `74.3%` |
| **DistilBART-CNN** | `20.1 → 11.3` | **`-8.8`** | **`+41.8`** | **`0.581`** | `0.352` | `0.435` | `0.262` | `46.9%` |
| **LaMini-Flan-T5-248M** | `20.1 → 9.6` | **`-10.5`** | **`+48.5`** | `0.568` | **`0.354`** | **`0.438`** | **`0.272`** | **`45.9%`** |

**Validation Split (`n = 4`: Endocrinology, Pulmonology, Infectious Disease, Nephrology — Post-Fix)**
| Model | Orig FK → Simp FK | Grade Drop | FRE Gain | ROUGE-1 | ROUGE-2 | ROUGE-L | BLEU-4 | OOV % After |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **TF-IDF (Baseline)** | `18.7 → 17.9` | `-0.8` | `+7.5` | `0.400` | `0.146` | `0.238` | **`0.128`** | `71.2%` |
| **DistilBART-CNN** | `18.7 → 14.9` | **`-3.9`** | **`+15.5`** | **`0.441`** | **`0.167`** | **`0.278`** | `0.122` | `53.2%` |
| **LaMini-Flan-T5-248M** | `18.7 → 14.4` | **`-4.3`** | **`+21.8`** | `0.331` | `0.097` | `0.212` | `0.062` | **`51.2%`** |

### 5 Concrete Error Analysis Cases
1. **TF-IDF Jargon Regression (`plos-immunology`)**: Selected dense vaccine biochemistry sentences (`"stabilized prefusion F glycoprotein"`), **increasing** FK Grade from `19.0 → 21.3` (`-2.3` regression). *Lesson*: IDF inherently penalizes simplicity.
2. **Cross-Specialty Glossary Leak (`val-nephro-12` — Caught & Fixed!)**: An oncology rule (`disease progression → cancer growth`) mislabeled `"kidney disease progression"` as `"kidney cancer growth"`. Fixing it to domain-neutral `disease worsening` eliminated the error and raised Nephrology BART ROUGE-1 from `0.477 → 0.500`.
3. **INT8 Quantized Drug Corruption (`val-endo-09`, `val-pulm-10`)**: Rare OOV drug names broke under `q8` weights (`tirzepatide → Triglyceride`, `tezepelumab → tzepelumamab`). Prefix + Levenshtein repair catches split/edit typos, but real-word collisions remain an edge case.
4. **Numeric & Comparative Drift (`plos-neurology`, `val-infect-11`)**: `LaMini-Flan-T5-248M` occasionally drifted a decimal (`+1.66 → +11.26`) or added a contradictory tail (`"with lower viral suppression levels"`). Shows why 248M zero-shot models benefit from factual verification.
5. **Multi-Page PDF Running Header Leak (Real 2-Page PDF — Caught & Fixed!)**: `mergePages: true` spliced `ISSN 1948-5425 ... www.macrothink.org/ijl34` mid-abstract; fixed via `mergePages: false` + cross-page edge fingerprinting (`artifactsRemoved: 6`, `0` residual noise).

---

## Slide 6 — Live Interactive Demo & Future Scope

### Interactive 4K Bio-Tech Dark Glassmorphism Demo (`http://localhost:3000`)
- **Zone 1 (Header)**: Minimal futuristic title + live `Seq2Seq NLP Ready` engine badge.
- **Zone 2 (Command Box)**: 4 PubMed/PLOS clinical trial pills, custom paste box, `.pdf`/`.txt` drag-and-drop uploader, and **live 3-model switcher** (`Flan-T5` · `DistilBART` · `TF-IDF Baseline`).
- **Zone 3 (50/50 Comparator)**: Side-by-side glass cards (Slate-Indigo technical vs. Cyan-Emerald simplified) with live **Flesch-Kincaid Grade**, **Reading Ease**, and glowing emerald **Grade-Level Drop** HUD strip.

### Future Scope & Research Roadmap
1. **Domain-Specific LoRA Fine-Tuning**: Fine-tune `Flan-T5-Large` or `BioBART` on the full **PLOS / eLife Plain-Language Summaries (PLS)** corpus (`~30,000+` pairs) using a free Colab T4 GPU to eliminate OOV drug errors and raise unseen-specialty ROUGE-1 above `0.65`.
2. **Automated Numerical & Clinical Faithfulness Verifier**: Add a lightweight post-decoding numeric assertion + NLI entailment check (e.g., `DeBERTa-v3-NLI`) to flag or reject any summary that alters a dosage, percentage, or clinical direction (`+1.66` vs. `+11.26`).
3. **Constrained Biomedical Entity Copying**: Integrate a biomedical NER tagger (`scispaCy` / `BioBERT-NER`) so INN drug names (`tirzepatide`, `tezepelumab`) are copy-locked during decoding.
4. **Multilingual Patient Summaries**: Extend the final stage to generate culturally accurate patient summaries in Hindi and Spanish alongside English readability telemetry.
