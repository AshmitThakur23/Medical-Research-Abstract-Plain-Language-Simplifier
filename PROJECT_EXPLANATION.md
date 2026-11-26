# Project Explanation & Academic Defense Guide (CSB306 · NLP-14)

**Project Title**: Medical Research Abstract Plain-Language Simplifier (*MedPlain AI*)  
**Course**: CSB306 — Natural Language Processing  
**Domain**: Healthcare NLP · Abstractive Simplification, Classical IR Baselines & Readability Telemetry  
**Core Engine**: Local Cached Hugging Face ONNX (`LaMini-Flan-T5-248M` & `DistilBART-CNN-6-6`) + Classical **TF-IDF Extractive Baseline** + Deterministic Readability & ROUGE/BLEU/OOV Evaluation Suite

---

## 1. Problem Statement & Real-World Healthcare Impact

Modern biomedical literature published on **PubMed** and **PLOS Medicine** is written in dense, specialist prose packed with statistical parentheticals (`hazard ratio, 0.79; 95% CI, 0.69 to 0.90; P<0.001`), niche acronyms (`NSCLC`, `SGLT2`, `ARIA-E`, `CDR-SB`), and multi-syllable clinical terminology (`pathological complete response`, `cerebrovascular adverse events`, `hematuria`).

- **Measured Corpus Difficulty (`npm run eda`, `n=16` across 8 specialties)**:
  - Technical abstracts average **Flesch-Kincaid Grade `18.93`** (`20.08` on full Phase 3 test abstracts), **Flesch Reading Ease `1.58 / 100`**, **`74.41%` OOV/specialized vocabulary**, and **`5.5–9.25` acronyms per abstract**.
  - Clinician-authored reference plain-language summaries average **Grade `11.49`**, **Reading Ease `41.09`**, and **`43.32%` specialized vocabulary**.
- **NIH / AMA Patient Communication Guideline**: Patient-facing medical summaries should target **Grade 6–10** so patients and families can understand treatment benefits, trial sizes, and side effects without misinterpreting clinical outcomes.

**Our Solution**: A fast, stateless, single-page NLP workstation and reproducible CSB306 evaluation suite that accepts any biomedical abstract (sample, pasted text, or multi-page PDF), scrubs journal artifacts, lets users compare a **Classical TF-IDF Baseline** directly against two **Local Hugging Face Seq2Seq Transformers (`Flan-T5` & `DistilBART`)**, and proves accessibility improvement via deterministic **Flesch-Kincaid Grade Level**, **Flesch Reading Ease**, **ROUGE-1/2/L**, **BLEU-4**, and **OOV Jargon Reduction**.

---

## 2. Step-by-Step Request Lifecycle Walkthrough

Tracing a single user request from click to rendered 50/50 comparison:

### Step 1: User Input (Zone 2 — Frontend `src/App.tsx`)
1. The user either:
   - Clicks one of 4 curated **PubMed / PLOS** Phase 3 trial pills (`src/lib/sampleCorpus.ts`),
   - Pastes custom medical text into the dark frosted-glass textarea, or
   - Uploads/drops a `.pdf` or `.txt` research paper.
2. If a `.pdf` is uploaded, the browser encodes it as base64 and posts to `POST /api/extract-pdf`. The backend extracts text **page-by-page** (`unpdf` with `mergePages: false`), strips repeating cross-page headers/footers and `ISSN`/`Vol.`/`No.`/`DOI`/URL lines, isolates the `ABSTRACT` block, and returns the cleaned text plus the exact `artifactsRemoved` count.
3. The user picks an engine—**`Flan-T5 (Seq2Seq)`** (default), **`DistilBART (Seq2Seq)`**, or **`TF-IDF (Baseline)`**—and clicks **Simplify Abstract**.
4. A GPU-composited pulsing scan bar (`animate-scan-sweep`) animates while inference runs.

### Step 2: Input Validation, Noise Scrubbing & Token Budgeting (`server.ts`)
1. `POST /api/simplify` validates that `abstractText` is non-empty and contains at least **20 words** (preventing degenerate Flesch-Kincaid math on short fragments).
2. `preprocessAbstract()` runs line-level and inline academic noise filters (`ISSN`, `Vol.`, `No.`, `DOI`, URLs, page numbers), rejoins PDF hyphenated line breaks (`-\n`), collapses irregular whitespace, and safely trims inputs exceeding `3,200` characters on a clean sentence boundary.

### Step 3A: Original Readability Scoring — Path A (`src/lib/readability.ts`)
1. `analyzeReadability(cleaned)` scores the **untouched cleaned original abstract**.
2. `maskNonSentencePeriods()` protects decimals (`13.8`, `0.79`, `P<0.001`) and academic abbreviations (`et al.`, `vs.`, `Dr.`, `Fig.`) before sentence splitting so statistical numbers are never miscounted as sentence boundaries.
3. Syllables are counted per word with vowel-group heuristics + silent-`e` and `-le` adjustments, matching Python `textstat` behavior.

### Step 3B: 3-Engine NLP Inference — Path B (`server.ts` & `src/lib/tfidfBaseline.ts`)
- **Mode 1 — Classical TF-IDF Baseline (`model: 'tfidf'`)**:
  - Splits sentences safely (protecting decimals/abbreviations), tokenizes and removes English stopwords, computes smoothed IDF (`log((N+1)/(df+1)) + 1`) across sentences, scores each sentence by length-normalized TF-IDF plus a light Results/Conclusions position prior, and extracts top-K sentences in original order (`~7–9 ms`).
- **Mode 2 & 3 — Local Hugging Face Seq2Seq (`flan-t5` & `bart`)**:
  1. `getSeq2SeqPipeline(mode)` retrieves the cached ONNX `q8` pipeline from RAM (`pipelineCache`), avoiding re-downloads.
  2. **Pre-Encoder Grounding (Encoder Copy Only)**: Strips dense CI/p-value parentheticals, applies domain-neutral lexical plain normalization, and applies **Inverted-Pyramid ordering** (`CONCLUSIONS` ahead of `RESULTS`) so Sentence #1 leads with the main clinical finding.
  3. **Beam Search Decoding**: Runs `@huggingface/transformers` with `num_beams: 4`, `repetition_penalty: 1.25`, `no_repeat_ngram_size: 3`, and `early_stopping: true`.
  4. **Post-Processing (`postProcessPlainLanguage()`)**: Applies decimal-safe `trimToCompleteSentences()`, repairs 8-bit drug-name typos/splits via prefix + Levenshtein matching, enforces the 3 plain-language rules, fixes English `a`/`an` agreement, splits >14-word compound sentences, deduplicates, and formats 4+ sentences into 2 scannable paragraphs.

### Step 4: Simplified Scoring & 50/50 Comparator Render (Zone 3 — `src/App.tsx`)
1. Runs the exact same `analyzeReadability()` on `simplifiedSummary` and computes `gradeDrop = round1(origFK - simpFK)` and `easeGain = round1(simpFRE - origFRE)`.
2. Left Glass Card (slate-indigo glow) shows the cleaned technical abstract + original HUD metrics; Right Glass Card (cyan-emerald glow) shows the simplified output + glowing neon emerald **Grade-Level Drop** impact badge.

---

## 3. Dataset Design, Splits & Exploratory Text Analysis (`npm run eda`)

To satisfy CSB306 evaluation standards, we built a curated **16-abstract paired simplification corpus** (`data/biomedical_simplification_dataset.json`) spanning **8 distinct medical specialties** with zero domain imbalance (`2 abstracts = 13%` per specialty):

- **Train Split (`n=8`, 50%)**: Used for linguistic pattern study and prompt/rule design.
- **Validation Split (`n=4`, 25%)**: Endocrinology, Pulmonology, Infectious Disease, Nephrology — used to audit unseen specialties and catch overfitting/rule bugs.
- **Held-Out Test Split (`n=4`, 25%)**: Cardiology (`PMID 34449189`), Oncology (`PMID 35403841`), Neurology (`PMID 36449413`), Immunology (`PMID 38091530`) — untouched final benchmark split.

**Measured EDA Statistics (`npm run eda`)**:
- **Technical Abstracts (`n=16`)**: Avg `117.44` words | FK Grade **`18.93`** | Reading Ease **`1.58`** | OOV/Specialized Vocab **`74.41%`** | Complex Words **`~32%`** | `5.50–9.25` acronyms/abstract.
- **Plain-Language References (`n=16`)**: Avg `45.44` words | FK Grade **`11.49`** | Reading Ease **`41.09`** | OOV/Specialized Vocab **`43.32%`**.

---

## 4. Measured Live 3-Model Benchmark Results (`npm run evaluate`)

Every number below is measured live from `POST /api/simplify` and persisted in `evaluation_results.json`:

### 4.1 Held-Out Test Split (`n=4` Phase 3 Clinical Trials)

| Model | Orig FK | Simp FK | Grade Drop | Orig FRE | Simp FRE | Ease Gain | ROUGE-1 | ROUGE-2 | ROUGE-L | BLEU-4 | OOV % After | Latency |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Classical TF-IDF Baseline** | 20.1 | 19.8 | `-0.3` | 0.8 | 3.0 | `+2.3` | 0.342 | 0.110 | 0.223 | 0.102 | 74.3% | **7 ms** |
| **DistilBART-CNN-6-6** | 20.1 | 11.3 | **`-8.8`** | 0.8 | 42.6 | **`+41.8`** | **0.581** | 0.352 | 0.435 | 0.262 | 46.9% | 5.37 s |
| **LaMini-Flan-T5-248M** | 20.1 | **9.6** | **`-10.5`** | 0.8 | **49.2** | **`+48.5`** | 0.568 | **0.354** | **0.438** | **0.272** | **45.9%** | 3.12 s |

### 4.2 Validation Split (`n=4` Unseen Specialties — Post-Fix)

| Model | Orig FK | Simp FK | Grade Drop | Orig FRE | Simp FRE | Ease Gain | ROUGE-1 | ROUGE-2 | ROUGE-L | BLEU-4 | OOV % After | Latency |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Classical TF-IDF Baseline** | 18.7 | 17.9 | `-0.8` | 1.2 | 8.6 | `+7.5` | 0.400 | 0.146 | 0.238 | **0.128** | 71.2% | **9 ms** |
| **DistilBART-CNN-6-6** | 18.7 | 14.9 | **`-3.9`** | 1.2 | 16.7 | **`+15.5`** | **0.441** | **0.167** | **0.278** | 0.122 | 53.2% | 7.17 s |
| **LaMini-Flan-T5-248M** | 18.7 | **14.4** | **`-4.3`** | 1.2 | **22.9`** | **`+21.8`** | 0.331 | 0.097 | 0.212 | 0.062 | **51.2%** | 2.05 s |

### 4.3 Per-Abstract Highlights (Held-Out Test · `LaMini-Flan-T5-248M`)
- **Cardiology (`PMID 34449189`)**: FK `19.8 → 8.0` (`-11.8`), FRE `1.9 → 57.2` (`+55.3`), ROUGE-1 `0.623`, BLEU-4 `0.394` (`2.1 s`).
- **Oncology (`PMID 35403841`)**: FK `21.5 → 12.1` (`-9.4`), FRE `0.0 → 32.2` (`+32.2`), ROUGE-1 `0.429`, BLEU-4 `0.115` (`2.6 s`).
- **Neurology (`PMID 36449413`)**: FK `20.0 → 8.1` (`-11.9`), FRE `0.0 → 56.1` (`+56.1`), ROUGE-1 `0.571`, BLEU-4 `0.244` (`3.9 s`).
- **Immunology (`PMID 38091530`)**: FK `19.0 → 10.2` (`-8.8`), FRE `1.1 → 51.4` (`+50.3`), ROUGE-1 `0.650`, BLEU-4 `0.335` (`3.9 s`).

---

## 5. Error Analysis & Engineering Case Studies (5 Concrete Cases)

1. **Case 1 — Why Classical TF-IDF Fails Simplification (`plos-immunology` & `val-pulm-10`)**:
   - On `plos-immunology`, TF-IDF extracted `"Lipid nanoparticle-encapsulated mRNA vaccines encoding stabilized prefusion F glycoprotein..."` and **increased** Flesch-Kincaid Grade from `19.0 → 21.3` (`-2.3` regression).
   - **Root Cause**: Inverse Document Frequency rewards rare, specialized words—which in biomedical abstracts are the exact multi-syllable jargon terms patients struggle to read!
2. **Case 2 — Cross-Specialty Lexical Over-Generalization Caught on Validation (`val-nephro-12` — FIXED)**:
   - On the first validation run, an Oncology-oriented mapping (`disease progression → cancer growth`) accidentally rewrote `"kidney disease progression"` in a Chronic Kidney Disease trial into **`"kidney cancer growth"`**!
   - **Fix & Measured Gain**: Updating the rule to domain-neutral `disease worsening` eliminated the cancer hallucination completely and increased Nephrology BART ROUGE-1 from `0.477 → 0.500` and ROUGE-L from `0.273 → 0.300`.
3. **Case 3 — 8-Bit Quantized Drug-Name Subword Corruption (`val-endo-09`, `val-pulm-10`)**:
   - Rare INN drug names (`tirzepatide`, `tezepelumab`) fragment into 4–5 subwords; under INT8 (`q8`) quantization, `Flan-T5` mapped `tirzepatide` → **`Triglyceride`** and `tezepelumab` → **`tzepelumamab`**, while `BART` split `tirzepatide` → `tirzep atide`.
   - **Mitigation**: Prefix + Levenshtein repair against source tokens catches split/edit typos (`Empag liflozin` → `Empagliflozin`), while real-word substitutions (`Triglyceride`) motivate NER copy-locking in future work.
4. **Case 4 — Compact 248M Decoder Numeric & Comparative Drift (`plos-neurology`, `val-infect-11`)**:
   - On Neurology, `LaMini-Flan-T5-248M` occasionally drifted a decimal (`+1.66` → **`+11.26`**); on HIV validation (`val-infect-11`), it appended `"with lower viral suppression levels"` after stating superior viral suppression.
   - **Takeaway**: Demonstrates honestly why compact 248M CPU models need a post-decoding numeric assertion + NLI entailment gate before clinical deployment.
5. **Case 5 — Multi-Page PDF Page-Break Header/Footer Leak (Real 2-Page PDF — FIXED)**:
   - A real 2-page PDF spliced `International Journal of Linguistics ISSN 1948-5425 2019, Vol. 11, No. 2 www.macrothink.org/ijl34` mid-abstract under `mergePages: true`.
   - **Fix**: Switched to `mergePages: false`, cross-page edge fingerprinting, and inline `ISSN`/`Vol.`/`No.`/URL regex scrubbers. Verified live: **`artifactsRemoved: 6`**, **`0`** leaked tokens.

---

## 6. CSB306 Teacher Presentation & Viva Defense Q&A

**Q1: Why did you build a TF-IDF baseline when you already had Flan-T5 and DistilBART?**  
> A strong NLP project proves *why* neural Transformers are necessary instead of assuming it. Our live benchmark shows TF-IDF runs in `7 ms` with zero hallucinations, yet drops FK Grade by only `-0.3` (and even makes Immunology *harder*, `19.0 → 21.3`) because IDF mathematically prioritizes rare medical jargon. Switching to `LaMini-Flan-T5-248M` achieves `-10.5` grade levels and `+96%` higher ROUGE-L.

**Q2: Why did Validation ROUGE scores come out lower than Held-Out Test ROUGE scores?**  
> Two transparent reasons: (1) Our 4 validation abstracts are intentionally shorter (`~92` words vs. `~186` words on Test) and come from 4 unseen specialties with brand-new drug names (`tirzepatide`, `tezepelumab`, `dolutegravir`), exposing higher OOV subword corruption under `q8` quantization; (2) DistilBART (`0.441` ROUGE-1) outperformed Flan-T5 (`0.331`) on those unseen specialties, demonstrating why offering *both* Seq2Seq models is valuable.

**Q3: How do you prevent Flesch-Kincaid scores from being fooled by decimals like `P<0.001` or `13.8%`?**  
> `src/lib/readability.ts` runs `maskNonSentencePeriods()` before sentence segmentation, masking periods inside decimals and abbreviations (`et al.`, `vs.`, `Dr.`, `Fig.`) so statistical values never inflate sentence counts or fake low grade levels.

**Q4: What are the three plain-language rules and how were they validated?**  
> Derived from biomedical-to-lay linguistics literature: (1) **Inverted Pyramid** (lead with main clinical outcome), (2) **Acronym Expansion** (spell out specialized acronyms while keeping universal ones like `DNA`, `HIV`, `MRI`), and (3) **Jargon Substitution**. Importantly, validation-split error analysis caught an oncology bias (`disease progression → cancer growth`) on Nephrology and proved the importance of domain-neutral mappings (`disease worsening`).

**Q5: Why run `@huggingface/transformers` locally via ONNX instead of calling an external LLM API?**  
> Local ONNX `q8` models cached in `.hf-cache/` and Express RAM guarantee genuine Hugging Face Seq2Seq tokenization and beam search (`num_beams=4`) with zero API keys, zero `402`/`503` cloud failures during viva grading, strict patient-text privacy, and fast `2.1–5.4 s` local inference.

**Q6: How does your app handle multi-page PDFs and malformed inputs?**  
> `unpdf` extracts pages individually (`mergePages: false`), fingerprints repeating headers/footers across pages, strips `ISSN`/`Vol.`/`No.`/`DOI`/URL noise, rejoins hyphenated line breaks, and isolates `ABSTRACT` before `INTRODUCTION`. Empty/<20-word text (`400`), oversized PDFs >12 MB (`413`), and scanned image-only PDFs (`422`) all return clean, structured error messages without crashing the server.
