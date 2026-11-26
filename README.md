<div align="center">

<img src="docs/banner.svg" alt="MedPlain AI — Medical Abstract Simplifier | Plain-Language NLP" width="100%" />

<br />

<table>
  <tr>
    <td align="center"><img src="https://img.shields.io/badge/SYSTEM-ONLINE-00ff9d?style=for-the-badge&labelColor=0b0f19" alt="System Online" /></td>
    <td align="center"><img src="https://img.shields.io/badge/MODELS-3_ACTIVE-00d8ff?style=for-the-badge&labelColor=0b0f19" alt="3 Models Active" /></td>
    <td align="center"><img src="https://img.shields.io/badge/GRADE_DROP--10.5_AVG-facc15?style=for-the-badge&labelColor=0b0f19" alt="Average Grade Drop -10.5" /></td>
    <td align="center"><img src="https://img.shields.io/badge/ROUGE--1-0.581_PEAK-a855f7?style=for-the-badge&labelColor=0b0f19" alt="Peak ROUGE-1 0.581" /></td>
    <td align="center"><img src="https://img.shields.io/badge/ENGINE-LOCAL_ONNX-ff007f?style=for-the-badge&labelColor=0b0f19" alt="Local ONNX Engine" /></td>
  </tr>
</table>

<p>
  <img src="https://img.shields.io/badge/TYPESCRIPT-5.8-00ff9d?style=for-the-badge&logo=typescript&logoColor=white&labelColor=0b0f19" alt="TypeScript" />
  <img src="https://img.shields.io/badge/REACT-19-00d8ff?style=for-the-badge&logo=react&logoColor=white&labelColor=0b0f19" alt="React 19" />
  <img src="https://img.shields.io/badge/EXPRESS-4.x-a855f7?style=for-the-badge&logo=express&logoColor=white&labelColor=0b0f19" alt="Express" />
  <img src="https://img.shields.io/badge/HUGGING_FACE-ONNX_Q8-ff007f?style=for-the-badge&logo=huggingface&logoColor=white&labelColor=0b0f19" alt="Hugging Face Transformers" />
  <img src="https://img.shields.io/badge/SEQ2SEQ-FLAN--T5_%7C_BART-facc15?style=for-the-badge&labelColor=0b0f19" alt="Flan-T5 and BART" />
</p>
<p>
  <img src="https://img.shields.io/badge/BASELINE-TF--IDF-38bdf8?style=for-the-badge&labelColor=0b0f19" alt="TF-IDF Baseline" />
  <img src="https://img.shields.io/badge/TAILWIND-V4-06b6d4?style=for-the-badge&logo=tailwindcss&logoColor=white&labelColor=0b0f19" alt="Tailwind CSS" />
  <img src="https://img.shields.io/badge/VITE-8.x-c084fc?style=for-the-badge&logo=vite&logoColor=white&labelColor=0b0f19" alt="Vite" />
  <img src="https://img.shields.io/badge/LICENSE-MIT-00ff9d?style=for-the-badge&labelColor=0b0f19" alt="MIT License" />
</p>

</div>

```text
███╗   ███╗███████╗██████╗ ██████╗ ██╗      █████╗ ██╗███╗   ██╗     █████╗ ██╗
████╗ ████║██╔════╝██╔══██╗██╔══██╗██║     ██╔══██╗██║████╗  ██║    ██╔══██╗██║
██╔████╔██║█████╗  ██║  ██║██████╔╝██║     ███████║██║██╔██╗ ██║    ███████║██║
██║╚██╔╝██║██╔══╝  ██║  ██║██╔═══╝ ██║     ██╔══██║██║██║╚██╗██║    ██╔══██║██║
██║ ╚═╝ ██║███████╗██████╔╝██║     ███████╗██║  ██║██║██║ ╚████║    ██║  ██║██║
╚═╝     ╚═╝╚══════╝╚═════╝ ╚═╝     ╚══════╝╚═╝  ╚═╝╚═╝╚═╝  ╚═══╝    ╚═╝  ╚═╝╚═╝
```

<div align="center">

> 🧬 **CSB306: Natural Language Processing (NLP-14)** — Local Seq2Seq Medical Research Abstract Plain-Language Simplifier & Quantitative Readability Comparator. Powered by **Hugging Face ONNX (`LaMini-Flan-T5-248M` & `DistilBART-CNN`)** · **Classical TF-IDF Baseline** · **Multi-Page PDF Scrubber** · **Bio-Tech Dark Glassmorphism UI**.

<p>
  <a href="#-quick-start"><img src="https://img.shields.io/badge/🚀_QUICK_START-00e676?style=for-the-badge&labelColor=00e676" alt="Quick Start" /></a>
  <a href="#-system-architecture--workflows"><img src="https://img.shields.io/badge/🏗️_ARCHITECTURE-00d8ff?style=for-the-badge&labelColor=00d8ff" alt="Architecture" /></a>
  <a href="#-nlp-models--classical-baseline-comparison"><img src="https://img.shields.io/badge/🤖_MODELS-facc15?style=for-the-badge&labelColor=facc15" alt="Models" /></a>
  <a href="#-quantitative-evaluation--benchmarks"><img src="https://img.shields.io/badge/📊_BENCHMARKS-a855f7?style=for-the-badge&labelColor=a855f7" alt="Benchmarks" /></a>
  <a href="#-error-analysis--failure-modes-5-concrete-cases"><img src="https://img.shields.io/badge/🔍_ERROR_ANALYSIS-ff007f?style=for-the-badge&labelColor=ff007f" alt="Error Analysis" /></a>
  <a href="#-project-structure"><img src="https://img.shields.io/badge/📁_STRUCTURE-38bdf8?style=for-the-badge&labelColor=38bdf8" alt="Structure" /></a>
</p>

</div>

---

## 🎯 Two Core NLP Modules

<table width="100%">
  <tr>
    <td width="50%" align="center" valign="top">
      <h3>🧬 Module 1 — Seq2Seq Plain-Language Simplifier</h3>
      <p><b>Express + Local Hugging Face ONNX (Flan-T5 / DistilBART) + unpdf</b></p>
      <p>
        Paste an abstract or upload a multi-page PDF → Strips journal headers, ISSN &amp; page breaks → Runs cached Seq2Seq beam search with 3 evidence-based plain-language rules → Computes side-by-side Flesch-Kincaid Grade &amp; Reading Ease HUD
      </p>
      <p>
        <code>Port 3000</code> · <code>Local ONNX q8</code> · <code>Zero External APIs</code> · <code>50/50 Glass UI</code>
      </p>
    </td>
    <td width="50%" align="center" valign="top">
      <h3>📊 Module 2 — CSB306 Baseline &amp; Evaluation Suite</h3>
      <p><b>Classical TF-IDF Extractive Baseline + ROUGE / BLEU-4 / OOV Audit</b></p>
      <p>
        16 paired clinical abstracts across 8 balanced specialties (Train=8, Val=4, Test=4) → Runs reproducible EDA &amp; 3-model live benchmarks → Measures ROUGE-1/2/L, BLEU-4, FKGL drop, Reading Ease gain &amp; OOV jargon reduction
      </p>
      <p>
        <code>npm run eda</code> · <code>npm run evaluate</code> · <code>TF-IDF vs. Transformers</code> · <code>5 Error Cases</code>
      </p>
    </td>
  </tr>
</table>

> **Companion CSB306 Deliverables Included in This Repository:**
> - 📑 **[`PROJECT_REPORT_SLIDES.md`](./PROJECT_REPORT_SLIDES.md)** — 6-Slide Presentation Deck & 2–3 Page Summary (Rubric Deliverable 4)
> - 🎓 **[`PROJECT_EXPLANATION.md`](./PROJECT_EXPLANATION.md)** — Deep-Dive Technical Architecture & CSB306 Viva Defense Q&A
> - 📈 **[`evaluation_results.json`](./evaluation_results.json)** — Raw Per-Abstract JSON Outputs for All 3 Models Across Validation & Held-Out Test Splits

---

## 🏗️ System Architecture & Workflows

### 🧬 Module 1 — Plain-Language Simplification & Multi-Page PDF Pipeline (`Port 3000`)

```mermaid
flowchart TD
    A(["📄 User Input<br/>PubMed/PLOS Pill · Custom Text · PDF/TXT Upload"]) --> B["🖥️ React 19 Bio-Tech Glass UI<br/>src/App.tsx · 3-Zone 4K Layout"]
    B --> C{"📂 Input Type?"}

    C -->|".pdf Upload"| D["🧹 POST /api/extract-pdf<br/>unpdf mergePages: false<br/>Cross-Page Header/Footer Fingerprinting<br/>ISSN · Vol. · No. · DOI · URL Scrubber"]
    C -->|"Text / Sample"| E["⚡ POST /api/simplify<br/>server.ts · Validator & Cleaner<br/>≥20 Words · Hyphen Rejoin · 3,200 Char Cap"]
    D --> E

    E --> F["📐 Path A: Original Readability<br/>src/lib/readability.ts<br/>Decimal-Safe Flesch-Kincaid Grade<br/>&amp; Flesch Reading Ease"]
    E --> G{"🧠 Selected NLP Engine"}

    G -->|"Classical Baseline"| H["📉 TF-IDF Extractive Scorer<br/>src/lib/tfidfBaseline.ts<br/>Smoothed IDF + Position Prior<br/>~7 ms CPU"]
    G -->|"Seq2Seq Default"| I["🤖 LaMini-Flan-T5-248M<br/>ONNX q8 Cached in .hf-cache/<br/>Pre-Encoder Grounding + Beam Search<br/>~3.1 s CPU"]
    G -->|"Seq2Seq Secondary"| J["🤖 DistilBART-CNN-6-6<br/>ONNX q8 Cached in .hf-cache/<br/>Abstractive Beam Search (beams=4)<br/>~5.4 s CPU"]

    I --> K["✨ 3 Plain-Language Rules Post-Processor<br/>1. Inverted Pyramid (Lead with Main Finding)<br/>2. Expand Acronyms (CF → cystic fibrosis)<br/>3. Swap Jargon + 8-Bit Drug Spelling Repair"]
    J --> K

    H --> L["📊 Path B: Simplified Readability<br/>Identical Deterministic Formula<br/>gradeDrop = origFK - simpFK<br/>easeGain = simpFRE - origFRE"]
    K --> L
    F --> M(["💎 50/50 Split-Screen Glass Comparator<br/>Left: Technical Abstract (Slate-Indigo)<br/>Right: Patient Summary (Cyan-Emerald)<br/>HUD Readability Strip + Neon Grade Drop"])
    L --> M

    classDef emerald fill:#052e1e,stroke:#00ff9d,stroke-width:2px,color:#ecfdf5;
    classDef cyan fill:#062535,stroke:#00d8ff,stroke-width:2px,color:#ecfeff;
    classDef amber fill:#2d1f04,stroke:#facc15,stroke-width:2px,color:#fef9c3;
    classDef purple fill:#1f0d36,stroke:#a855f7,stroke-width:2px,color:#f3e8ff;
    classDef pink fill:#33091f,stroke:#ff007f,stroke-width:2px,color:#fce7f3;
    classDef slate fill:#111827,stroke:#64748b,stroke-width:1.5px,color:#f1f5f9;

    class A,M emerald;
    class B,D,E,F cyan;
    class H,I,J amber;
    class C,G purple;
    class K,L pink;
```

### 📊 Module 2 — CSB306 Evaluation & Error Analysis Pipeline (`npm run eda` & `npm run evaluate`)

```mermaid
flowchart TD
    A(["📚 Curated Biomedical Corpus<br/>data/biomedical_simplification_dataset.json<br/>16 Paired Abstracts · 8 Balanced Specialties"]) --> B["🔀 Stratified Data Split<br/>Train: 8 (50%) · Validation: 4 (25%) · Test: 4 (25%)"]

    B --> C["🔬 Exploratory Text Analysis<br/>scripts/eda_and_preprocess.ts<br/>Specialty Balance · Word Length<br/>OOV Jargon % · Acronym Density"]
    B --> D["⚙️ Live 3-Model Benchmark Runner<br/>scripts/evaluate_models.ts<br/>Queries POST /api/simplify for<br/>TF-IDF · DistilBART · Flan-T5"]

    D --> E["📏 Deterministic NLP Metrics<br/>src/lib/nlpMetrics.ts<br/>ROUGE-1 · ROUGE-2 · ROUGE-L<br/>Add-1 Smoothed BLEU-4 · OOV %"]
    D --> F["📐 Readability Delta Metrics<br/>src/lib/readability.ts<br/>Flesch-Kincaid Grade Drop<br/>Flesch Reading Ease Gain"]

    E --> G["💾 evaluation_results.json<br/>Per-Sample + Split Aggregates"]
    F --> G
    C --> H(["🔎 Error Analysis &amp; Iteration<br/>5 Concrete Failure Modes Identified<br/>e.g., Nephrology Cross-Specialty Rule Fix"])
    G --> H

    classDef emerald fill:#052e1e,stroke:#00ff9d,stroke-width:2px,color:#ecfdf5;
    classDef cyan fill:#062535,stroke:#00d8ff,stroke-width:2px,color:#ecfeff;
    classDef amber fill:#2d1f04,stroke:#facc15,stroke-width:2px,color:#fef9c3;
    classDef purple fill:#1f0d36,stroke:#a855f7,stroke-width:2px,color:#f3e8ff;
    classDef pink fill:#33091f,stroke:#ff007f,stroke-width:2px,color:#fce7f3;

    class A,H emerald;
    class B,C cyan;
    class D amber;
    class E,F purple;
    class G pink;
```

---

## 🔬 Problem Framing, Preprocessing & Exploratory Text Analysis (EDA)

### Why Biomedical Simplification Matters
Biomedical abstracts on **PubMed** and **PLOS Medicine** average **Flesch-Kincaid Grade 18.9–21.5** (post-doctoral reading level) with a **Flesch Reading Ease of 0.8–1.6 / 100**, far above the **NIH / AMA Grade 6–10** guideline for patient communication. Our system addresses four real NLP preprocessing edge cases:
1. **Multi-Page PDF Noise**: Page breaks splice running journal headers/footers (`ISSN 1948-5425 2019, Vol. 11, No. 2 www.macrothink.org/ijl34`) mid-abstract. Solved via page-by-page `unpdf` extraction (`mergePages: false`), cross-page edge fingerprinting, and academic metadata regex scrubbing.
2. **Statistical Decimal & Abbreviation Traps**: Values like `P<0.001`, `13.8%`, `et al.`, and `vs.` break naive `.`-based sentence splitters. Solved via `maskNonSentencePeriods()` before sentence segmentation and readability scoring.
3. **Extreme OOV / Specialized Medical Vocabulary**: **74.41%** of content tokens in the source abstracts fall outside common everyday vocabulary (drug INN names like `empagliflozin`, `tezepelumab`, `dolutegravir`, plus 5.5–9.25 acronyms per abstract).
4. **Domain Imbalance Prevention**: Our evaluation corpus balances **8 distinct clinical specialties** equally (**2 abstracts = 13% each**): Cardiology, Oncology, Neurology, Immunology, Endocrinology, Pulmonology, Infectious Disease, and Nephrology.

### Live EDA Audit (`npm run eda`)

| Split | Abstracts | Share | Orig Words | Orig FK Grade | Orig FRE | Orig OOV Jargon % | Mean Acronyms | Ref Words | Ref FK Grade | Ref FRE | Ref OOV % |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Train** | 8 | 50% | 95.5 | 18.48 | 2.21 | 74.85% | 5.63 | 42.9 | 10.73 | 43.60 | 44.61% |
| **Validation** | 4 | 25% | 92.3 | 18.70 | 1.15 | 72.45% | 5.50 | 41.0 | 12.20 | 37.78 | 44.00% |
| **Held-Out Test** | 4 | 25% | 186.5 | 20.08 | 0.75 | 75.47% | 9.25 | 55.0 | 12.30 | 39.38 | 40.05% |
| **Overall Corpus** | **16** | **100%** | **117.4** | **18.93** | **1.58** | **74.41%** | **6.50** | **45.4** | **11.49** | **41.09** | **43.32%** |

> **Target Complexity Gap**: Technical abstracts require an average drop of **`-7.4 Grade Levels`** and **`+39.5 Reading Ease`** points (with a `~31%` reduction in OOV jargon rate) to match clinician-authored plain-language references.

---

## 🤖 NLP Models & Classical Baseline Comparison

To satisfy rigorous NLP modeling standards (going far beyond keyword rules), MedPlain AI implements and compares **one classical IR baseline** against **two local Transformer encoder-decoder models**—all selectable live in the UI and benchmarked identically via `npm run evaluate`:

| Model | Family & Architecture | Decoding / Scoring Strategy | Local Runtime | Key Strength | Primary Limitation |
| :--- | :--- | :--- | :---: | :--- | :--- |
| **`TF-IDF` (Baseline)** | Classical Statistical IR (`src/lib/tfidfBaseline.ts`) | Smoothed IDF + normalized TF sentence scoring + light Results/Conclusions position prior (top-K extraction) | **7–9 ms** CPU | Instantaneous, zero hallucinations, 100% verbatim clinical faithfulness | **Fails at simplification**: IDF mathematically rewards rare medical jargon, leaving FK Grade at `19.8` (`-0.3` drop) |
| **`DistilBART-CNN-6-6`** | Pretrained Transformer Seq2Seq (`Xenova/distilbart-cnn-6-6`, ONNX `q8`) | 6-encoder / 6-decoder distilled BART with beam search (`num_beams=4`, `no_repeat_ngram_size=3`) + 3 plain-language rules | **5.4 s** CPU | Highest lexical faithfulness on Held-Out Test (**ROUGE-1 `0.581`**) and Validation (**ROUGE-1 `0.441`**) | Slightly higher grade level (`11.3`) and slower CPU decoding than Flan-T5 |
| **`LaMini-Flan-T5-248M`** *(Default)* | Instruction-Tuned Transformer Seq2Seq (`Xenova/LaMini-Flan-T5-248M`, ONNX `q8`) | Pre-encoder grounding + Inverted-Pyramid ordering + beam search (`num_beams=4`, `repetition_penalty=1.25`) + 3 rules | **2.1–3.1 s** CPU | **Deepest readability drop (`-10.5` grades to Grade `9.6`)**, highest **ROUGE-L (`0.438`)**, **BLEU-4 (`0.272`)**, & lowest OOV (`45.9%`) | Compact 248M `q8` weights occasionally alter decimals or misspell rare OOV drugs |

### Three Evidence-Based Plain-Language Rules (Guided by Biomedical Linguistics Research)
1. **Inverted Pyramid (Lead with Main Finding)**: Reorders `CONCLUSIONS` ahead of dense `BACKGROUND`/`METHODS` during encoding so the patient immediately reads the clinical outcome in Sentence #1.
2. **Medical Acronym Expansion**: Expands domain-specific acronyms (`NSCLC` → `lung cancer`, `SGLT2` → `heart-protecting pills`, `CF` → `cystic fibrosis`, `ARIA-E` → `brain scan changes`) while retaining universally understood terms (`DNA`, `HIV`, `AIDS`, `MRI`).
3. **Jargon-to-Everyday Substitution**: Replaces multi-syllable technical terminology (`hematuria` → `blood in the urine`, `salicylic acid` → `aspirin`, `myocardial infarction` → `heart attack`, `dyspnea` → `shortness of breath`) using domain-neutral mappings verified across all 8 specialties.

---

## 📊 Quantitative Evaluation & Benchmarks

All results below are **100% live-measured** from `npm run evaluate` (stored verbatim in [`evaluation_results.json`](./evaluation_results.json))—zero synthetic or hand-edited numbers.

### Held-Out Test Split (`n = 4`: Cardiology · Oncology · Neurology · Immunology)

| Model | Orig FK | Simp FK | Grade Drop | Orig FRE | Simp FRE | Ease Gain | ROUGE-1 | ROUGE-2 | ROUGE-L | BLEU-4 | OOV % After | Avg Latency |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Classical TF-IDF (Baseline)** | 20.1 | 19.8 | `-0.3` | 0.8 | 3.0 | `+2.3` | 0.342 | 0.110 | 0.223 | 0.102 | 74.3% | **7 ms** |
| **DistilBART-CNN (Seq2Seq)** | 20.1 | 11.3 | **`-8.8`** | 0.8 | 42.6 | **`+41.8`** | **0.581** | 0.352 | 0.435 | 0.262 | 46.9% | 5.37 s |
| **LaMini-Flan-T5-248M (Default)** | 20.1 | **9.6** | **`-10.5`** | 0.8 | **49.2** | **`+48.5`** | 0.568 | **0.354** | **0.438** | **0.272** | **45.9%** | 3.12 s |

### Validation Split (`n = 4`: Endocrinology · Pulmonology · Infectious Disease · Nephrology — Post-Fix)

| Model | Orig FK | Simp FK | Grade Drop | Orig FRE | Simp FRE | Ease Gain | ROUGE-1 | ROUGE-2 | ROUGE-L | BLEU-4 | OOV % After | Avg Latency |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Classical TF-IDF (Baseline)** | 18.7 | 17.9 | `-0.8` | 1.2 | 8.6 | `+7.5` | 0.400 | 0.146 | 0.238 | **0.128** | 71.2% | **9 ms** |
| **DistilBART-CNN (Seq2Seq)** | 18.7 | 14.9 | **`-3.9`** | 1.2 | 16.7 | **`+15.5`** | **0.441** | **0.167** | **0.278** | 0.122 | 53.2% | 7.17 s |
| **LaMini-Flan-T5-248M (Default)** | 18.7 | **14.4** | **`-4.3`** | 1.2 | **22.9** | **`+21.8`** | 0.331 | 0.097 | 0.212 | 0.062 | **51.2%** | 2.05 s |

> **Key Scientific Takeaway**: On the held-out clinical trial test split, switching from the classical **TF-IDF extractive baseline** to **LaMini-Flan-T5-248M** improves **ROUGE-1 by +66% (`0.342 → 0.568`)**, **ROUGE-L by +96% (`0.223 → 0.438`)**, **BLEU-4 by +167% (`0.102 → 0.272`)**, slashes **OOV jargon by 28.4 percentage points (`74.3% → 45.9%`)**, and drops reading difficulty by **`-10.5` grade levels** into the patient-friendly **Grade 9.6** band.

---

## 🔍 Error Analysis & Failure Modes (5 Concrete Cases)

Honest failure inspection on our Validation & Test splits uncovered five concrete error modes—two solved directly in code and three documented as inherent boundaries of compact 248M INT8 CPU Transformers:

| # | Failure Mode & Sample ID | Observed Concrete Output | Root Cause | Status / Engineering Mitigation |
| :---: | :--- | :--- | :--- | :--- |
| **1** | **Extractive Jargon Regression**<br/>`TF-IDF` on `plos-immunology` & `val-pulm-10` | Selected *"Lipid nanoparticle-encapsulated mRNA vaccines encoding stabilized prefusion F glycoprotein..."* → FK Grade **worsened** `19.0 → 21.3` (`-2.3` regression). | IDF (`log((N+1)/(df+1))+1`) mathematically assigns the highest weight to rare multi-syllable biomedical jargon. | **Proves baseline limitation**: motivates abstractive Seq2Seq Transformers over extractive IR. |
| **2** | **Cross-Specialty Glossary Over-Generalization**<br/>`BART` & `Flan-T5` on `val-nephro-12` (Nephrology) | Initial run turned `"kidney disease progression"` into **`"kidney cancer growth"`** on a Chronic Kidney Disease trial! | An oncology-biased regex rule (`disease progression → cancer growth`) fired globally on Nephrology text. | **FIXED after validation audit**: changed rule to domain-neutral `disease worsening`. Nephrology BART ROUGE-1 rose `0.477 → 0.500` & ROUGE-L `0.273 → 0.300` with zero cancer hallucination. |
| **3** | **INT8 Quantized Drug-Name Subword Corruption**<br/>`Flan-T5` on `val-endo-09` & `val-pulm-10`; `BART` on `val-endo-09` | Novel OOV INN drugs mutated under `q8` decoding: `tirzepatide` → **`Triglyceride`** / `tirzep atide`; `tezepelumab` → **`tzepelumamab`**. | Rare drug names split into 4–5 BPE/SentencePiece subwords; INT8 quantization shifts logits toward frequent medical tokens (`Triglyceride`). | **Partially mitigated**: prefix + Levenshtein repair fixes split/1–2 edit typos (`Empag liflozin`), while real-word substitutions require constrained drug-entity copying (future scope). |
| **4** | **Compact-Model Numeric & Direction Drift**<br/>`Flan-T5` on `plos-neurology` & `val-infect-11` | Altered CDR-SB score `+1.66` → **`+11.26`** on Neurology; appended contradictory `"with lower viral suppression levels"` on HIV validation. | Zero-shot 248M decoders lack an explicit numerical faithfulness verifier when compressing long comparative clauses. | **Documented limitation**: Future scope adds post-decoding regex numeric assertion + NLI contradiction check against the source abstract. |
| **5** | **Multi-Page PDF Page-Break Header/Footer Leak**<br/>Real 2-page PDF test | Naive `mergePages: true` spliced `International Journal of Linguistics ISSN 1948-5425 2019, Vol. 11, No. 2 www.macrothink.org/ijl34` directly into the middle of the abstract. | Merged PDF text erases page boundaries, fusing repeating running headers/footers and glued page-number URLs (`ijl34`) into body prose. | **FIXED & Verified**: Switched to `mergePages: false`, cross-page top/bottom edge fingerprinting, and inline ISSN/Vol./URL scrubbers (`artifactsRemoved: 6`, `0` residual noise). |

---

## 🔌 Backend REST API Reference

| Endpoint | Method | Purpose | Request / Response Highlights |
| :--- | :---: | :--- | :--- |
| `/api/health` | `GET` | Server & local ONNX cache readiness | Returns `{ status: "ok", mode: "local-hf-transformers", modelsReady: [...] }` |
| `/api/extract-pdf` | `POST` | Page-by-page PDF extraction & noise scrubbing | Body: `{ filename, base64 }` (max 12 MB) → Returns `{ abstractText, pageCount, artifactsRemoved, extractedSection }` |
| `/api/simplify` | `POST` | Runs cleaning, readability scoring & selected NLP model | Body: `{ abstractText, model: "flan-t5" \| "bart" \| "tfidf" }` → Returns original/simplified texts, FK Grade, Reading Ease, `gradeDrop`, `easeGain`, `latencyMs` |

> **Strict Privacy & Architectural Boundaries**: Stateless design — **no database**, **no user login/authentication**, and **no external paid LLM APIs**.

---

## 📁 Project Structure

```text
Medical-Research-Abstract-Plain-Language-Simplifier/
├── docs/
│   └── banner.svg                         # Custom Bio-Tech neon SVG hero banner
├── data/
│   └── biomedical_simplification_dataset.json  # 16 paired abstracts · 8 specialties · Train/Val/Test
├── scripts/
│   ├── eda_and_preprocess.ts              # CSB306 Exploratory Text Analysis & corpus balance audit
│   └── evaluate_models.ts                 # Live 3-model benchmark runner (TF-IDF vs BART vs Flan-T5)
├── src/
│   ├── App.tsx                            # 3-Zone Bio-Tech Dark Glassmorphism single-page UI
│   ├── index.css                          # Tailwind CSS v4 + glass surfaces + GPU scan-sweep animation
│   ├── main.tsx                           # React 19 entry point
│   └── lib/
│       ├── readability.ts                 # Deterministic Flesch-Kincaid Grade & Reading Ease engine
│       ├── nlpMetrics.ts                  # ROUGE-1/2/L, Add-1 Smoothed BLEU-4, OOV & acronym metrics
│       ├── tfidfBaseline.ts               # Classical TF-IDF Extractive Sentence-Scoring Baseline
│       ├── sampleCorpus.ts                # 4 curated PubMed & PLOS clinical trial demo abstracts
│       └── types.ts                       # Shared TypeScript interfaces (HfModelMode, API responses)
├── server.ts                              # Express server + cached local ONNX pipelines + PDF scrubber
├── evaluation_results.json                # Generated live benchmark report (Val + Test splits)
├── PROJECT_REPORT_SLIDES.md               # CSB306 Deliverable 4: 6-slide presentation & report summary
├── PROJECT_EXPLANATION.md                 # Deep-dive technical walkthrough & CSB306 viva Q&A
├── LICENSE                                # MIT License
├── package.json                           # Dependencies & reproducible scripts (dev, eda, evaluate, build)
└── README.md                              # Project showcase & CSB306 documentation
```

---

## 🚀 Quick Start

### 1. Install Dependencies & Start the Workstation
```bash
npm install
npm run dev
```
Open **`http://localhost:3000`**. On first boot, `@huggingface/transformers` automatically downloads and caches the quantized ONNX weights (`Xenova/LaMini-Flan-T5-248M` & `Xenova/distilbart-cnn-6-6`) inside `.hf-cache/` so all subsequent runs work completely offline on CPU.

### 2. Run CSB306 Reproducible NLP Scripts
```bash
# 1. Run Exploratory Text Analysis & 8-Specialty Imbalance Check
npm run eda

# 2. Run Full 3-Model Evaluation (TF-IDF vs. DistilBART vs. Flan-T5)
#    (Keep `npm run dev` running in another terminal on Port 3000)
npm run evaluate

# 3. Verify Production TypeScript & Vite Build
npm run lint && npm run build
```

---

## 🐙 Push This Code to Your GitHub Repository

Run these copy-paste commands in your local terminal inside the exported project folder to publish cleanly to **`https://github.com/AshmitThakur23/Medical-Research-Abstract-Plain-Language-Simplifier.git`** (note that `.hf-cache/` and `node_modules/` are automatically ignored via `.gitignore`):

```bash
# 1. Initialize Git and set main branch
git init -b main

# 2. Stage all project source files, datasets, scripts, SVG banner, license & docs
git add .

# 3. Create your commit
git commit -m "feat: CSB306 NLP-14 Medical Abstract Simplifier with TF-IDF baseline, Flan-T5/BART ONNX, EDA & eval suite"

# 4. Link your GitHub repository (replace if origin already exists)
git remote remove origin 2>/dev/null || true
git remote add origin https://github.com/AshmitThakur23/Medical-Research-Abstract-Plain-Language-Simplifier.git

# 5. Push to GitHub
git push -u origin main
```

> **Tip**: If your remote repository was initialized on GitHub with an empty README or License, run `git push -u origin main --force` once to replace the placeholder with this complete codebase.

---

<div align="center">

**Built for CSB306: Natural Language Processing (NLP-14)** · Licensed under the **[MIT License](./LICENSE)**

</div>
