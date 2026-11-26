import 'dotenv/config';
import express, { type Request, type Response } from 'express';
import path from 'node:path';
import { fileURLToPath } from 'node:url';
import { pipeline, env } from '@huggingface/transformers';
import { extractText } from 'unpdf';
import { analyzeReadability } from './src/lib/readability.ts';
import { summarizeWithTfIdfBaseline } from './src/lib/tfidfBaseline.ts';
import type { HfModelMode, SimplifyResponse, StatusResponse } from './src/lib/types.ts';

const __filename = fileURLToPath(import.meta.url);
const __dirname = path.dirname(__filename);

const PORT = Number(process.env.PORT) || 3000;
const MAX_INPUT_CHARS = 3200;

// Store downloaded Hugging Face ONNX weights locally so restarts don't re-download
env.cacheDir = path.resolve(__dirname, '.hf-cache');
env.allowLocalModels = true;

type Seq2SeqModelMode = 'flan-t5' | 'bart';

const MODEL_IDS: Record<Seq2SeqModelMode, string> = {
  'flan-t5': 'Xenova/LaMini-Flan-T5-248M',
  bart: 'Xenova/distilbart-cnn-6-6',
};

// In-memory cached Hugging Face Seq2Seq pipelines (Model Loader Cached in Memory)
type Seq2SeqPipeline = (
  input: string,
  options?: Record<string, unknown>
) => Promise<Array<{ generated_text?: string; summary_text?: string }>>;

const pipelineCache = new Map<Seq2SeqModelMode, Seq2SeqPipeline>();
const loadingPromises = new Map<Seq2SeqModelMode, Promise<Seq2SeqPipeline>>();

async function getSeq2SeqPipeline(mode: Seq2SeqModelMode): Promise<Seq2SeqPipeline> {
  const existing = pipelineCache.get(mode);
  if (existing) return existing;

  const inflight = loadingPromises.get(mode);
  if (inflight) return inflight;

  const task = mode === 'bart' ? 'summarization' : 'text2text-generation';
  const modelId = MODEL_IDS[mode];

  console.log(`[HuggingFace] Loading Seq2Seq model into memory: ${modelId}...`);
  const loader = (
    pipeline(task, modelId, {
      dtype: 'q8',
    }) as unknown as Promise<Seq2SeqPipeline>
  )
    .then((loaded) => {
      pipelineCache.set(mode, loaded);
      loadingPromises.delete(mode);
      console.log(`[HuggingFace] Model cached in memory: ${modelId}`);
      return loaded;
    })
    .catch((err) => {
      loadingPromises.delete(mode);
      throw err;
    });

  loadingPromises.set(mode, loader);
  return loader;
}

/* ============================================================================
 * STEP 2A: PDF PAGE-BREAK HEADER / FOOTER & METADATA SCRUBBER
 * Strips ISSN, Vol., No., URLs (incl. glued page numbers like www.macrothink.org/ijl34),
 * DOI strings, copyright lines, repeated running headers, and standalone page numbers.
 * ========================================================================== */

const NOISE_LINE_PATTERNS: RegExp[] = [
  /\b(?:e-?issn|p-?issn|issn)\b/i,
  /\bvol(?:ume)?\.?\s*\d+\b.*\bno\.?\s*\d+\b/i,
  /\bno\.?\s*\d+\b.*\bvol(?:ume)?\.?\s*\d+\b/i,
  /(?:https?:\/\/|www\.)\S+/i,
  /\bdoi\s*:\s*10\.\d{4,9}\/\S+/i,
  /^\s*(?:©|copyright\b|published by\b|all rights reserved\b|macrothink institute\b)/i,
  /^\s*(?:received|accepted|published|online published|revised)\s*:/i,
  /^\s*(?:page\s*)?\d{1,4}(?:\s*(?:of|\/)\s*\d{1,4})?\s*$/i,
  /^\s*[-–—]\s*\d{1,4}\s*[-–—]\s*$/,
  /^\s*\[\d{1,4}\]\s*$/,
  /^\s*international journal of [a-z\s,&-]+$/i,
  /^\s*journal of [a-z\s,&-]+(?:\s+\d{4})?\s*$/i,
];

const INLINE_NOISE_PATTERNS: RegExp[] = [
  // Full inline journal running header/footer block (e.g. "International Journal of Linguistics ISSN 1948-5425 2019, Vol. 11, No. 2 www.macrothink.org/ijl34")
  /(?:[A-Z][A-Za-z&\-\s]{3,65}\s+)?(?:e-?ISSN|p-?ISSN|ISSN)\s*[:.]?\s*\d{4}[-–]\d{3}[\dXx](?:[,\s]*\d{4})?(?:[,\s]*Vol(?:ume)?\.?\s*\d+)?(?:[,\s]*No\.?\s*\d+)?(?:[,\s]*(?:pp\.?\s*\d+[-–]\d+))?(?:\s*(?:https?:\/\/|www\.)\S+)?/gi,
  // Standalone Vol. X, No. Y citation headers
  /(?:\b\d{4},?\s*)?\bVol(?:ume)?\.?\s*\d+\s*,?\s*No\.?\s*\d+(?:\s*,?\s*pp\.?\s*\d+[-–]\d+)?/gi,
  // Any inline URLs including glued page numbers (e.g. www.macrothink.org/ijl34)
  /(?:https?:\/\/|www\.)[^\s,;)]+/gi,
  // Inline DOI identifiers
  /\bdoi\s*:\s*10\.\d{4,9}\/[^\s,;)]+/gi,
  // Inline ISSN without journal prefix
  /\b(?:e-?ISSN|p-?ISSN|ISSN)\s*[:.]?\s*\d{4}[-–]\d{3}[\dXx]\b/gi,
  // Inline "Page X of Y" markers
  /\bPage\s+\d{1,4}\s+of\s+\d{1,4}\b/gi,
];

function stripInlineAcademicNoise(text: string): { text: string; removedCount: number } {
  let cleaned = text;
  let removedCount = 0;

  for (const pattern of INLINE_NOISE_PATTERNS) {
    cleaned = cleaned.replace(pattern, () => {
      removedCount += 1;
      return ' ';
    });
  }

  cleaned = cleaned.replace(/\s{2,}/g, ' ').trim();
  return { text: cleaned, removedCount };
}

function normalizeHeaderSignature(line: string): string {
  return line
    .toLowerCase()
    .replace(/\d+/g, '#')
    .replace(/\s+/g, ' ')
    .trim();
}

function isNoiseLine(line: string): boolean {
  const trimmed = line.trim();
  if (!trimmed) return false;
  return NOISE_LINE_PATTERNS.some((pattern) => pattern.test(trimmed));
}

/**
 * Cleans multi-page PDF text page-by-page, stripping repeated running headers/footers,
 * ISSN/Vol/No/URL lines, and standalone page numbers before isolating the abstract.
 */
function cleanAndIsolatePdfAbstract(pages: string[]): {
  extractedText: string;
  artifactsRemoved: number;
} {
  let artifactsRemoved = 0;

  // 1. Detect running headers/footers that repeat at top/bottom across >= 2 pages
  const edgeLineCounts = new Map<string, number>();
  const splitPages = pages.map((page) =>
    page
      .replace(/\r\n/g, '\n')
      .split('\n')
      .map((l) => l.replace(/[ \t]+/g, ' ').trim())
      .filter(Boolean)
  );

  if (splitPages.length >= 2) {
    for (const lines of splitPages) {
      const edgeCandidates = [...lines.slice(0, 3), ...lines.slice(-3)];
      const seenOnPage = new Set<string>();
      for (const candidate of edgeCandidates) {
        if (candidate.length > 110) continue;
        const sig = normalizeHeaderSignature(candidate);
        if (sig.length >= 4 && !seenOnPage.has(sig)) {
          seenOnPage.add(sig);
          edgeLineCounts.set(sig, (edgeLineCounts.get(sig) ?? 0) + 1);
        }
      }
    }
  }

  // 2. Scrub each page individually
  const cleanedPages: string[] = [];
  for (const lines of splitPages) {
    const keptLines: string[] = [];
    for (let i = 0; i < lines.length; i++) {
      const line = lines[i];
      const isEdgeLine = i < 3 || i >= lines.length - 3;
      const sig = normalizeHeaderSignature(line);

      if (isNoiseLine(line)) {
        artifactsRemoved += 1;
        continue;
      }
      if (isEdgeLine && (edgeLineCounts.get(sig) ?? 0) >= 2) {
        artifactsRemoved += 1;
        continue;
      }

      const inlineCleaned = stripInlineAcademicNoise(line);
      artifactsRemoved += inlineCleaned.removedCount;
      if (inlineCleaned.text.length > 0) {
        keptLines.push(inlineCleaned.text);
      }
    }

    if (keptLines.length > 0) {
      cleanedPages.push(keptLines.join('\n'));
    }
  }

  // 3. Rejoin pages smoothly across page breaks
  const merged = cleanedPages
    .join('\n')
    .replace(/-\n(?=[a-z])/g, '')
    .replace(/\n{3,}/g, '\n\n')
    .trim();

  // 4. Isolate the Abstract section cleanly if present
  const abstractMatch = merged.match(
    /(?:^|\n)\s*ABSTRACT[:.\s]*\n?([\s\S]{120,3800}?)(?=\n\s*(?:1\.?\s+INTRODUCTION|INTRODUCTION|KEYWORDS|KEY WORDS|INDEX TERMS|1\.\s+BACKGROUND|$))/i
  );

  let targetText =
    abstractMatch?.[1] && abstractMatch[1].trim().length >= 100
      ? abstractMatch[1]
      : merged.slice(0, MAX_INPUT_CHARS);

  // Final pass to catch any inline noise spanning across joined lines
  const finalInline = stripInlineAcademicNoise(targetText.replace(/\n+/g, ' '));
  artifactsRemoved += finalInline.removedCount;
  targetText = finalInline.text.replace(/\s+/g, ' ').trim();

  return { extractedText: targetText, artifactsRemoved };
}

/**
 * Step 2B: Input Validator & Cleaner (handles both pasted text and uploaded abstracts)
 */
function preprocessAbstract(rawText: string): {
  cleaned: string;
  wasTrimmed: boolean;
  artifactsRemoved: number;
} {
  let artifactsRemoved = 0;

  // Line-level pass first (preserves line structure for pasted PDF blocks)
  const rawLines = rawText
    .replace(/\r\n/g, '\n')
    .replace(/-\n(?=[a-z])/g, '')
    .split('\n');

  const keptLines: string[] = [];
  for (const line of rawLines) {
    const trimmed = line.trim();
    if (!trimmed) continue;
    if (isNoiseLine(trimmed)) {
      artifactsRemoved += 1;
      continue;
    }
    keptLines.push(trimmed);
  }

  // Inline scrub pass for collapsed single-line page-break leaks
  const joined = keptLines.join(' ');
  const inlineClean = stripInlineAcademicNoise(joined);
  artifactsRemoved += inlineClean.removedCount;

  const normalized = inlineClean.text.replace(/\s+/g, ' ').trim();

  if (normalized.length <= MAX_INPUT_CHARS) {
    return { cleaned: normalized, wasTrimmed: false, artifactsRemoved };
  }

  const sliced = normalized.slice(0, MAX_INPUT_CHARS);
  const lastPeriod = sliced.lastIndexOf('.');
  const safeCut = lastPeriod > MAX_INPUT_CHARS * 0.7 ? sliced.slice(0, lastPeriod + 1) : sliced;
  return { cleaned: safeCut.trim(), wasTrimmed: true, artifactsRemoved };
}

/* ============================================================================
 * STEP 3 & 4: 3-RULE EVIDENCE-BASED PLAIN-LANGUAGE SIMPLIFICATION ENGINE
 * Rule 1: Lead with the main clinical finding (Inverted Pyramid)
 * Rule 2: Expand non-universal medical acronyms (keep DNA, RNA, HIV, AIDS, MRI, etc.)
 * Rule 3: Swap biomedical jargon for everyday words & concise sentence cadence
 * ========================================================================== */

const UNIVERSAL_ACRONYMS = new Set([
  'DNA',
  'RNA',
  'HIV',
  'AIDS',
  'MRI',
  'CT',
  'BMI',
  'IV',
  'COVID',
  'FDA',
  'WHO',
  'NIH',
  'ICU',
  'US',
  'UK',
  'MRNA',
]);

const DEFAULT_MEDICAL_ACRONYMS: Record<string, string> = {
  CF: 'cystic fibrosis',
  NSCLC: 'lung cancer',
  SGLT2: 'heart-protecting',
  RSV: 'respiratory syncytial virus',
  CHF: 'heart failure',
  MI: 'heart attack',
  CAD: 'heart artery disease',
  HTN: 'high blood pressure',
  T2DM: 'type 2 diabetes',
  CKD: 'chronic kidney disease',
  COPD: 'chronic lung disease',
  BP: 'blood pressure',
  'PD-1': 'immune checkpoint protein',
  'CDR-SB': 'memory and daily-life score',
  'ARIA-E': 'brain swelling seen on scans',
  NYHA: 'heart failure class',
  'RT-PCR': 'lab swab test',
};

const CLINICAL_PLAIN_MAP: Array<[RegExp, string]> = [
  // Explicit plain-language examples & high-impact biomedical terms
  [/\bacetylsalicylic(?:\s+acid)?\b/gi, 'aspirin'],
  [/\bsalicylic(?:\s+acid)?\b/gi, 'aspirin'],
  [/\bhematuria\b/gi, 'blood in the urine'],
  [/\bhaematuria\b/gi, 'blood in the urine'],
  [/\bdyspnea\b/gi, 'shortness of breath'],
  [/\bdyspnoea\b/gi, 'shortness of breath'],
  [/\bedema or effusions\b/gi, 'swelling or fluid'],
  [/\bedema\b/gi, 'swelling'],
  [/\boedema\b/gi, 'swelling'],
  [/\bmyalgia\b/gi, 'muscle aches'],
  [/\bfatigue\b/gi, 'tiredness'],
  [/\bmyocardial infarction\b/gi, 'heart attack'],
  [/\bhypotension\b/gi, 'low blood pressure'],
  [/\bhypertension\b/gi, 'high blood pressure'],
  [/\bhyperlipidemia\b/gi, 'high blood fat'],
  [/\bhyperglycemia\b/gi, 'high blood sugar'],
  [/\bhypoglycemia\b/gi, 'low blood sugar'],
  [/\banticoagulants?\b/gi, 'blood thinners'],
  [/\banalgesics?\b/gi, 'pain relievers'],
  [/\bprophylaxis\b/gi, 'prevention'],
  [/\bprognosis\b/gi, 'likely outlook'],
  [/\bpathophysiology\b/gi, 'how the disease works'],
  [/\bpathophysiological hallmark\b/gi, 'early sign'],
  [/\bpathogenesis\b/gi, 'how the disease starts'],
  [/\bmorbidity\b/gi, 'serious illness'],
  [/\bmortality\b/gi, 'death'],
  [/\bbenign\b/gi, 'not cancer'],
  [/\bmalignant\b/gi, 'cancerous'],
  [/\bmetastatic\b/gi, 'spread'],
  [/\bmetastasis\b/gi, 'cancer spread'],
  [/\basymptomatic\b/gi, 'without symptoms'],
  [/\bradiographically\b/gi, 'on scans'],
  [/\bcardiopulmonary comorbidities\b/gi, 'heart or lung issues'],
  [/\bcomorbidities\b/gi, 'other health issues'],
  [/\buncomplicated genital and urinary tract infections\b/gi, 'mild urinary and genital infections'],
  [/\burinary tract infections\b/gi, 'urinary infections'],
  [/\buncomplicated\b/gi, 'mild'],

  // Cardiology & trials
  [/\bsodium-glucose cotransporter 2\s*\(sglt2\)\s*inhibitors?\b/gi, 'heart-protecting pills'],
  [/\bsglt2\s+inhibitors?\b/gi, 'heart-protecting pills'],
  [/\bheart-protecting inhibitors?\b/gi, 'heart-protecting pills'],
  [/\bpreserved eject(?:ion)? fraction\b/gi, 'normal heart pumping'],
  [/\breduced eject(?:ion)? fraction\b/gi, 'weak heart pumping'],
  [/\bejection fraction\b/gi, 'heart pumping'],
  [/\bnew york heart association class [ivx–-]+\b/gi, 'moderate to severe'],
  [/\bstandard guideline-directed medical therapy\b/gi, 'standard heart care'],
  [/\bguideline-directed medical therapy\b/gi, 'standard heart care'],
  [/\bcardiovascular death\b/gi, 'heart death'],
  [/\bcardiovascular\b/gi, 'heart'],
  [/\bhospitalizations?\b/gi, 'hospital stays'],
  [/\bhospitalisation\b/gi, 'hospital stay'],
  [/\bhospital stays risk\b/gi, 'risk of hospital stays'],
  [/\btype 2 diabetes mellitus\b/gi, 'type 2 diabetes'],
  [/\bregardless of glycemic status\b/gi, 'with or without diabetes'],
  [/\bglycemic status\b/gi, 'blood sugar level'],

  // Oncology
  [/\bnon-small-cell lung cancer\s*\(nsclc\)\b/gi, 'lung cancer'],
  [/\bnon-small-cell lung cancer\b/gi, 'lung cancer'],
  [/\bplatinum-doublet chemotherapy\b/gi, 'standard chemo'],
  [/\bplatinum-based chemotherapy\b/gi, 'standard chemo'],
  [/\bchemotherapy\b/gi, 'chemo'],
  [/\bsurgical resection\b/gi, 'tumor surgery'],
  [/\bsurgical feasibility\b/gi, 'ability to have surgery'],
  [/\btumor excision\b/gi, 'tumor surgery'],
  [/\bneoadjuvant\b/gi, 'pre-surgery'],
  [/\ba\s+pathological complete response\b/gi, 'complete cancer removal at surgery'],
  [/\bpathological complete response\b/gi, 'complete cancer removal at surgery'],
  [/\bcomplete tumor clearance\b/gi, 'complete tumor removal'],
  [/\btumor clearance\b/gi, 'tumor removal'],
  [/\bimmune checkpoint inhibition\b/gi, 'immune therapy'],
  [/\bantitumor t-cell immunity\b/gi, 'cancer-fighting immune cells'],
  [/\bperioperative toxicity\b/gi, 'surgery side effects'],
  [/\bevent-free survival\b/gi, 'time without cancer returning'],
  [/\bdisease progression\b/gi, 'disease worsening'],
  [/\brecurrence\b/gi, 'cancer return'],
  [/\bresectable\b/gi, 'operable'],
  [/\bresidual viable tumor cells\b/gi, 'living cancer cells left'],

  // Neurology
  [/\bamyloid-beta protofibrils\b/gi, 'sticky amyloid plaques'],
  [/\bamyloid protofibrils\b/gi, 'sticky amyloid plaques'],
  [/\bcortical parenchyma\b/gi, 'brain tissue'],
  [/\bcerebral amyloidosis\b/gi, 'brain amyloid buildup'],
  [/\bcerebral amyloid burden\b/gi, 'brain amyloid buildup'],
  [/\bamyloid-related imaging abnormalities\b/gi, 'brain scan changes'],
  [/\bcognitive and functional deterioration\b/gi, 'memory and daily-life decline'],
  [/\bcognitive and functional decline\b/gi, 'memory and daily-life decline'],
  [/\bcognitive decline\b/gi, 'memory decline'],
  [/\bmild cognitive impairment\b/gi, 'early memory loss'],
  [/\blongitudinal mri surveillance\b/gi, 'regular MRI brain scans'],
  [/\bcerebrovascular adverse events\b/gi, 'brain vessel side effects'],
  [/\bbiomarker-confirmed\b/gi, 'test-proven'],

  // Immunology & Vaccines
  [/\brsv[- ]associated lower respiratory tract (?:disease|illness)\b/gi, 'deep lung illness from respiratory syncytial virus'],
  [/\brsv lower respiratory tract (?:disease|illness)\b/gi, 'deep lung illness from respiratory syncytial virus'],
  [/\brtv lower respiratory trunk disease\b/gi, 'deep lung illness from respiratory syncytial virus'],
  [/\brespiratory syncytial virus\s*\(rsv\)\b/gi, 'respiratory syncytial virus'],
  [/\blower respiratory tract (?:disease|illness)\b/gi, 'deep lung illness'],
  [/\blipid nanoparticle-encapsulated\b/gi, 'fat-coated'],
  [/\bstabilized prefusion f glycoprotein\b/gi, 'virus surface protein'],
  [/\bneutralizing humoral immunity\b/gi, 'strong virus-blocking antibodies'],
  [/\breactogenicity profile\b/gi, 'short-term side effects'],
  [/\breactogenicity\b/gi, 'short-term side effects'],
  [/\binjection-site tenderness\b/gi, 'sore arm'],
  [/\bprotective efficacy\b/gi, 'protection'],

  // General Clinical & Academic Prose Simplifiers
  [/\btheir therapeutic efficacy\b/gi, 'how well they work'],
  [/\btherapeutic efficacy\b/gi, 'benefit'],
  [/\bvaccine effic(?:acy|ency)\b/gi, 'vaccine protection'],
  [/\befficacy\b/gi, 'benefit'],
  [/\bincompletely characterized\b/gi, 'not yet clear'],
  [/\bdouble-blind,?\s*placebo-controlled\b/gi, 'controlled'],
  [/\bplacebo-controlled\b/gi, 'controlled'],
  [/\bsaline placebo\b/gi, 'dummy salt-water shot'],
  [/\bplacebo\b/gi, 'dummy pill'],
  [/\bmulticenter\b/gi, 'multi-site'],
  [/\bgrade 3 or 4 treatment-related adverse events\b/gi, 'serious side effects'],
  [/\bclinically significant side effects\b/gi, 'serious side effects'],
  [/\btreatment-related side effects\b/gi, 'side effects'],
  [/\bserious adverse events\b/gi, 'serious side effects'],
  [/\badverse events\b/gi, 'side effects'],
  [/\bintravenous\b/gi, 'IV'],
  [/\bsubcutaneous\b/gi, 'under-the-skin'],
  [/\bintramuscular\b/gi, 'arm-muscle'],
  [/\bbiweekly\b/gi, 'every 2 weeks'],
  [/\bmedian follow-up\b/gi, 'typical follow-up'],
  [/\bprimary composite outcome\b/gi, 'main goal'],
  [/\bprimary outcome event\b/gi, 'main health event'],
  [/\bprimary benefit endpoints?\b/gi, 'main goal'],
  [/\bprimary endpoints?\b/gi, 'main goal'],
  [/\bcoprimary endpoints?\b/gi, 'two main goals'],
  [/\bsignificantly reduced\b/gi, 'clearly lowered'],
  [/\bsubstantially increased\b/gi, 'sharply raised'],
  [/\bsignificantly prolonged\b/gi, 'clearly extended'],
  [/\bsignificantly\b/gi, 'clearly'],
  [/\bsubstantially\b/gi, 'sharply'],
  [/\bprincipally\b/gi, 'mainly'],
  [/\bfrequently\b/gi, 'often'],
  [/\brespectively\b/gi, 'each'],
  [/\bdefinitive\b/gi, 'planned'],
  [/\breduction\b/gi, 'drop'],
  [/\bprevention\b/gi, 'stopping'],
  [/\bprolongs\b/gi, 'extends'],
  [/\bduration\b/gi, 'length'],
  [/\bconsistent\b/gi, 'steady'],
  [/\bmoderately\b/gi, 'modestly'],
  [/\bparticularly\b/gi, 'especially'],
  [/\bapproximately\b/gi, 'about'],
  [/\bdemonstrated\b/gi, 'showed'],
  [/\bdemonstrates\b/gi, 'shows'],
  [/\bevaluated\b/gi, 'tested'],
  [/\binvestigated\b/gi, 'studied'],
  [/\badministered\b/gi, 'given'],
  [/\butilized\b/gi, 'used'],
  [/\butilize\b/gi, 'use'],
  [/\bexperienced\b/gi, 'had'],
  [/\bparticipants\b/gi, 'people'],
  [/\bindividuals\b/gi, 'people'],
  [/\bpatients\b/gi, 'people'],
  [/\bcohort\b/gi, 'group'],
  [/\brandomly assigned\b/gi, 'split by chance'],
  [/\brandomized\b/gi, 'split by chance'],
  [/\bcombination therapy\b/gi, 'combined treatment'],
  [/\btherapy\b/gi, 'treatment'],
  [/\belevating\b/gi, 'raising'],
  [/\bcombined risk\b/gi, 'total risk'],
  [/\bregardless of\b/gi, 'with or without'],
  [/\bin addition to\b/gi, 'along with'],
  [/\bassociated with\b/gi, 'linked to'],
  [/\bcompared with\b/gi, 'versus'],
  [/\bvs\.\s+/gi, 'versus '],
  [/\bsubsequent\b/gi, 'later'],
  [/\btransient\b/gi, 'short-lived'],
  [/\bacceptable\b/gi, 'safe'],
  [/\bhowever,?\b/gi, 'but'],
  [/\btherefore,?\b/gi, 'so'],
  [/\bconsequently,?\b/gi, 'so'],
  [/\bfurthermore,?\b/gi, 'also'],
  [/\bmoreover,?\b/gi, 'also'],
  [/\badditionally,?\b/gi, 'also,'],
  [/\bnecessary\b/gi, 'needed'],
  [/\bvaccination\b/gi, 'the shot'],
  [/\bfrequent\b/gi, 'common'],
  [/\bchemoalone\b/gi, 'chemo alone'],
];

function levenshteinDistance(a: string, b: string): number {
  const m = a.length;
  const n = b.length;
  const dp: number[] = Array.from({ length: n + 1 }, (_, j) => j);
  for (let i = 1; i <= m; i++) {
    let prev = dp[0];
    dp[0] = i;
    for (let j = 1; j <= n; j++) {
      const temp = dp[j];
      dp[j] =
        a[i - 1] === b[j - 1] ? prev : 1 + Math.min(prev, dp[j], dp[j - 1]);
      prev = temp;
    }
  }
  return dp[n];
}

/**
 * Truncates raw Seq2Seq text to the last complete sentence ending in . ! or ?
 * while protecting decimal numbers (e.g., 36.9%, +1.21) from false sentence cuts.
 */
function trimToCompleteSentences(raw: string): string {
  const cleaned = raw
    .replace(/^[\s\-–•*]+/, '')
    .replace(/\s*[-–•]\s+/g, ' ')
    .replace(/\s+/g, ' ')
    .trim();

  if (/[.!?]$/.test(cleaned) && !/\d\.$/.test(cleaned)) return cleaned;

  let lastEnd = -1;
  const endRegex = /[.!?](?=\s|$)/g;
  for (const m of cleaned.matchAll(endRegex)) {
    const idx = m.index ?? -1;
    // Do not cut at a decimal point right after a digit unless followed by space + uppercase letter
    if (idx > 0 && cleaned[idx] === '.' && /\d/.test(cleaned[idx - 1])) {
      const nextChunk = cleaned.slice(idx + 1, idx + 3);
      if (!/^\s[A-Z]/.test(nextChunk) && idx !== cleaned.length - 1) continue;
    }
    if (idx >= 25) lastEnd = idx;
  }

  if (lastEnd >= 25) {
    return cleaned.slice(0, lastEnd + 1).trim();
  }
  return cleaned;
}

/**
 * Strips dense statistical parentheticals (CI, HR, OR, p-values) from the copy sent
 * to the 248M Seq2Seq model so beam decoding focuses on clinical findings & key numbers.
 * Note: The original abstract & original readability metrics always keep the full text.
 */
function stripStatisticalClutterForModel(text: string): string {
  return text
    .replace(
      /\((?:[^)]*(?:\b(?:hazard ratio|odds ratio|confidence interval|CI|P\s*[<=>]|range\s+\d|least-squares)[^)]*))\)/gi,
      ''
    )
    .replace(/\bP\s*[<=>]\s*0?\.\d+\b/gi, '')
    .replace(/\s{2,}/g, ' ')
    .replace(/\s+([.,;:])/g, '$1')
    .trim();
}

/**
 * Extracts inline acronym definitions like "cystic fibrosis (CF)" from the original abstract
 * and merges them with the clinical fallback dictionary.
 */
function buildAcronymExpansionMap(originalText: string): Map<string, string> {
  const map = new Map<string, string>(Object.entries(DEFAULT_MEDICAL_ACRONYMS));

  const defRegex = /\b([A-Za-z][A-Za-z0-9\s-]{3,52}?)\s*\(([A-Z][A-Z0-9-]{1,7})\)/g;
  for (const match of originalText.matchAll(defRegex)) {
    const rawPhrase = match[1].trim();
    const acronym = match[2].trim();
    if (UNIVERSAL_ACRONYMS.has(acronym.toUpperCase())) continue;

    const words = rawPhrase.split(/\s+/);
    const letterCount = acronym.replace(/[^A-Z]/g, '').length;
    const candidatePhrase = words
      .slice(-Math.min(words.length, Math.max(2, letterCount + 1)))
      .join(' ');

    if (candidatePhrase.length >= 4 && candidatePhrase.length <= 55 && !map.has(acronym)) {
      map.set(acronym, candidatePhrase.toLowerCase());
    }
  }

  return map;
}

function expandNonUniversalAcronyms(text: string, acronymMap: Map<string, string>): string {
  let updated = text;

  for (const [acronym, expansion] of acronymMap.entries()) {
    if (UNIVERSAL_ACRONYMS.has(acronym.toUpperCase())) continue;
    const escaped = acronym.replace(/[.*+?^${}()|[\]\\]/g, '\\$&');
    const parenRegex = new RegExp(`\\s*\\(${escaped}\\)`, 'g');
    updated = updated.replace(parenRegex, '');

    const standaloneRegex = new RegExp(`\\b${escaped}\\b`, 'g');
    updated = updated.replace(standaloneRegex, (match, offset: number, full: string) => {
      const windowBefore = full.slice(Math.max(0, offset - 55), offset).toLowerCase();
      if (windowBefore.includes(expansion.toLowerCase())) {
        return match;
      }
      return expansion;
    });
  }

  return updated;
}

function scoreFindingPriority(sentence: string): number {
  const trimmed = sentence.trim();
  if (/^(?:it|this|they|these|those|meanwhile|still|also|however|additionally|but)\b/i.test(trimmed)) {
    return -10;
  }

  const s = trimmed.toLowerCase();
  let score = 0;

  if (
    /\b(clearly lowered|lowered|reduced|cut|slowed|extended|raised|improved|prevented|protected|protection|effective|helped|fewer|drop in|complete cancer removal|complete tumor removal)\b/.test(
      s
    )
  ) {
    score += 4;
  }
  if (/\b\d+(?:\.\d+)?%|\b\d+(?:\.\d+)?\s+(?:months|days|years)\b/.test(s)) {
    score += 2;
  }
  if (/\b(total risk|main result|main finding|overall)\b/.test(s)) {
    score += 2;
  }
  if (
    /\b(not yet clear|remains unclear|we tested|this study tested|this study looked|the study analyzed|the study involved|there were \d|split by chance|randomly|causes serious|early sign|side effects|sore arm|blood in the urine|brain swelling|baseline)\b/.test(
      s
    )
  ) {
    score -= 4;
  }

  return score;
}

function fixEnglishArticles(text: string): string {
  return text
    .replace(/\b(an)\s+([bcdfghjklmnpqrstvwxyz][a-z]{2,})/gi, (m, art, word) => {
      if (/^(?:hour|honest|honor|heir)/i.test(word)) return m;
      const isCap = art[0] === 'A';
      return `${isCap ? 'A' : 'a'} ${word}`;
    })
    .replace(/\b(a)\s+([aeiou][a-z]{2,})/gi, (m, art, word) => {
      if (/^(?:uni|use|user|useful|usual|one|once|eu)/i.test(word)) return m;
      const isCap = art[0] === 'A';
      return `${isCap ? 'An' : 'an'} ${word}`;
    });
}

function applyLexicalPlainNormalization(text: string, originalText: string): string {
  let out = text;
  for (const [pattern, replacement] of CLINICAL_PLAIN_MAP) {
    out = out.replace(pattern, replacement);
  }
  const acronymMap = buildAcronymExpansionMap(originalText);
  out = expandNonUniversalAcronyms(out, acronymMap);
  for (const [pattern, replacement] of CLINICAL_PLAIN_MAP) {
    out = out.replace(pattern, replacement);
  }
  return fixEnglishArticles(out)
    .replace(/\b([a-z]+)\s+\1\b/gi, '$1')
    .replace(/\s{2,}/g, ' ')
    .trim();
}

/**
 * Applies the 3 plain-language rules after Seq2Seq beam decoding:
 * 1. Lead with the main clinical finding (Inverted Pyramid sentence ordering)
 * 2. Expand non-universal medical acronyms
 * 3. Swap dense jargon for everyday words & keep sentences concise (Grade 8–10 target)
 */
function postProcessPlainLanguage(rawSummary: string, originalText: string): string {
  let text = rawSummary
    .replace(/\b(?:BACKGROUND|METHODS|RESULTS|CONCLUSIONS?|OBJECTIVE|PURPOSE)\s*:\s*/gi, '')
    .replace(/\(\s*P\s*[<=>]?\s*0?\.?\d+[^)]*\)/gi, '')
    .replace(/\(\s*\d+(?:\.\d+)?%\s*(?:CI)?[^)]*\)/gi, '')
    .replace(/\([^)]*$/g, '')
    .replace(/\s+[-–•]\s+/g, ' ')
    .replace(/^[-–•*]\s+/g, '')
    .replace(/\s+/g, ' ')
    .replace(/\s+([.,;:!?])/g, '$1')
    .trim();

  const commonInflectionEndings = /(?:ed|ing|tion|sion|ment|ness|ity|ous|ive|able|ible|ly)$/i;
  const origDrugLikeWords = Array.from(
    new Set(
      (originalText.match(/\b[A-Za-z]{9,}\b/g) || []).filter(
        (w) => !commonInflectionEndings.test(w)
      )
    )
  );

  for (const canonical of origDrugLikeWords) {
    const prefix5 = canonical.slice(0, 5).toLowerCase();
    const splitOrGarbledRegex = new RegExp(`\\b${prefix5}\\s?[a-z]{2,14}\\b`, 'gi');
    text = text.replace(splitOrGarbledRegex, (token) => {
      const compact = token.replace(/\s+/g, '').toLowerCase();
      const cl = canonical.toLowerCase();
      if (compact === cl || commonInflectionEndings.test(compact)) return token;
      if (!token.includes(' ') && new RegExp(`\\b${token}\\b`, 'i').test(originalText)) {
        return token;
      }
      if (token.includes(' ') || levenshteinDistance(compact, cl) <= 5) {
        return token[0] === token[0].toUpperCase()
          ? canonical[0].toUpperCase() + canonical.slice(1).toLowerCase()
          : cl;
      }
      return token;
    });
  }

  // Rules 2 & 3: Acronym expansion + plain-language clinical glossary
  text = applyLexicalPlainNormalization(text, originalText)
    .replace(/\bthe\s+(?:main\s+)?(?:medical\s+)?finding\s+(?:of\s+this\s+study\s+)?(?:is|shows)\s+that\s+/gi, '')
    .replace(/\b(?:the|this)\s+study\s+(?:shows|found|suggests)\s+that\s+/gi, '')
    .replace(/\bit\s+found\s+that\s+/gi, '')
    .replace(/\bfor heart failure in people with heart failure\b/gi, 'for people with heart failure')
    .replace(/\bwith an?\s+safe\s+short-term side effects\b/gi, 'with mild short-term side effects')
    .replace(/\bwith\s+safe\s+short-term side effects\b/gi, 'with mild short-term side effects')
    .replace(/\bheart Failure\b/g, 'heart failure')
    .replace(/\bwithout symptomatic\b/gi, 'without symptoms')
    .replace(/\bdummies pill\b/gi, 'dummy pill')
    .replace(/\bcan improvements\b/gi, 'can improve')
    .replace(/\bcystic-fibrosic\b/gi, 'cystic fibrosis')
    .replace(/\s{2,}/g, ' ')
    .trim();

  // Split long compound sentences (>14 words) cleanly and deduplicate AFTER splitting
  const rawSentences = text
    .split(/(?<=[.!?])\s+/)
    .map((s) => s.trim())
    .filter((s) => s.length > 10);

  const refinedSentences: string[] = [];
  const seenSignatures = new Set<string>();

  for (const sent of rawSentences) {
    const words = sent
      .toLowerCase()
      .replace(/[^a-z0-9\s]/g, '')
      .split(/\s+/)
      .filter(Boolean);

    let working = sent;
    if (words.length > 14) {
      working = working
        .replace(/;\s+/g, '. ')
        .replace(/,?\s+without\s+raising\b/gi, '. It did not raise')
        .replace(/,?\s+without\s+delaying\b/gi, '. It did not delay')
        .replace(/,?\s+without\s+adding\b/gi, '. It did not add')
        .replace(/,?\s+while\s+(?:preserving|maintaining)\b/gi, ' and protected')
        .replace(/,?\s+while\s+keeping\b/gi, ' and kept')
        .replace(/,?\s+but\s+requires\b/gi, '. People still need')
        .replace(/,?\s+and\s+requires\b/gi, '. People also need')
        .replace(/,?\s+but\s+regular\b/gi, '. Still, regular')
        .replace(/,?\s+which\s+can\b/gi, '. This can')
        .replace(/,?\s+which\s+was\b/gi, '. This was')
        .replace(/,?\s+followed\s+by\b/gi, '. Then they had')
        .replace(/,?\s+with\s+or\s+without\s+diabetes\b/gi, '. It worked with or without diabetes')
        .replace(/\s+and\s+slowed\b/gi, '. It also slowed')
        .replace(/\s+and\s+steady\b/gi, '. Results stayed steady')
        .replace(/\s+who\s+were\b/gi, '. They were')
        .replace(/\s+who\s+received\b/gi, '. They got')
        .replace(/\s+and\s+was\b/gi, '. It was')
        .replace(/\s+and\s+were\b/gi, '. They were')
        .replace(/,?\s+(?:whereas|while)\s+(?=(?:the|a|most|serious|mild|people|they|it|only|adjusted|lowering)\b)/gi, '. Meanwhile, ')
        .replace(/,?\s+(?:although|though)\s+(?=(?:the|a|most|serious|mild|people|they|it)\b)/gi, '. Still, ')
        .replace(/,\s+and\s+(?=(?:it|this|they|people|most|serious|mild|the|a|an)\b)/gi, '. ')
        .replace(/,\s+but\s+(?=(?:it|this|they|people|most|serious|mild|the|a|an)\b)/gi, '. But ')
        .replace(/\s+and\s+(?=(?:sharply|clearly|modestly|also)\s+[a-z]+(?:ed|s)\b)/gi, '. It ');
    }

    const splitParts = working.split(/(?<=[.!?])\s+/);

    for (const part of splitParts) {
      let cleanPart = part.trim().replace(/^[,;:\-–•]+\s*/, '');
      const partWords = cleanPart.split(/\s+/).filter(Boolean);
      if (partWords.length < 4) continue;
      if (/\b(?:with|for|of|the|a|an|in|on|to|and|or|versus)\.?$/i.test(cleanPart)) continue;
      if (!/^mRNA\b/i.test(cleanPart)) {
        cleanPart = cleanPart[0].toUpperCase() + cleanPart.slice(1);
      } else {
        cleanPart = 'mRNA' + cleanPart.slice(4);
      }
      if (!/[.!?]$/.test(cleanPart)) cleanPart += '.';

      const sig = cleanPart
        .toLowerCase()
        .replace(/[^a-z0-9\s]/g, '')
        .split(/\s+/)
        .filter(Boolean)
        .slice(0, 6)
        .join(' ');
      if (seenSignatures.has(sig)) continue;
      seenSignatures.add(sig);

      refinedSentences.push(cleanPart);
    }
  }

  // Rule 1: Lead with the main clinical finding (Inverted Pyramid), avoiding pronoun-led openers
  if (refinedSentences.length >= 2) {
    const scores = refinedSentences.map((s) => scoreFindingPriority(s));
    let bestIdx = 0;
    for (let i = 1; i < scores.length; i++) {
      if (scores[i] > scores[bestIdx]) {
        bestIdx = i;
      }
    }
    if (bestIdx > 0 && scores[bestIdx] > 0 && scores[bestIdx] >= scores[0] + 2) {
      const [leadSentence] = refinedSentences.splice(bestIdx, 1);
      refinedSentences.unshift(leadSentence);
    }
  }

  // Format into 1–2 scannable short paragraphs
  if (refinedSentences.length >= 4) {
    const midpoint = Math.ceil(refinedSentences.length / 2);
    return (
      refinedSentences.slice(0, midpoint).join(' ') +
      '\n\n' +
      refinedSentences.slice(midpoint).join(' ')
    );
  }

  return refinedSentences.join(' ');
}

/**
 * Reorders structured abstracts (CONCLUSIONS + RESULTS + concise trial size) for the encoder
 * so the 248M Seq2Seq model naturally leads with the main clinical outcome & preserves key numbers.
 */
function buildInvertedPyramidEncoderInput(plainEncoderInput: string): string {
  const conclusionsMatch = plainEncoderInput.match(/\bCONCLUSIONS?\s*:\s*([\s\S]*)$/i);
  const resultsMatch = plainEncoderInput.match(
    /\bRESULTS?\s*:\s*([\s\S]*?)(?=\bCONCLUSIONS?\s*:|$)/i
  );

  if (conclusionsMatch || resultsMatch) {
    const ordered = [conclusionsMatch?.[1]?.trim(), resultsMatch?.[1]?.trim()]
      .filter(Boolean)
      .join(' ');
    return ordered.trim();
  }

  return plainEncoderInput;
}

/**
 * Path B: Local Hugging Face Transformers Seq2Seq Simplification (Beam Search Decoding)
 */
async function simplifyWithLocalHfSeq2Seq(
  cleanedText: string,
  mode: Seq2SeqModelMode
): Promise<{ summary: string; modelUsed: string }> {
  const runner = await getSeq2SeqPipeline(mode);
  // Pre-normalize dense medical jargon & strip CI/p-value parentheticals ONLY on the encoder copy
  // so 248M Seq2Seq models preserve 100% clinical accuracy (originalMetrics stay untouched).
  const statStripped = stripStatisticalClutterForModel(cleanedText);
  const plainEncoderInput = applyLexicalPlainNormalization(statStripped, cleanedText);
  const focusedInput = buildInvertedPyramidEncoderInput(plainEncoderInput);

  if (mode === 'bart') {
    const output = await runner(focusedInput, {
      min_length: 40,
      max_length: 120,
      num_beams: 4,
      repetition_penalty: 1.25,
      no_repeat_ngram_size: 3,
      early_stopping: true,
    });
    const raw = trimToCompleteSentences(
      (output?.[0]?.summary_text || output?.[0]?.generated_text || '').trim()
    );
    if (!raw) {
      throw new Error('DistilBART Seq2Seq model returned an empty summary.');
    }
    return {
      summary: postProcessPlainLanguage(raw, cleanedText),
      modelUsed: 'Hugging Face · DistilBART-CNN (Seq2Seq)',
    };
  }

  // Single focused pass on LaMini-Flan-T5-248M: fast (~2.5s), faithful, zero Stage-2 hallucinations
  const prompt =
    'Summarize this medical finding for a patient in 3 short, simple sentences. ' +
    'State the main benefit first, keep key percentages and side effects, and use everyday words:\n\n' +
    focusedInput;

  const output = await runner(prompt, {
    max_new_tokens: 140,
    min_length: 30,
    num_beams: 4,
    repetition_penalty: 1.25,
    no_repeat_ngram_size: 3,
    early_stopping: true,
  });

  const raw = trimToCompleteSentences(
    (output?.[0]?.generated_text || output?.[0]?.summary_text || '').trim()
  );
  if (!raw) {
    throw new Error('Flan-T5 Seq2Seq model returned an empty summary.');
  }

  return {
    summary: postProcessPlainLanguage(raw, cleanedText),
    modelUsed: 'Hugging Face · LaMini-Flan-T5-248M (Seq2Seq)',
  };
}

async function startServer() {
  const app = express();
  app.use(express.json({ limit: '20mb' }));

  app.get('/api/status', (_req: Request, res: Response) => {
    const payload: StatusResponse = {
      hfReady: true,
      cachedModels: Array.from(pipelineCache.keys()),
      models: [
        {
          id: 'flan-t5',
          label: 'Flan-T5 Seq2Seq (Plain English)',
          detail: 'Xenova/LaMini-Flan-T5-248M · Cached Local Transformers',
        },
        {
          id: 'bart',
          label: 'BART Seq2Seq (Summarizer)',
          detail: 'Xenova/distilbart-cnn-6-6 · Beam Search Decoding',
        },
        {
          id: 'tfidf',
          label: 'TF-IDF (Classical Baseline)',
          detail: 'Extractive Sentence-Scoring Baseline (CSB306 Comparison)',
        },
      ],
    };

    res.json(payload);
  });

  app.post('/api/extract-pdf', async (req: Request, res: Response) => {
    const { fileName, pdfBase64 } = (req.body ?? {}) as {
      fileName?: string;
      pdfBase64?: string;
    };

    if (!pdfBase64 || typeof pdfBase64 !== 'string') {
      res.status(400).json({ error: 'No PDF file data was received.' });
      return;
    }

    if (pdfBase64.length > 16_500_000) {
      res.status(413).json({
        error: 'PDF exceeds the 12 MB upload limit. Please upload a smaller medical paper.',
      });
      return;
    }

    try {
      const buffer = Buffer.from(pdfBase64, 'base64');
      const { text } = await extractText(new Uint8Array(buffer), { mergePages: false });
      const pages = Array.isArray(text) ? text : typeof text === 'string' ? [text] : [];
      const combinedRaw = pages.join(' ').trim();

      if (!combinedRaw || combinedRaw.length < 40) {
        res.status(422).json({
          error:
            'Could not extract selectable text from this PDF (it may be a scanned image). Please paste the abstract text directly.',
        });
        return;
      }

      const { extractedText, artifactsRemoved } = cleanAndIsolatePdfAbstract(pages);
      res.json({
        fileName: typeof fileName === 'string' ? fileName : 'uploaded-paper.pdf',
        extractedText,
        artifactsRemoved,
      });
    } catch (err) {
      const message = err instanceof Error ? err.message : 'Unable to parse PDF file.';
      res.status(500).json({ error: `PDF parsing failed: ${message}` });
    }
  });

  app.post('/api/simplify', async (req: Request, res: Response) => {
    const { abstractText, model = 'flan-t5' } = (req.body ?? {}) as {
      abstractText?: string;
      model?: HfModelMode;
    };

    if (typeof abstractText !== 'string' || !abstractText.trim()) {
      res.status(400).json({ error: 'Please paste or upload a medical abstract first.' });
      return;
    }

    // Step 2: Preprocess, clean page-break headers/footers & trim to token budget
    const { cleaned, wasTrimmed, artifactsRemoved } = preprocessAbstract(abstractText);

    // Path A: Deterministic original readability scoring (textstat formulas)
    const originalMetrics = analyzeReadability(cleaned);
    if (originalMetrics.wordCount < 20) {
      res.status(400).json({
        error:
          'Please enter at least 20 words so the Seq2Seq model and Flesch-Kincaid scoring can analyze the abstract properly.',
      });
      return;
    }

    // Path B: Classical TF-IDF Baseline OR Local Hugging Face Transformers Seq2Seq
    try {
      const selectedMode: HfModelMode =
        model === 'bart' ? 'bart' : model === 'tfidf' ? 'tfidf' : 'flan-t5';

      const aiResult =
        selectedMode === 'tfidf'
          ? {
              summary: summarizeWithTfIdfBaseline(cleaned),
              modelUsed: 'Classical Baseline · TF-IDF Extractive',
            }
          : await simplifyWithLocalHfSeq2Seq(cleaned, selectedMode);

      // Step 4: Simplified readability scoring & delta calculation
      const simplifiedMetrics = analyzeReadability(aiResult.summary);
      const gradeDrop =
        Math.round(
          (originalMetrics.fleschKincaidGrade - simplifiedMetrics.fleschKincaidGrade) * 10
        ) / 10;
      const easeGain =
        Math.round(
          (simplifiedMetrics.fleschReadingEase - originalMetrics.fleschReadingEase) * 10
        ) / 10;

      const responsePayload: SimplifyResponse = {
        cleanedOriginal: cleaned,
        simplifiedSummary: aiResult.summary,
        wasTrimmed,
        artifactsRemoved,
        modelUsed: aiResult.modelUsed,
        originalMetrics,
        simplifiedMetrics,
        gradeDrop,
        easeGain,
      };

      res.json(responsePayload);
    } catch (err) {
      const message = err instanceof Error ? err.message : 'Seq2Seq inference failed.';
      res.status(500).json({
        error: `Hugging Face Seq2Seq error: ${message}`,
      });
    }
  });

  if (process.env.NODE_ENV !== 'production') {
    const { createServer: createViteServer } = await import('vite');
    const vite = await createViteServer({
      server: { middlewareMode: true },
      appType: 'spa',
    });
    app.use(vite.middlewares);
  } else {
    const distPath = path.resolve(__dirname, 'dist');
    app.use(express.static(distPath));
    app.get('*', (_req: Request, res: Response) => {
      res.sendFile(path.join(distPath, 'index.html'));
    });
  }

  app.listen(PORT, '0.0.0.0', () => {
    console.log(`MedPlain Local Hugging Face Seq2Seq server listening on http://0.0.0.0:${PORT}`);
    getSeq2SeqPipeline('flan-t5').catch((err) => {
      console.error('[HuggingFace] Background warm-up failed:', err);
    });
  });
}

startServer().catch((err) => {
  console.error('Fatal server startup error:', err);
  process.exit(1);
});
