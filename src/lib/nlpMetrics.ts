/**
 * Quantitative NLP Summarization & Simplification Evaluation Metrics
 *
 * Implements standard academic NLP metrics required for CSB306 evaluation:
 *  - ROUGE-1 F1 (unigram overlap)
 *  - ROUGE-2 F1 (bigram overlap)
 *  - ROUGE-L F1 (Longest Common Subsequence overlap)
 *  - Smoothed BLEU-4 (1..4-gram precision with brevity penalty)
 *  - Compression Ratio & Lexical Jargon / OOV Proxy Density
 */

export interface OverlapMetrics {
  rouge1F1: number;
  rouge2F1: number;
  rougeLF1: number;
  bleu4: number;
}

const COMMON_LAY_VOCAB = new Set([
  'the', 'be', 'to', 'of', 'and', 'a', 'in', 'that', 'have', 'i', 'it', 'for', 'not', 'on',
  'with', 'he', 'as', 'you', 'do', 'at', 'this', 'but', 'his', 'by', 'from', 'they', 'we',
  'say', 'her', 'she', 'or', 'an', 'will', 'my', 'one', 'all', 'would', 'there', 'their',
  'what', 'so', 'up', 'out', 'if', 'about', 'who', 'get', 'which', 'go', 'me', 'when', 'make',
  'can', 'like', 'time', 'no', 'just', 'him', 'know', 'take', 'people', 'into', 'year', 'your',
  'good', 'some', 'could', 'them', 'see', 'other', 'than', 'then', 'now', 'look', 'only',
  'come', 'its', 'over', 'think', 'also', 'back', 'after', 'use', 'two', 'how', 'our', 'work',
  'first', 'well', 'way', 'even', 'new', 'want', 'because', 'any', 'these', 'give', 'day',
  'most', 'us', 'study', 'trial', 'health', 'heart', 'lung', 'brain', 'blood', 'drug', 'pill',
  'shot', 'risk', 'lower', 'lowered', 'drop', 'reduced', 'showed', 'found', 'help', 'helped',
  'mild', 'serious', 'side', 'effects', 'patients', 'adults', 'older', 'months', 'years',
  'days', 'weeks', 'group', 'groups', 'compared', 'versus', 'dummy', 'treatment', 'care',
  'cancer', 'surgery', 'memory', 'decline', 'slowed', 'vaccine', 'virus', 'infection', 'pain',
  'swelling', 'pressure', 'sugar', 'diabetes', 'kidney', 'hospital', 'stays', 'death', 'cells',
  'scans', 'daily', 'standard', 'normal', 'common', 'short', 'long', 'term', 'high', 'low',
  'more', 'less', 'fewer', 'without', 'between', 'during', 'before', 'both', 'still', 'each',
  'were', 'was', 'are', 'is', 'been', 'had', 'has', 'did', 'may', 'much', 'many', 'three',
  'four', 'five', 'six', 'ten', 'total', 'main', 'goal', 'safe', 'clear', 'clearly', 'early',
]);

export function tokenizeNormalized(text: string): string[] {
  return text
    .toLowerCase()
    .replace(/[^a-z0-9\s]/g, ' ')
    .split(/\s+/)
    .filter(Boolean);
}

function buildNgramCounts(tokens: string[], n: number): Map<string, number> {
  const counts = new Map<string, number>();
  for (let i = 0; i <= tokens.length - n; i++) {
    const gram = tokens.slice(i, i + n).join(' ');
    counts.set(gram, (counts.get(gram) ?? 0) + 1);
  }
  return counts;
}

function computeRougeN(candidate: string[], reference: string[], n: number): number {
  if (candidate.length < n || reference.length < n) return 0;
  const candCounts = buildNgramCounts(candidate, n);
  const refCounts = buildNgramCounts(reference, n);

  let overlap = 0;
  for (const [gram, cCount] of candCounts.entries()) {
    const rCount = refCounts.get(gram) ?? 0;
    overlap += Math.min(cCount, rCount);
  }

  const candTotal = candidate.length - n + 1;
  const refTotal = reference.length - n + 1;
  if (overlap === 0 || candTotal === 0 || refTotal === 0) return 0;

  const precision = overlap / candTotal;
  const recall = overlap / refTotal;
  return (2 * precision * recall) / (precision + recall);
}

function lcsLength(a: string[], b: string[]): number {
  const m = a.length;
  const n = b.length;
  if (m === 0 || n === 0) return 0;

  let prev = new Uint16Array(n + 1);
  let curr = new Uint16Array(n + 1);
  for (let i = 1; i <= m; i++) {
    for (let j = 1; j <= n; j++) {
      if (a[i - 1] === b[j - 1]) {
        curr[j] = prev[j - 1] + 1;
      } else {
        curr[j] = prev[j] > curr[j - 1] ? prev[j] : curr[j - 1];
      }
    }
    const tmp = prev;
    prev = curr;
    curr = tmp;
    curr.fill(0);
  }
  return prev[n];
}

function computeRougeL(candidate: string[], reference: string[]): number {
  if (candidate.length === 0 || reference.length === 0) return 0;
  const lcs = lcsLength(candidate, reference);
  if (lcs === 0) return 0;
  const precision = lcs / candidate.length;
  const recall = lcs / reference.length;
  return (2 * precision * recall) / (precision + recall);
}

/**
 * Add-1 smoothed BLEU-4 (Lin & Och, 2004) suitable for short paragraph-level evaluation.
 */
function computeSmoothedBleu4(candidate: string[], reference: string[]): number {
  if (candidate.length === 0 || reference.length === 0) return 0;

  const maxN = 4;
  let logPrecisionSum = 0;

  for (let n = 1; n <= maxN; n++) {
    const candCounts = buildNgramCounts(candidate, n);
    const refCounts = buildNgramCounts(reference, n);
    let clipped = 0;
    let total = 0;

    for (const [gram, count] of candCounts.entries()) {
      total += count;
      clipped += Math.min(count, refCounts.get(gram) ?? 0);
    }

    // Add-1 smoothing for n >= 2 so single missing 4-gram doesn't zero out BLEU
    const precision = n === 1 ? (total > 0 ? clipped / total : 0) : (clipped + 1) / (total + 1);
    if (precision <= 0) return 0;
    logPrecisionSum += (1 / maxN) * Math.log(precision);
  }

  const bp =
    candidate.length >= reference.length
      ? 1
      : Math.exp(1 - reference.length / Math.max(1, candidate.length));

  return bp * Math.exp(logPrecisionSum);
}

export function computeOverlapMetrics(candidateText: string, referenceText: string): OverlapMetrics {
  const cand = tokenizeNormalized(candidateText);
  const ref = tokenizeNormalized(referenceText);

  const round3 = (v: number) => Math.round(v * 1000) / 1000;

  return {
    rouge1F1: round3(computeRougeN(cand, ref, 1)),
    rouge2F1: round3(computeRougeN(cand, ref, 2)),
    rougeLF1: round3(computeRougeL(cand, ref)),
    bleu4: round3(computeSmoothedBleu4(cand, ref)),
  };
}

/**
 * Computes specialized biomedical / Out-of-Common-Vocabulary (OOV) rate for EDA:
 * proportion of alphabetic tokens (>= 4 chars) outside common lay English vocabulary.
 */
export function computeSpecializedVocabRate(text: string): {
  totalAlphaTokens: number;
  specializedTokens: number;
  oovRatePercent: number;
  acronymCount: number;
} {
  const words = text.match(/\b[A-Za-z]{4,}\b/g) || [];
  let specialized = 0;
  for (const w of words) {
    if (!COMMON_LAY_VOCAB.has(w.toLowerCase())) {
      specialized += 1;
    }
  }
  const acronyms = text.match(/\b[A-Z]{2,}(?:-[A-Z0-9]+)?\b/g) || [];
  return {
    totalAlphaTokens: words.length,
    specializedTokens: specialized,
    oovRatePercent: words.length > 0 ? Math.round((specialized / words.length) * 1000) / 10 : 0,
    acronymCount: acronyms.length,
  };
}
