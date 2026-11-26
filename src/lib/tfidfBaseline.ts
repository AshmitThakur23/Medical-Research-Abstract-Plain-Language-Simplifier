/**
 * Classical Extractive NLP Baseline: TF-IDF Sentence Scoring Summarizer
 *
 * Used in CSB306 to benchmark a traditional bag-of-words / TF-IDF extractive baseline
 * against neural Seq2Seq Transformers (DistilBART-CNN and LaMini-Flan-T5-248M).
 *
 * Algorithm:
 *  1. Segment abstract into sentences (protecting decimals like 13.8%, P<0.001 & abbreviations).
 *  2. Tokenize words, lowercase, and filter English stopwords & punctuation.
 *  3. Compute Term Frequency (TF) within each sentence and Inverse Document Frequency (IDF)
 *     across all sentences in the abstract: IDF(t) = ln((N + 1) / (df(t) + 1)) + 1.
 *  4. Score each sentence by its length-normalized mean TF-IDF weight, with a modest
 *     structural bonus for RESULTS/CONCLUSIONS sentences (where clinical findings reside).
 *  5. Select the top-K sentences (~35% compression, clamped to 2–3 sentences) in original order.
 */

const ENGLISH_STOPWORDS = new Set([
  'a', 'an', 'and', 'are', 'as', 'at', 'be', 'been', 'being', 'between', 'both', 'but', 'by',
  'can', 'could', 'did', 'do', 'does', 'during', 'each', 'for', 'from', 'further', 'had', 'has',
  'have', 'having', 'he', 'her', 'here', 'hers', 'him', 'his', 'how', 'i', 'if', 'in', 'into',
  'is', 'it', 'its', 'more', 'most', 'no', 'nor', 'not', 'of', 'off', 'on', 'once', 'only', 'or',
  'other', 'our', 'out', 'over', 'own', 'same', 'she', 'should', 'so', 'some', 'such', 'than',
  'that', 'the', 'their', 'theirs', 'them', 'then', 'there', 'these', 'they', 'this', 'those',
  'through', 'to', 'too', 'under', 'until', 'up', 'very', 'was', 'we', 'were', 'what', 'when',
  'where', 'which', 'while', 'who', 'whom', 'why', 'will', 'with', 'would', 'you', 'your',
  'background', 'methods', 'results', 'conclusions', 'conclusion', 'objective', 'purpose',
]);

function protectAbbrevAndDecimals(text: string): string {
  return text
    .replace(/(\d)\.(\d)/g, '$1__DEC__$2')
    .replace(/\b(vs|et al|e\.g|i\.e|Dr|Mr|Mrs|Ms|Prof|Fig|No|Vol|approx)\./gi, '$1__ABBR__');
}

function restoreAbbrevAndDecimals(text: string): string {
  return text.replace(/__DEC__/g, '.').replace(/__ABBR__/g, '.');
}

function splitCleanSentences(text: string): string[] {
  const masked = protectAbbrevAndDecimals(text.replace(/\s+/g, ' ').trim());
  return masked
    .split(/(?<=[.!?])\s+/)
    .map((s) => restoreAbbrevAndDecimals(s).trim())
    .filter((s) => s.length > 12);
}

function tokenizeContentWords(sentence: string): string[] {
  return sentence
    .toLowerCase()
    .replace(/[^a-z0-9\s-]/g, ' ')
    .split(/\s+/)
    .filter((tok) => tok.length >= 3 && !ENGLISH_STOPWORDS.has(tok) && !/^\d+$/.test(tok));
}

export function summarizeWithTfIdfBaseline(cleanedAbstract: string): string {
  const sentences = splitCleanSentences(cleanedAbstract);
  if (sentences.length <= 2) {
    return cleanedAbstract
      .replace(/\b(?:BACKGROUND|METHODS|RESULTS|CONCLUSIONS?|OBJECTIVE|PURPOSE)\s*:\s*/gi, '')
      .trim();
  }

  const N = sentences.length;
  const tokenized = sentences.map((s) => tokenizeContentWords(s));

  // Document frequency across sentences
  const docFreq = new Map<string, number>();
  for (const tokens of tokenized) {
    const unique = new Set(tokens);
    for (const term of unique) {
      docFreq.set(term, (docFreq.get(term) ?? 0) + 1);
    }
  }

  // Smoothed IDF per term
  const idf = new Map<string, number>();
  for (const [term, df] of docFreq.entries()) {
    idf.set(term, Math.log((N + 1) / (df + 1)) + 1);
  }

  // Score each sentence using normalized TF-IDF + light position/section signal
  const scored = sentences.map((sentence, idx) => {
    const tokens = tokenized[idx];
    if (tokens.length === 0) {
      return { idx, sentence, score: 0 };
    }

    const termCounts = new Map<string, number>();
    for (const t of tokens) {
      termCounts.set(t, (termCounts.get(t) ?? 0) + 1);
    }

    let tfidfSum = 0;
    for (const [term, count] of termCounts.entries()) {
      const tf = count / tokens.length;
      tfidfSum += tf * (idf.get(term) ?? 1);
    }

    // Small boost for conclusion/result sentences (standard academic extractive prior)
    const sectionBoost =
      /\b(CONCLUSIONS?|RESULTS?)\s*:/i.test(sentence) || idx === N - 1 ? 1.15 : 1.0;

    return {
      idx,
      sentence: sentence
        .replace(/\b(?:BACKGROUND|METHODS|RESULTS|CONCLUSIONS?|OBJECTIVE|PURPOSE)\s*:\s*/gi, '')
        .trim(),
      score: tfidfSum * sectionBoost,
    };
  });

  const targetCount = Math.min(3, Math.max(2, Math.round(N * 0.35)));
  const selected = scored
    .sort((a, b) => b.score - a.score)
    .slice(0, targetCount)
    .sort((a, b) => a.idx - b.idx);

  return selected.map((item) => item.sentence).join(' ');
}
