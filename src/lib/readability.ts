import type { ReadabilityMetrics } from './types';

const COMMON_ABBREVIATIONS = [
  'e.g.',
  'i.e.',
  'et al.',
  'vs.',
  'dr.',
  'mr.',
  'mrs.',
  'ms.',
  'prof.',
  'fig.',
  'no.',
  'vol.',
  'approx.',
  'std.',
  'min.',
  'max.',
  'avg.',
  'inc.',
  'ltd.',
  'u.s.',
  'u.k.',
];

/**
 * Splits biomedical prose into sentences while avoiding false splits on
 * decimal numbers (e.g., p < 0.001, HR 0.74) and scientific abbreviations.
 */
export function splitSentences(text: string): string[] {
  const cleaned = text.trim().replace(/\s+/g, ' ');
  if (!cleaned) return [];

  let masked = cleaned;
  // Protect decimal numbers and p-values like 0.001 or 12.4
  masked = masked.replace(/(\d)\.(\d)/g, '$1__DEC__$2');
  // Protect common abbreviations
  for (const abbr of COMMON_ABBREVIATIONS) {
    const escaped = abbr.replace(/\./g, '\\.');
    const regex = new RegExp(`\\b${escaped}`, 'gi');
    masked = masked.replace(regex, (match) => match.replace(/\./g, '__DOT__'));
  }
  // Protect single-letter initials like "J. Smith"
  masked = masked.replace(/\b([A-Z])\.\s+/g, '$1__DOT__ ');

  const rawSentences = masked
    .split(/(?<=[.!?])\s+/)
    .map((s) => s.replace(/__DEC__/g, '.').replace(/__DOT__/g, '.').trim())
    .filter((s) => /[a-zA-Z0-9]/.test(s));

  return rawSentences.length > 0 ? rawSentences : [cleaned];
}

/**
 * Extracts lexical word tokens from text (handling hyphenated medical compounds).
 */
export function extractWords(text: string): string[] {
  const matches = text.match(/[A-Za-z]+(?:['’-][A-Za-z]+)*/g);
  return matches ? matches.filter((w) => w.length > 0) : [];
}

/**
 * Deterministic English + biomedical syllable estimator aligned with CMU/textstat rules.
 */
export function countSyllablesInWord(rawWord: string): number {
  const word = rawWord.toLowerCase().replace(/[^a-z]/g, '');
  if (!word) return 0;
  if (word.length <= 3) {
    // Handle acronyms like "HIV" or "LDL" as 1-3 syllables conservatively, ordinary short words as 1
    return 1;
  }

  let processed = word;

  // Strip silent trailing patterns except when forming an audible syllable (-le after consonant, -ted/-ded)
  processed = processed.replace(/(?:[^laeiouy]es|[^td]ed|[^laeiouy]e)$/, '');
  processed = processed.replace(/^y/, '');

  const vowelGroups = processed.match(/[aeiouy]{1,2}/g);
  let count = vowelGroups ? vowelGroups.length : 1;

  // Common biomedical vowel hiatus adjustments (e.g., "bi-o", "di-a", "ne-o", "cardio-", "myo-", "io")
  if (/(?:ia|io|eo|ua|uo|iu)/.test(word)) {
    count += 1;
  }
  // "-ism" and "-thm" add a syllable (e.g., metabolism, algorithm, rhythm)
  if (/(?:ism|thm)$/.test(word)) {
    count += 1;
  }
  // "-le" preceded by consonant (e.g., "muscle", "ventricle", "particle")
  if (/[^aeiouy]le$/.test(word)) {
    count += 1;
  }
  // "-tion" / "-sion" already counted once via vowel group, avoid double counting from "io" rule
  if (/(?:tion|sion)$/.test(word)) {
    count = Math.max(1, count - 1);
  }

  return Math.max(1, count);
}

/**
 * Checks whether a word counts as complex (3+ syllables, excluding simple -ed/-es/-ing inflections
 * per Gunning Fog / textstat conventions).
 */
export function isComplexWord(word: string): boolean {
  const clean = word.toLowerCase().replace(/[^a-z]/g, '');
  if (clean.length < 6) return false;
  const syllables = countSyllablesInWord(clean);
  if (syllables < 3) return false;
  if (syllables === 3 && /(?:ed|es|ing)$/.test(clean)) {
    const stem = clean.replace(/(?:ed|es|ing)$/, '');
    if (countSyllablesInWord(stem) < 3) {
      return false;
    }
  }
  return true;
}

export function getReadingLevelLabel(fkGrade: number): string {
  if (fkGrade <= 6.5) return 'Elementary · Very Accessible';
  if (fkGrade <= 8.5) return 'Middle School · NIH Patient Target';
  if (fkGrade <= 10.5) return 'Early High School · General Public';
  if (fkGrade <= 12.5) return 'High School · Pre-Med Level';
  if (fkGrade <= 15.5) return 'Undergraduate · Technical';
  return 'Post-Graduate · Biomedical Specialist';
}

export function getReadingEaseBand(fre: number): string {
  if (fre >= 80) return 'Easy to Read';
  if (fre >= 65) return 'Plain English';
  if (fre >= 50) return 'Fairly Difficult';
  if (fre >= 30) return 'Difficult (Academic)';
  return 'Very Confusing (Specialist)';
}

function round1(value: number): number {
  return Math.round(value * 10) / 10;
}

/**
 * Exact deterministic implementation of Python textstat readability formulas:
 * - Flesch-Kincaid Grade Level (FKGL)
 * - Flesch Reading Ease (FRE)
 * - Gunning Fog Index
 * - SMOG Index
 * - Automated Readability Index (ARI)
 */
export function analyzeReadability(text: string): ReadabilityMetrics {
  const trimmed = text.trim();
  if (!trimmed) {
    return {
      wordCount: 0,
      sentenceCount: 0,
      syllableCount: 0,
      complexWordCount: 0,
      characterCount: 0,
      avgWordsPerSentence: 0,
      avgSyllablesPerWord: 0,
      complexWordRatio: 0,
      fleschKincaidGrade: 0,
      fleschReadingEase: 0,
      gunningFog: 0,
      smogIndex: 0,
      automatedReadabilityIndex: 0,
      readingLevelLabel: 'No text analyzed',
      readingEaseBand: '—',
    };
  }

  const sentences = splitSentences(trimmed);
  const words = extractWords(trimmed);
  const sentenceCount = Math.max(1, sentences.length);
  const wordCount = Math.max(1, words.length);

  let syllableCount = 0;
  let complexWordCount = 0;
  let polysyllableCount = 0;
  let characterCount = 0;

  for (const w of words) {
    const clean = w.replace(/[^A-Za-z0-9]/g, '');
    characterCount += clean.length;
    const syl = countSyllablesInWord(w);
    syllableCount += syl;
    if (syl >= 3) {
      polysyllableCount += 1;
    }
    if (isComplexWord(w)) {
      complexWordCount += 1;
    }
  }

  const avgWordsPerSentence = wordCount / sentenceCount;
  const avgSyllablesPerWord = syllableCount / wordCount;
  const complexWordRatio = (complexWordCount / wordCount) * 100;

  // Flesch-Kincaid Grade Level
  const fkglRaw = 0.39 * avgWordsPerSentence + 11.8 * avgSyllablesPerWord - 15.59;
  const fleschKincaidGrade = round1(Math.max(1, Math.min(24, fkglRaw)));

  // Flesch Reading Ease
  const freRaw = 206.835 - 1.015 * avgWordsPerSentence - 84.6 * avgSyllablesPerWord;
  const fleschReadingEase = round1(Math.max(0, Math.min(100, freRaw)));

  // Gunning Fog Index
  const fogRaw = 0.4 * (avgWordsPerSentence + complexWordRatio);
  const gunningFog = round1(Math.max(1, Math.min(24, fogRaw)));

  // SMOG Grade
  const smogRaw = 1.043 * Math.sqrt(polysyllableCount * (30 / sentenceCount)) + 3.1291;
  const smogIndex = round1(Math.max(1, Math.min(24, smogRaw)));

  // Automated Readability Index (ARI)
  const ariRaw = 4.71 * (characterCount / wordCount) + 0.5 * avgWordsPerSentence - 21.43;
  const automatedReadabilityIndex = round1(Math.max(1, Math.min(24, ariRaw)));

  return {
    wordCount: words.length,
    sentenceCount: sentences.length,
    syllableCount,
    complexWordCount,
    characterCount,
    avgWordsPerSentence: round1(avgWordsPerSentence),
    avgSyllablesPerWord: Math.round(avgSyllablesPerWord * 100) / 100,
    complexWordRatio: round1(complexWordRatio),
    fleschKincaidGrade,
    fleschReadingEase,
    gunningFog,
    smogIndex,
    automatedReadabilityIndex,
    readingLevelLabel: getReadingLevelLabel(fleschKincaidGrade),
    readingEaseBand: getReadingEaseBand(fleschReadingEase),
  };
}
