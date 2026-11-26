export type HfModelMode = 'flan-t5' | 'bart' | 'tfidf';

export interface SampleAbstract {
  id: string;
  label: string;
  source: string;
  title: string;
  text: string;
}

export interface ReadabilityMetrics {
  wordCount: number;
  sentenceCount: number;
  syllableCount: number;
  complexWordCount: number;
  characterCount: number;
  avgWordsPerSentence: number;
  avgSyllablesPerWord: number;
  complexWordRatio: number;
  fleschKincaidGrade: number;
  fleschReadingEase: number;
  gunningFog: number;
  smogIndex: number;
  automatedReadabilityIndex: number;
  readingLevelLabel: string;
  readingEaseBand: string;
}

export interface SimplifyResponse {
  cleanedOriginal: string;
  simplifiedSummary: string;
  wasTrimmed: boolean;
  artifactsRemoved: number;
  modelUsed: string;
  originalMetrics: ReadabilityMetrics;
  simplifiedMetrics: ReadabilityMetrics;
  gradeDrop: number;
  easeGain: number;
}

export interface StatusResponse {
  hfReady: boolean;
  cachedModels: HfModelMode[];
  models: {
    id: HfModelMode;
    label: string;
    detail: string;
  }[];
}
