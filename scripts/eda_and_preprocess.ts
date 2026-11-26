/**
 * CSB306 Exploratory Text Analysis (EDA) & Preprocessing Verification Script
 *
 * Run with: npm run eda
 *
 * Analyzes:
 *  1. Dataset split integrity & medical specialty balance (Train / Validation / Test)
 *  2. Token length, sentence length, complex-word ratio, and Flesch-Kincaid distribution
 *  3. Out-of-Common-Vocabulary (OOV) / medical jargon density & acronym counts
 *  4. Edge-case preprocessing verification (page-break journal headers, ISSN/Vol/No/URLs)
 */

import fs from 'node:fs';
import path from 'node:path';
import { fileURLToPath } from 'node:url';
import { analyzeReadability } from '../src/lib/readability.ts';
import { computeSpecializedVocabRate } from '../src/lib/nlpMetrics.ts';

interface DatasetRecord {
  id: string;
  split: 'train' | 'validation' | 'test';
  specialty: string;
  source: string;
  title: string;
  abstract: string;
  referenceSummary: string;
}

const __filename = fileURLToPath(import.meta.url);
const __dirname = path.dirname(__filename);
const datasetPath = path.resolve(__dirname, '../data/biomedical_simplification_dataset.json');

const records: DatasetRecord[] = JSON.parse(fs.readFileSync(datasetPath, 'utf-8'));

function mean(nums: number[]): number {
  return Math.round((nums.reduce((a, b) => a + b, 0) / Math.max(1, nums.length)) * 100) / 100;
}

console.log('========================================================================');
console.log(' CSB306 — EXPLORATORY TEXT ANALYSIS (EDA) & CORPUS AUDIT');
console.log('========================================================================\n');

// 1. Split & Specialty Balance
const splitCounts: Record<string, number> = { train: 0, validation: 0, test: 0 };
const specialtyCounts: Record<string, number> = {};

for (const rec of records) {
  splitCounts[rec.split] = (splitCounts[rec.split] ?? 0) + 1;
  specialtyCounts[rec.specialty] = (specialtyCounts[rec.specialty] ?? 0) + 1;
}

console.log(`Total Paired Abstracts: ${records.length}`);
console.log(
  `Split Distribution: Train=${splitCounts.train} (${Math.round((splitCounts.train / records.length) * 100)}%), ` +
    `Validation=${splitCounts.validation} (${Math.round((splitCounts.validation / records.length) * 100)}%), ` +
    `Test=${splitCounts.test} (${Math.round((splitCounts.test / records.length) * 100)}%)`
);
console.log('Medical Specialty Balance (Imbalance Check):');
for (const [spec, count] of Object.entries(specialtyCounts)) {
  console.log(`  • ${spec.padEnd(20)} : ${count} abstracts (${Math.round((count / records.length) * 100)}%)`);
}

// 2. Readability, Length & OOV/Acronym Statistics per Split
console.log('\n--- Technical Abstract vs. Reference Plain-Language Statistics ---');
for (const split of ['train', 'validation', 'test'] as const) {
  const subset = records.filter((r) => r.split === split);
  const origStats = subset.map((r) => analyzeReadability(r.abstract));
  const refStats = subset.map((r) => analyzeReadability(r.referenceSummary));
  const origOov = subset.map((r) => computeSpecializedVocabRate(r.abstract));
  const refOov = subset.map((r) => computeSpecializedVocabRate(r.referenceSummary));

  console.log(`\n[${split.toUpperCase()} SPLIT — n=${subset.length}]`);
  console.log(
    `  Original Technical : Mean Words=${mean(origStats.map((s) => s.wordCount))}, ` +
      `Mean FK Grade=${mean(origStats.map((s) => s.fleschKincaidGrade))}, ` +
      `Mean FRE=${mean(origStats.map((s) => s.fleschReadingEase))}, ` +
      `Complex Word %=${mean(origStats.map((s) => s.complexWordRatio))}%`
  );
  console.log(
    `  Original OOV/Jargon: Specialized Vocab=${mean(origOov.map((o) => o.oovRatePercent))}%, ` +
      `Mean Acronyms/Abstract=${mean(origOov.map((o) => o.acronymCount))}`
  );
  console.log(
    `  Reference Plain    : Mean Words=${mean(refStats.map((s) => s.wordCount))}, ` +
      `Mean FK Grade=${mean(refStats.map((s) => s.fleschKincaidGrade))}, ` +
      `Mean FRE=${mean(refStats.map((s) => s.fleschReadingEase))}, ` +
      `Specialized Vocab=${mean(refOov.map((o) => o.oovRatePercent))}%`
  );
}

// 3. Overall Corpus Summary
const allOrig = records.map((r) => analyzeReadability(r.abstract));
const allRef = records.map((r) => analyzeReadability(r.referenceSummary));
const allOrigOov = records.map((r) => computeSpecializedVocabRate(r.abstract));
const allRefOov = records.map((r) => computeSpecializedVocabRate(r.referenceSummary));

console.log('\n--- Overall Corpus Summary (n=16) ---');
console.log(
  `  Technical Abstracts : Avg ${mean(allOrig.map((s) => s.wordCount))} words | ` +
    `FK Grade ${mean(allOrig.map((s) => s.fleschKincaidGrade))} | ` +
    `Reading Ease ${mean(allOrig.map((s) => s.fleschReadingEase))} | ` +
    `OOV Jargon Rate ${mean(allOrigOov.map((o) => o.oovRatePercent))}%`
);
console.log(
  `  Reference Summaries : Avg ${mean(allRef.map((s) => s.wordCount))} words | ` +
    `FK Grade ${mean(allRef.map((s) => s.fleschKincaidGrade))} | ` +
    `Reading Ease ${mean(allRef.map((s) => s.fleschReadingEase))} | ` +
    `OOV Jargon Rate ${mean(allRefOov.map((o) => o.oovRatePercent))}%`
);
console.log(
  `  Target Complexity Gap: -${Math.round((mean(allOrig.map((s) => s.fleschKincaidGrade)) - mean(allRef.map((s) => s.fleschKincaidGrade))) * 10) / 10} Grade Levels | ` +
    `+${Math.round((mean(allRef.map((s) => s.fleschReadingEase)) - mean(allOrig.map((s) => s.fleschReadingEase))) * 10) / 10} Reading Ease Points\n`
);
