/**
 * CSB306 End-to-End Quantitative Model Evaluation Script
 *
 * Compares 3 NLP architectures on Validation & Held-Out Test Splits:
 *   1. Classical Baseline : TF-IDF Extractive Sentence Scoring
 *   2. Modern Model A     : Hugging Face DistilBART-CNN-6-6 (Seq2Seq)
 *   3. Modern Model B     : Hugging Face LaMini-Flan-T5-248M (Seq2Seq + 3 Plain-Language Rules)
 *
 * Computes:
 *   ROUGE-1 F1, ROUGE-2 F1, ROUGE-L F1, Smoothed BLEU-4,
 *   Flesch-Kincaid Grade Level, Grade Drop, Flesch Reading Ease, Ease Gain, Compression Ratio, Latency
 *
 * Run with: npm run evaluate (while dev server is running on http://localhost:3000)
 */

import fs from 'node:fs';
import path from 'node:path';
import { fileURLToPath } from 'node:url';
import { computeOverlapMetrics, computeSpecializedVocabRate } from '../src/lib/nlpMetrics.ts';
import type { HfModelMode, SimplifyResponse } from '../src/lib/types.ts';

interface DatasetRecord {
  id: string;
  split: 'train' | 'validation' | 'test';
  specialty: string;
  source: string;
  title: string;
  abstract: string;
  referenceSummary: string;
}

interface SampleEval {
  id: string;
  split: string;
  specialty: string;
  model: HfModelMode;
  latencyMs: number;
  origGrade: number;
  simpGrade: number;
  gradeDrop: number;
  origEase: number;
  simpEase: number;
  easeGain: number;
  compressionRatio: number;
  oovRateAfter: number;
  rouge1F1: number;
  rouge2F1: number;
  rougeLF1: number;
  bleu4: number;
  summary: string;
}

const BASE_URL = process.env.EVAL_BASE_URL || 'http://localhost:3000';
const __filename = fileURLToPath(import.meta.url);
const __dirname = path.dirname(__filename);
const datasetPath = path.resolve(__dirname, '../data/biomedical_simplification_dataset.json');
const outputPath = path.resolve(__dirname, '../evaluation_results.json');

const records: DatasetRecord[] = JSON.parse(fs.readFileSync(datasetPath, 'utf-8'));
const evalRecords = records.filter((r) => r.split === 'validation' || r.split === 'test');
const MODELS: HfModelMode[] = ['tfidf', 'bart', 'flan-t5'];

function avg(arr: number[], digits = 3): number {
  const f = 10 ** digits;
  return Math.round((arr.reduce((a, b) => a + b, 0) / Math.max(1, arr.length)) * f) / f;
}

async function runEvaluation() {
  const statusRes = await fetch(`${BASE_URL}/api/status`);
  if (!statusRes.ok) {
    throw new Error(`Server at ${BASE_URL} is not reachable. Start it with "npm run dev" first.`);
  }

  const allResults: SampleEval[] = [];

  for (const model of MODELS) {
    console.log(`\nEvaluating model: ${model.toUpperCase()} on ${evalRecords.length} abstracts (4 validation + 4 held-out test)...`);
    for (const rec of evalRecords) {
      const t0 = Date.now();
      const res = await fetch(`${BASE_URL}/api/simplify`, {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ abstractText: rec.abstract, model }),
      });

      if (!res.ok) {
        throw new Error(`API error (${res.status}) on ${rec.id} [${model}]: ${await res.text()}`);
      }

      const data = (await res.json()) as SimplifyResponse;
      const latencyMs = Date.now() - t0;
      const overlap = computeOverlapMetrics(data.simplifiedSummary, rec.referenceSummary);
      const vocab = computeSpecializedVocabRate(data.simplifiedSummary);
      const compressionRatio =
        Math.round((data.simplifiedMetrics.wordCount / Math.max(1, data.originalMetrics.wordCount)) * 100) /
        100;

      allResults.push({
        id: rec.id,
        split: rec.split,
        specialty: rec.specialty,
        model,
        latencyMs,
        origGrade: data.originalMetrics.fleschKincaidGrade,
        simpGrade: data.simplifiedMetrics.fleschKincaidGrade,
        gradeDrop: data.gradeDrop,
        origEase: data.originalMetrics.fleschReadingEase,
        simpEase: data.simplifiedMetrics.fleschReadingEase,
        easeGain: data.easeGain,
        compressionRatio,
        oovRateAfter: vocab.oovRatePercent,
        ...overlap,
        summary: data.simplifiedSummary,
      });

      console.log(
        `  [${rec.split.padEnd(10)}] ${rec.id.padEnd(16)} | FK: ${data.originalMetrics.fleschKincaidGrade.toFixed(1)} -> ${data.simplifiedMetrics.fleschKincaidGrade.toFixed(1)} (-${data.gradeDrop.toFixed(1)}) | R1=${overlap.rouge1F1.toFixed(3)} RL=${overlap.rougeLF1.toFixed(3)} BLEU=${overlap.bleu4.toFixed(3)} | ${latencyMs}ms`
      );
    }
  }

  const summaryBySplitAndModel: Record<string, Record<string, unknown>> = {};

  for (const split of ['validation', 'test'] as const) {
    console.log(`\n========================================================================`);
    console.log(` AGGREGATE RESULTS — ${split.toUpperCase()} SPLIT (n=4)`);
    console.log(`========================================================================`);
    summaryBySplitAndModel[split] = {};

    for (const model of MODELS) {
      const rows = allResults.filter((r) => r.split === split && r.model === model);
      const agg = {
        origGrade: avg(rows.map((r) => r.origGrade), 1),
        simpGrade: avg(rows.map((r) => r.simpGrade), 1),
        gradeDrop: avg(rows.map((r) => r.gradeDrop), 1),
        origEase: avg(rows.map((r) => r.origEase), 1),
        simpEase: avg(rows.map((r) => r.simpEase), 1),
        easeGain: avg(rows.map((r) => r.easeGain), 1),
        rouge1F1: avg(rows.map((r) => r.rouge1F1), 3),
        rouge2F1: avg(rows.map((r) => r.rouge2F1), 3),
        rougeLF1: avg(rows.map((r) => r.rougeLF1), 3),
        bleu4: avg(rows.map((r) => r.bleu4), 3),
        compressionRatio: avg(rows.map((r) => r.compressionRatio), 2),
        oovRateAfter: avg(rows.map((r) => r.oovRateAfter), 1),
        avgLatencyMs: Math.round(avg(rows.map((r) => r.latencyMs), 0)),
      };
      summaryBySplitAndModel[split][model] = agg;

      console.log(
        `${model.toUpperCase().padEnd(8)} | FK ${agg.origGrade} -> ${agg.simpGrade} (-${agg.gradeDrop}) | ` +
          `FRE ${agg.origEase} -> ${agg.simpEase} (+${agg.easeGain}) | ` +
          `R-1: ${agg.rouge1F1} | R-2: ${agg.rouge2F1} | R-L: ${agg.rougeLF1} | BLEU-4: ${agg.bleu4} | ` +
          `OOV: ${agg.oovRateAfter}% | ${agg.avgLatencyMs}ms`
      );
    }
  }

  fs.writeFileSync(
    outputPath,
    JSON.stringify({ generatedAt: new Date().toISOString(), summary: summaryBySplitAndModel, details: allResults }, null, 2)
  );
  console.log(`\nSaved complete evaluation report to ${outputPath}`);
}

runEvaluation().catch((err) => {
  console.error(err);
  process.exit(1);
});
