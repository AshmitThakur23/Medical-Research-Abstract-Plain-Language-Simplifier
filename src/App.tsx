import { useEffect, useMemo, useRef, useState, type DragEvent } from 'react';
import {
  AlertCircle,
  Check,
  Copy,
  Eraser,
  FileText,
  Loader2,
  Sparkles,
  Upload,
} from 'lucide-react';
import { analyzeReadability } from './lib/readability';
import { SAMPLE_ABSTRACTS } from './lib/sampleCorpus';
import type { HfModelMode, SimplifyResponse, StatusResponse } from './lib/types';

export default function App() {
  const [inputText, setInputText] = useState<string>(SAMPLE_ABSTRACTS[0].text);
  const [activeSampleId, setActiveSampleId] = useState<string | null>(SAMPLE_ABSTRACTS[0].id);
  const [sourceLabel, setSourceLabel] = useState<string>(SAMPLE_ABSTRACTS[0].source);
  const [selectedModel, setSelectedModel] = useState<HfModelMode>('flan-t5');

  const [status, setStatus] = useState<StatusResponse | null>(null);
  const [result, setResult] = useState<SimplifyResponse | null>(null);

  const [isSimplifying, setIsSimplifying] = useState(false);
  const [isReadingFile, setIsReadingFile] = useState(false);
  const [isDragging, setIsDragging] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const [copied, setCopied] = useState(false);

  const fileInputRef = useRef<HTMLInputElement | null>(null);
  const textareaRef = useRef<HTMLTextAreaElement | null>(null);

  useEffect(() => {
    fetch('/api/status')
      .then((res) => (res.ok ? res.json() : null))
      .then((data: StatusResponse | null) => {
        if (data) setStatus(data);
      })
      .catch(() => {
        setStatus(null);
      });
  }, []);

  const liveInputMetrics = useMemo(() => analyzeReadability(inputText), [inputText]);

  const handleLoadSample = (sampleId: string) => {
    const sample = SAMPLE_ABSTRACTS.find((s) => s.id === sampleId);
    if (!sample) return;
    setInputText(sample.text);
    setActiveSampleId(sample.id);
    setSourceLabel(sample.source);
    setResult(null);
    setError(null);
  };

  const handleClear = () => {
    setInputText('');
    setActiveSampleId(null);
    setSourceLabel('Custom Pasted Abstract');
    setResult(null);
    setError(null);
    window.setTimeout(() => textareaRef.current?.focus(), 0);
  };

  const handleFileUpload = async (file: File | null | undefined) => {
    if (!file) return;
    setError(null);

    const lower = file.name.toLowerCase();
    const isPdf = file.type === 'application/pdf' || lower.endsWith('.pdf');
    const isTxt =
      file.type.startsWith('text/') || lower.endsWith('.txt') || lower.endsWith('.md');

    if (!isPdf && !isTxt) {
      setError('Please upload a .PDF or .TXT medical paper file.');
      return;
    }

    if (file.size > 12 * 1024 * 1024) {
      setError('File exceeds the 12 MB limit. Please upload a smaller medical paper.');
      return;
    }

    if (isTxt) {
      try {
        const text = (await file.text()).trim();
        if (!text) {
          setError('The uploaded text file is empty.');
          return;
        }
        setInputText(text);
        setActiveSampleId(null);
        setSourceLabel(`Uploaded · ${file.name}`);
        setResult(null);
      } catch {
        setError('Unable to read the uploaded text file.');
      }
      return;
    }

    setIsReadingFile(true);
    try {
      const pdfBase64 = await new Promise<string>((resolve, reject) => {
        const reader = new FileReader();
        reader.onload = () => {
          const dataUrl = typeof reader.result === 'string' ? reader.result : '';
          const commaIdx = dataUrl.indexOf(',');
          resolve(commaIdx !== -1 ? dataUrl.slice(commaIdx + 1) : dataUrl);
        };
        reader.onerror = () => reject(new Error('Could not read PDF file.'));
        reader.readAsDataURL(file);
      });

      const res = await fetch('/api/extract-pdf', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ fileName: file.name, pdfBase64 }),
      });

      const data = await res.json();
      if (!res.ok) {
        throw new Error(data?.error || 'Could not extract text from PDF.');
      }

      setInputText(data.extractedText);
      setActiveSampleId(null);
      const removed = typeof data.artifactsRemoved === 'number' ? data.artifactsRemoved : 0;
      setSourceLabel(
        removed > 0
          ? `Uploaded PDF · ${file.name} (${removed} header/footer ${removed === 1 ? 'artifact' : 'artifacts'} stripped)`
          : `Uploaded PDF · ${file.name}`
      );
      setResult(null);
    } catch (err) {
      setError(err instanceof Error ? err.message : 'PDF upload failed.');
    } finally {
      setIsReadingFile(false);
      if (fileInputRef.current) fileInputRef.current.value = '';
    }
  };

  const handleDragOver = (e: DragEvent<HTMLDivElement>) => {
    e.preventDefault();
    if (!isDragging) setIsDragging(true);
  };

  const handleDragLeave = (e: DragEvent<HTMLDivElement>) => {
    if (e.currentTarget.contains(e.relatedTarget as Node)) return;
    setIsDragging(false);
  };

  const handleDrop = async (e: DragEvent<HTMLDivElement>) => {
    e.preventDefault();
    setIsDragging(false);
    const dropped = e.dataTransfer.files?.[0];
    if (dropped) await handleFileUpload(dropped);
  };

  const handleSimplify = async () => {
    setError(null);
    setIsSimplifying(true);
    try {
      const res = await fetch('/api/simplify', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({
          abstractText: inputText,
          model: selectedModel,
        }),
      });

      const data = await res.json();
      if (!res.ok) {
        throw new Error(data?.error || `Simplification failed (${res.status}).`);
      }

      setResult(data as SimplifyResponse);
    } catch (err) {
      setError(err instanceof Error ? err.message : 'Simplification request failed.');
    } finally {
      setIsSimplifying(false);
    }
  };

  const handleCopySummary = async () => {
    if (!result) return;
    try {
      await navigator.clipboard.writeText(result.simplifiedSummary);
      setCopied(true);
      setTimeout(() => setCopied(false), 1800);
    } catch {
      // Clipboard blocked
    }
  };

  const displayOriginalMetrics = result ? result.originalMetrics : liveInputMetrics;
  const displayOriginalText = result ? result.cleanedOriginal : inputText.trim();
  const simplifiedParagraphs = result
    ? result.simplifiedSummary
        .split(/\n+/)
        .map((p) => p.trim())
        .filter(Boolean)
    : [];

  return (
    <div
      className="min-h-screen bg-[#050814] text-[#F1F5F9] selection:bg-cyan-500/30"
      style={{
        backgroundImage:
          'radial-gradient(ellipse 80% 45% at 50% -8%, rgba(37, 99, 235, 0.18), transparent 72%), radial-gradient(ellipse 50% 35% at 85% 95%, rgba(16, 185, 129, 0.08), transparent 65%)',
      }}
    >
      <div className="mx-auto max-w-[1380px] px-5 py-7 sm:px-8 lg:py-9 space-y-7">
        {/* ZONE 1: Minimal Futuristic Header */}
        <header className="flex flex-wrap items-center justify-between gap-4 border-b border-white/[0.08] pb-5">
          <h1 className="font-display text-xl font-bold tracking-tight text-slate-50 sm:text-2xl lg:text-[28px]">
            Medical Research Abstract Plain-Language Simplifier
          </h1>

          <div
            className="inline-flex items-center gap-2.5 rounded-full border border-emerald-400/25 bg-emerald-500/10 px-3.5 py-1.5 text-xs font-mono font-medium text-emerald-300 whitespace-nowrap shrink-0"
            title="Live Hugging Face Seq2Seq Backend Status"
          >
            <span
              className={`h-2 w-2 rounded-full ${
                status?.hfReady
                  ? 'bg-emerald-400 shadow-[0_0_10px_#34d399]'
                  : 'bg-amber-400 shadow-[0_0_8px_#fbbf24]'
              }`}
              aria-hidden="true"
            />
            <span>{status?.hfReady ? 'Seq2Seq NLP Ready' : 'Checking HF Engine'}</span>
          </div>
        </header>

        {/* ZONE 2: The Input Command Box */}
        <section
          aria-label="Medical abstract input command box"
          onDragOver={handleDragOver}
          onDragLeave={handleDragLeave}
          onDrop={handleDrop}
          className={`rounded-2xl border bg-white/[0.04] backdrop-blur-xl p-5 sm:p-6 transition-all duration-200 ${
            isDragging
              ? 'border-cyan-400/70 shadow-[0_0_32px_-8px_rgba(34,211,238,0.45)]'
              : 'border-white/[0.09] hover:border-white/[0.16]'
          }`}
        >
          <input
            ref={fileInputRef}
            type="file"
            accept=".pdf,.txt,.md,application/pdf,text/plain"
            onChange={(e) => handleFileUpload(e.target.files?.[0])}
            className="hidden"
          />

          {/* Top Sample Pills + Upload & Model Controls */}
          <div className="flex flex-wrap items-center justify-between gap-3 pb-4 border-b border-white/[0.07]">
            <div className="flex flex-wrap items-center gap-2">
              <span className="text-xs font-medium text-slate-400 mr-1">
                PubMed / PLOS Samples:
              </span>
              {SAMPLE_ABSTRACTS.map((sample) => {
                const active = activeSampleId === sample.id;
                return (
                  <button
                    key={sample.id}
                    type="button"
                    onClick={() => handleLoadSample(sample.id)}
                    className={`rounded-lg px-3 py-1.5 text-xs font-medium transition-all duration-150 cursor-pointer whitespace-nowrap shrink-0 ${
                      active
                        ? 'border border-cyan-400/45 bg-cyan-500/15 text-cyan-200'
                        : 'border border-white/[0.08] bg-white/[0.03] text-slate-300 hover:border-white/20 hover:bg-white/[0.07] hover:text-white'
                    }`}
                  >
                    {sample.label}
                  </button>
                );
              })}
            </div>

            <div className="flex flex-wrap items-center gap-2">
              <button
                type="button"
                onClick={() => fileInputRef.current?.click()}
                disabled={isReadingFile}
                className="inline-flex items-center gap-1.5 rounded-lg border border-cyan-400/30 bg-cyan-500/10 px-3 py-1.5 text-xs font-semibold text-cyan-200 hover:bg-cyan-500/20 disabled:opacity-60 transition-colors cursor-pointer whitespace-nowrap shrink-0"
              >
                {isReadingFile ? (
                  <>
                    <Loader2 className="h-3.5 w-3.5 animate-spin" aria-hidden="true" />
                    Extracting PDF…
                  </>
                ) : (
                  <>
                    <Upload className="h-3.5 w-3.5" aria-hidden="true" />
                    Upload Paper (PDF / TXT)
                  </>
                )}
              </button>

              <button
                type="button"
                onClick={handleClear}
                className="inline-flex items-center gap-1.5 rounded-lg border border-white/[0.08] bg-white/[0.03] px-3 py-1.5 text-xs font-medium text-slate-300 hover:border-white/20 hover:text-white transition-colors cursor-pointer whitespace-nowrap shrink-0"
              >
                <Eraser className="h-3.5 w-3.5" aria-hidden="true" />
                Clear
              </button>
            </div>
          </div>

          {/* Dark Borderless Text Input Area */}
          <div className="mt-4">
            <textarea
              ref={textareaRef}
              value={inputText}
              onChange={(e) => {
                setInputText(e.target.value);
                setActiveSampleId(null);
                setSourceLabel('Custom Medical Abstract');
                setError(null);
              }}
              rows={6}
              aria-label="Paste or upload medical research abstract"
              placeholder="Paste any PubMed or PLOS medical research abstract here, or drag & drop a .PDF / .TXT paper onto this box..."
              className="w-full resize-y rounded-xl border border-white/[0.06] bg-[#070B1A]/90 px-4 py-3.5 text-[15px] leading-[1.7] text-[#F1F5F9] placeholder:text-slate-500 focus:border-cyan-400/40 focus:outline-none focus:ring-2 focus:ring-cyan-400/15"
            />
          </div>

          {/* Bottom Command Row: Model Switcher + Word Telemetry + Neon CTA */}
          <div className="mt-4 flex flex-wrap items-center justify-between gap-4">
            <div className="flex flex-wrap items-center gap-4 text-xs text-slate-400">
              <div className="flex items-center gap-1 rounded-lg border border-white/[0.08] bg-[#070B1A]/80 p-1">
                <button
                  type="button"
                  onClick={() => setSelectedModel('flan-t5')}
                  className={`rounded-md px-3 py-1 text-xs font-medium transition-colors cursor-pointer whitespace-nowrap shrink-0 ${
                    selectedModel === 'flan-t5'
                      ? 'bg-cyan-500/20 text-cyan-200 border border-cyan-400/35'
                      : 'text-slate-400 hover:text-slate-200 border border-transparent'
                  }`}
                >
                  Flan-T5 (Seq2Seq)
                </button>
                <button
                  type="button"
                  onClick={() => setSelectedModel('bart')}
                  className={`rounded-md px-3 py-1 text-xs font-medium transition-colors cursor-pointer whitespace-nowrap shrink-0 ${
                    selectedModel === 'bart'
                      ? 'bg-cyan-500/20 text-cyan-200 border border-cyan-400/35'
                      : 'text-slate-400 hover:text-slate-200 border border-transparent'
                  }`}
                >
                  DistilBART (Seq2Seq)
                </button>
                <button
                  type="button"
                  onClick={() => setSelectedModel('tfidf')}
                  className={`rounded-md px-3 py-1 text-xs font-medium transition-colors cursor-pointer whitespace-nowrap shrink-0 ${
                    selectedModel === 'tfidf'
                      ? 'bg-amber-500/20 text-amber-200 border border-amber-400/35'
                      : 'text-slate-400 hover:text-slate-200 border border-transparent'
                  }`}
                >
                  TF-IDF (Baseline)
                </button>
              </div>

              <span className="font-mono tabular-nums text-slate-400">
                {sourceLabel} · {liveInputMetrics.wordCount} words · Baseline Grade{' '}
                {liveInputMetrics.fleschKincaidGrade.toFixed(1)}
              </span>
            </div>

            <button
              type="button"
              onClick={handleSimplify}
              disabled={isSimplifying || isReadingFile || liveInputMetrics.wordCount < 20}
              className="inline-flex items-center gap-2 rounded-xl bg-gradient-to-r from-cyan-500 to-emerald-400 px-6 py-3 text-sm font-display font-bold text-[#041016] shadow-[0_0_24px_-4px_rgba(34,211,238,0.6)] transition-all duration-200 hover:brightness-110 hover:shadow-[0_0_32px_-2px_rgba(52,211,153,0.75)] active:scale-[0.99] disabled:cursor-not-allowed disabled:opacity-45 disabled:shadow-none cursor-pointer whitespace-nowrap shrink-0"
            >
              {isSimplifying ? (
                <>
                  <Loader2 className="h-4 w-4 animate-spin" aria-hidden="true" />
                  Scanning & Simplifying…
                </>
              ) : (
                <>
                  <Sparkles className="h-4 w-4" aria-hidden="true" />
                  Simplify Abstract
                </>
              )}
            </button>
          </div>

          {/* Pulsing Scanning Progress Bar */}
          {isSimplifying && (
            <div className="mt-4 space-y-2" aria-live="polite">
              <div className="h-1.5 w-full overflow-hidden rounded-full bg-white/[0.07]">
                <div className="animate-scan-sweep h-full w-2/5 rounded-full bg-gradient-to-r from-transparent via-cyan-400 to-emerald-400" />
              </div>
              <div className="flex items-center justify-between text-xs font-mono text-cyan-300/90">
                <span>
                  Running Hugging Face Seq2Seq inference & parallel Flesch-Kincaid analysis…
                </span>
                <span>Beam Decoding</span>
              </div>
            </div>
          )}

          {error && (
            <div
              role="alert"
              className="mt-4 flex items-start gap-2.5 rounded-xl border border-rose-400/30 bg-rose-500/10 px-4 py-3 text-xs text-rose-200"
            >
              <AlertCircle className="mt-0.5 h-4 w-4 shrink-0 text-rose-400" aria-hidden="true" />
              <span className="leading-relaxed">{error}</span>
            </div>
          )}
        </section>

        {/* ZONE 3: 50/50 Split-Screen Comparator + HUD Readability Strip */}
        <section
          aria-label="Side-by-side technical and patient-friendly comparator"
          className="grid grid-cols-1 gap-6 lg:grid-cols-2 lg:items-stretch"
        >
          {/* LEFT CARD: Original Technical Abstract (Cool Slate-Blue / Indigo Glow) */}
          <div className="flex flex-col justify-between gap-4">
            <article className="flex-1 flex flex-col rounded-2xl border border-indigo-400/30 bg-white/[0.04] backdrop-blur-xl shadow-[0_0_32px_-14px_rgba(99,102,241,0.45)] transition-all duration-200 hover:-translate-y-0.5 hover:border-indigo-400/50">
              <div className="flex items-center justify-between gap-3 border-b border-white/[0.07] px-6 py-4">
                <div className="flex items-center gap-2.5">
                  <FileText className="h-4 w-4 text-indigo-300 shrink-0" aria-hidden="true" />
                  <h2 className="font-display text-sm font-semibold tracking-wide text-indigo-100">
                    Original Technical Abstract
                  </h2>
                </div>
                <span className="font-mono text-xs text-slate-400 tabular-nums">
                  {displayOriginalMetrics.wordCount} words · {displayOriginalMetrics.sentenceCount}{' '}
                  sentences
                </span>
              </div>

              <div className="flex-1 px-6 py-5">
                {displayOriginalText ? (
                  <p className="text-[15.5px] leading-[1.78] text-[#F1F5F9]/90 tracking-[0.01em] whitespace-pre-line">
                    {displayOriginalText}
                  </p>
                ) : (
                  <p className="text-sm text-slate-500">
                    Paste or upload a medical research abstract above to inspect its technical text
                    and baseline Flesch-Kincaid complexity.
                  </p>
                )}
              </div>

              {result && (result.wasTrimmed || result.artifactsRemoved > 0) && (
                <div className="border-t border-white/[0.06] px-6 py-2.5 text-xs text-indigo-300/80 space-y-0.5">
                  {result.artifactsRemoved > 0 && (
                    <div>
                      Auto-cleaned {result.artifactsRemoved} journal header/footer{' '}
                      {result.artifactsRemoved === 1 ? 'artifact' : 'artifacts'} (ISSN, Vol., URL,
                      or page number).
                    </div>
                  )}
                  {result.wasTrimmed && (
                    <div>
                      Input was automatically trimmed cleanly to fit the Seq2Seq token window.
                    </div>
                  )}
                </div>
              )}
            </article>

            {/* LEFT HUD READABILITY STRIP */}
            <div className="grid grid-cols-2 gap-4">
              <div className="rounded-xl border border-indigo-400/25 bg-white/[0.04] backdrop-blur-xl px-5 py-4 transition-colors hover:border-indigo-400/45">
                <div className="text-xs font-medium text-slate-400">
                  Flesch-Kincaid Grade Level
                </div>
                <div className="mt-1.5 flex items-baseline gap-2 font-mono tabular-nums">
                  <span className="text-2xl font-bold text-indigo-200">
                    Grade {displayOriginalMetrics.fleschKincaidGrade.toFixed(1)}
                  </span>
                </div>
                <div className="mt-1 text-xs text-slate-400 truncate">
                  {displayOriginalMetrics.readingLevelLabel}
                </div>
              </div>

              <div className="rounded-xl border border-indigo-400/25 bg-white/[0.04] backdrop-blur-xl px-5 py-4 transition-colors hover:border-indigo-400/45">
                <div className="text-xs font-medium text-slate-400">Flesch Reading Ease</div>
                <div className="mt-1.5 flex items-baseline gap-1.5 font-mono tabular-nums">
                  <span className="text-2xl font-bold text-indigo-200">
                    {displayOriginalMetrics.fleschReadingEase.toFixed(1)}
                  </span>
                  <span className="text-xs text-slate-400">/ 100</span>
                </div>
                <div className="mt-1 text-xs text-slate-400 truncate">
                  {displayOriginalMetrics.readingEaseBand}
                </div>
              </div>
            </div>
          </div>

          {/* RIGHT CARD: Patient-Friendly Summary (Bright Cyan / Emerald Glow) */}
          <div className="flex flex-col justify-between gap-4">
            <article className="flex-1 flex flex-col rounded-2xl border border-emerald-400/35 bg-white/[0.04] backdrop-blur-xl shadow-[0_0_36px_-14px_rgba(16,185,129,0.45)] transition-all duration-200 hover:-translate-y-0.5 hover:border-emerald-400/60">
              <div className="flex items-center justify-between gap-3 border-b border-white/[0.07] px-6 py-4">
                <div className="flex items-center gap-2.5 min-w-0">
                  <Sparkles className="h-4 w-4 text-emerald-300 shrink-0" aria-hidden="true" />
                  <h2 className="font-display text-sm font-semibold tracking-wide text-emerald-100 truncate">
                    Patient-Friendly Summary
                  </h2>
                </div>

                <div className="flex items-center gap-3 shrink-0">
                  {result && (
                    <span className="hidden sm:inline font-mono text-[11px] text-cyan-300/90">
                      {result.modelUsed}
                    </span>
                  )}
                  {result && (
                    <button
                      type="button"
                      onClick={handleCopySummary}
                      className="inline-flex items-center gap-1.5 rounded-lg border border-emerald-400/30 bg-emerald-500/10 px-2.5 py-1 text-xs font-medium text-emerald-200 hover:bg-emerald-500/20 transition-colors cursor-pointer whitespace-nowrap shrink-0"
                    >
                      {copied ? (
                        <>
                          <Check className="h-3.5 w-3.5 text-emerald-300" aria-hidden="true" />
                          Copied
                        </>
                      ) : (
                        <>
                          <Copy className="h-3.5 w-3.5" aria-hidden="true" />
                          Copy
                        </>
                      )}
                    </button>
                  )}
                </div>
              </div>

              <div className="flex-1 px-6 py-5">
                {isSimplifying ? (
                  <div className="space-y-3.5 animate-pulse">
                    <div className="h-4 w-11/12 rounded bg-white/10" />
                    <div className="h-4 w-full rounded bg-white/10" />
                    <div className="h-4 w-5/6 rounded bg-white/10" />
                    <div className="pt-3 h-4 w-full rounded bg-white/10" />
                    <div className="h-4 w-4/5 rounded bg-white/10" />
                  </div>
                ) : result ? (
                  <div className="space-y-4 text-[16px] leading-[1.82] text-[#F1F5F9] tracking-[0.01em]">
                    {simplifiedParagraphs.map((para, idx) => (
                      <p key={idx}>{para}</p>
                    ))}
                  </div>
                ) : (
                  <div className="flex h-full min-h-[220px] flex-col items-center justify-center text-center px-4">
                    <p className="font-display text-base font-semibold text-slate-200">
                      Awaiting Simplification
                    </p>
                    <p className="mt-2 max-w-md text-sm text-slate-400 leading-relaxed">
                      Click <span className="font-semibold text-cyan-300">Simplify Abstract</span>{' '}
                      above to run Hugging Face Seq2Seq decoding and compare side-by-side
                      Flesch-Kincaid readability scores.
                    </p>
                  </div>
                )}
              </div>

              {result && (
                <div className="border-t border-white/[0.06] px-6 py-2.5 flex items-center justify-between text-xs font-mono text-slate-400 tabular-nums">
                  <span>
                    {result.simplifiedMetrics.wordCount} words ·{' '}
                    {result.simplifiedMetrics.sentenceCount} sentences
                  </span>
                  <span className="text-emerald-300/90">
                    Avg {result.simplifiedMetrics.avgWordsPerSentence.toFixed(1)} words/sentence
                  </span>
                </div>
              )}
            </article>

            {/* RIGHT HUD READABILITY STRIP WITH NEON EMERALD GRADE-LEVEL DROP */}
            <div className="grid grid-cols-1 gap-4 sm:grid-cols-3">
              <div className="rounded-xl border border-emerald-400/25 bg-white/[0.04] backdrop-blur-xl px-4 py-4 transition-colors hover:border-emerald-400/50">
                <div className="text-xs font-medium text-slate-400">Flesch-Kincaid Grade</div>
                <div className="mt-1.5 font-mono text-2xl font-bold text-cyan-200 tabular-nums">
                  {result ? `Grade ${result.simplifiedMetrics.fleschKincaidGrade.toFixed(1)}` : '—'}
                </div>
                <div className="mt-1 text-xs text-slate-400 truncate">
                  {result ? result.simplifiedMetrics.readingLevelLabel : 'Target: Grade 6–8'}
                </div>
              </div>

              <div className="rounded-xl border border-emerald-400/25 bg-white/[0.04] backdrop-blur-xl px-4 py-4 transition-colors hover:border-emerald-400/50">
                <div className="text-xs font-medium text-slate-400">Flesch Reading Ease</div>
                <div className="mt-1.5 flex items-baseline gap-1 font-mono tabular-nums">
                  <span className="text-2xl font-bold text-cyan-200">
                    {result ? result.simplifiedMetrics.fleschReadingEase.toFixed(1) : '—'}
                  </span>
                  {result && <span className="text-xs text-slate-400">/ 100</span>}
                </div>
                <div className="mt-1 text-xs text-slate-400 truncate">
                  {result
                    ? `${result.easeGain >= 0 ? '+' : ''}${result.easeGain.toFixed(1)} pts · ${result.simplifiedMetrics.readingEaseBand}`
                    : 'Higher = easier'}
                </div>
              </div>

              <div className="rounded-xl border border-emerald-400/45 bg-emerald-500/10 backdrop-blur-xl px-4 py-4 shadow-[0_0_24px_-8px_rgba(16,185,129,0.45)]">
                <div className="text-xs font-medium text-emerald-200/80">Readability Impact</div>
                <div className="mt-1.5 font-mono text-2xl font-bold text-emerald-300 tabular-nums">
                  {result
                    ? result.gradeDrop > 0
                      ? `-${result.gradeDrop.toFixed(1)} Grades`
                      : result.gradeDrop < 0
                        ? `+${Math.abs(result.gradeDrop).toFixed(1)} Grades`
                        : '0.0 Grades'
                    : '—'}
                </div>
                <div className="mt-1 text-xs text-emerald-200/80 truncate">
                  {result
                    ? result.gradeDrop > 0
                      ? 'Easier for patients'
                      : 'Compare with HF Plain'
                    : 'Grade-level drop'}
                </div>
              </div>
            </div>
          </div>
        </section>
      </div>
    </div>
  );
}
