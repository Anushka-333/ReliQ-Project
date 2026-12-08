import React from 'react';
import {
  FileText,
  ExternalLink,
  ShieldCheck,
  AlertTriangle,
  Clock,
  Sparkles,
  Layers,
  X,
  Network,
  Radar,
  Radio,
  Cpu,
  Search,
} from 'lucide-react';

export default function EvidencePanel({ evidenceData, onClose }) {
  if (!evidenceData) {
    return (
      <div className="cyber-panel rounded-2xl p-6 h-full flex flex-col justify-between relative overflow-hidden shadow-2xl">
        {/* Background Radar Glow */}
        <div className="absolute top-1/2 left-1/2 -translate-x-1/2 -translate-y-1/2 w-72 h-72 bg-cyan-500/5 rounded-full blur-2xl pointer-events-none" />

        {/* Panel Header */}
        <div className="flex items-center justify-between pb-3 border-b border-cyan-500/15">
          <div className="flex items-center space-x-2.5">
            <div className="w-8 h-8 rounded-xl bg-cyan-950/80 border border-cyan-500/30 flex items-center justify-center text-cyan-400">
              <Radar className="w-4 h-4 animate-spin-slow" />
            </div>
            <div>
              <h3 className="text-sm font-bold text-white tracking-tight">Evidence Grounding Radar</h3>
              <p className="text-[11px] text-slate-400 font-mono">FAISS IndexFlatIP • 384-Dim</p>
            </div>
          </div>
          <span className="px-2 py-0.5 rounded-full text-[10px] font-mono font-semibold bg-emerald-950/80 text-emerald-400 border border-emerald-500/30 flex items-center gap-1">
            <span className="w-1.5 h-1.5 rounded-full bg-emerald-400 animate-pulse" />
            STANDBY
          </span>
        </div>

        {/* Central Graphic: Animated Concentric Vector Radar */}
        <div className="py-8 my-auto flex flex-col items-center text-center relative z-10">
          <div className="relative w-44 h-44 flex items-center justify-center mb-5">
            {/* Radar concentric rings */}
            <div className="absolute inset-0 rounded-full border border-cyan-500/20 animate-ping opacity-30" />
            <div className="absolute inset-4 rounded-full border border-cyan-500/30 border-dashed" />
            <div className="absolute inset-10 rounded-full border border-sky-500/40" />
            
            {/* Center Core */}
            <div className="w-20 h-20 rounded-full bg-gradient-to-br from-cyan-950 via-slate-900 to-blue-950 border border-cyan-400/50 flex flex-col items-center justify-center text-cyan-300 shadow-lg shadow-cyan-500/20">
              <Network className="w-6 h-6 text-cyan-400 mb-0.5" />
              <span className="text-[10px] font-mono font-bold">47 RFCs</span>
            </div>
          </div>

          <h4 className="text-sm font-semibold text-white mb-1.5">
            Real-Time Semantic Grounding Active
          </h4>
          <p className="text-xs text-slate-400 max-w-xs leading-relaxed">
            Execute any query in the QA Workbench. ReliQ will search the 47 authoritative IETF RFC passages, map cosine scores, and verify citations here.
          </p>
        </div>

        {/* Feature Specs */}
        <div className="grid grid-cols-2 gap-2.5 pt-4 border-t border-slate-800/80 text-xs">
          <div className="p-2.5 rounded-xl bg-slate-900/60 border border-slate-800 text-[11px]">
            <span className="text-slate-400 block mb-0.5">Threshold ($\tau$)</span>
            <span className="font-mono text-cyan-400 font-semibold">0.30 Cosine Min</span>
          </div>
          <div className="p-2.5 rounded-xl bg-slate-900/60 border border-slate-800 text-[11px]">
            <span className="text-slate-400 block mb-0.5">Embedding Model</span>
            <span className="font-mono text-sky-400 font-semibold">all-MiniLM-L6-v2</span>
          </div>
        </div>
      </div>
    );
  }

  const {
    query,
    has_sufficient_evidence,
    retrieved_chunks = [],
    citations = [],
    retrieval_latency_ms = 0,
    generation_latency_ms = 0,
    total_latency_ms = 0,
  } = evidenceData;

  const getScoreColor = (score) => {
    if (score >= 0.70) return 'text-emerald-400 bg-emerald-950/80 border-emerald-500/40';
    if (score >= 0.45) return 'text-cyan-400 bg-cyan-950/80 border-cyan-500/40';
    return 'text-amber-400 bg-amber-950/80 border-amber-500/40';
  };

  return (
    <div className="cyber-panel rounded-2xl p-5 flex flex-col h-full overflow-hidden shadow-2xl relative">
      {/* Header */}
      <div className="flex items-center justify-between pb-3.5 border-b border-cyan-500/15">
        <div className="flex items-center space-x-2.5">
          <div className="w-8 h-8 rounded-xl bg-cyan-950/80 border border-cyan-500/30 flex items-center justify-center text-cyan-400">
            <Layers className="w-4 h-4" />
          </div>
          <div>
            <h3 className="text-sm font-bold text-white tracking-tight">Retrieved RFC Specifications</h3>
            <p className="text-[11px] text-slate-400 font-mono">FAISS IndexFlatIP Cosine Similarity</p>
          </div>
        </div>
        {onClose && (
          <button
            onClick={onClose}
            className="p-1.5 rounded-lg text-slate-400 hover:text-white hover:bg-slate-900 transition-colors cursor-pointer"
          >
            <X className="w-4 h-4" />
          </button>
        )}
      </div>

      {/* Latency Telemetry Bar */}
      <div className="grid grid-cols-3 gap-2 my-3 p-2.5 rounded-xl bg-slate-950/70 border border-slate-800 text-center">
        <div>
          <span className="text-[10px] text-slate-400 block uppercase font-mono">Vector Search</span>
          <span className="text-xs font-mono font-bold text-cyan-400">
            {retrieval_latency_ms.toFixed(1)} ms
          </span>
        </div>
        <div>
          <span className="text-[10px] text-slate-400 block uppercase font-mono">SLM Inference</span>
          <span className="text-xs font-mono font-bold text-sky-400">
            {generation_latency_ms.toFixed(1)} ms
          </span>
        </div>
        <div>
          <span className="text-[10px] text-slate-400 block uppercase font-mono">Total Roundtrip</span>
          <span className="text-xs font-mono font-bold text-white">
            {total_latency_ms.toFixed(1)} ms
          </span>
        </div>
      </div>

      {/* Evidence Guardrail Status Banner */}
      <div
        className={`mb-3 p-3 rounded-xl border text-xs flex items-center space-x-2.5 ${
          has_sufficient_evidence
            ? 'bg-emerald-950/40 border-emerald-500/30 text-emerald-300'
            : 'bg-amber-950/40 border-amber-500/30 text-amber-300'
        }`}
      >
        {has_sufficient_evidence ? (
          <ShieldCheck className="w-4 h-4 shrink-0 text-emerald-400" />
        ) : (
          <AlertTriangle className="w-4 h-4 shrink-0 text-amber-400" />
        )}
        <div className="flex-1">
          <span className="font-semibold block text-xs">
            {has_sufficient_evidence
              ? 'Sufficient RFC Grounding Verified'
              : 'Out-of-Domain Abstention Guardrail Active'}
          </span>
          <span className="text-[11px] text-slate-400">
            {has_sufficient_evidence
              ? 'Passages passed similarity threshold. Responses are strictly grounded.'
              : 'Similarity below threshold. Guardrail prevents ungrounded hallucinations.'}
          </span>
        </div>
      </div>

      {/* Active Citations */}
      {citations.length > 0 && (
        <div className="mb-3">
          <span className="text-[11px] font-semibold text-slate-300 block mb-1.5 font-mono">
            Active Citations in Response:
          </span>
          <div className="flex flex-wrap gap-1.5">
            {citations.map((cite, idx) => (
              <span
                key={idx}
                className="px-2 py-0.5 rounded-md text-xs font-mono bg-cyan-950/80 text-cyan-300 border border-cyan-500/40"
              >
                {cite}
              </span>
            ))}
          </div>
        </div>
      )}

      {/* Chunks List */}
      <div className="flex-1 overflow-y-auto space-y-3 pr-1">
        <span className="text-[11px] font-semibold text-slate-400 uppercase tracking-wider block font-mono">
          Retrieved Chunks ({retrieved_chunks.length})
        </span>

        {retrieved_chunks.length === 0 ? (
          <div className="p-4 rounded-xl bg-slate-950/50 border border-slate-800 text-center text-xs text-slate-500">
            No matching RFC passages found above threshold.
          </div>
        ) : (
          retrieved_chunks.map((chunk, index) => (
            <div
              key={chunk.chunk_id || index}
              className="p-3.5 rounded-xl bg-slate-950/70 border border-slate-800/80 hover:border-cyan-500/40 transition-all text-xs group"
            >
              {/* Chunk Header */}
              <div className="flex items-start justify-between gap-2 mb-2">
                <div className="flex items-center space-x-1.5">
                  <span className="px-1.5 py-0.5 rounded text-[10px] font-mono font-semibold bg-slate-900 border border-slate-700 text-cyan-300">
                    [Source {index + 1}]
                  </span>
                  <span className="font-semibold text-slate-200 line-clamp-1 group-hover:text-cyan-300 transition-colors">
                    {chunk.title}
                  </span>
                </div>
                <span
                  className={`px-2 py-0.5 rounded-full font-mono text-[10px] font-bold border ${getScoreColor(
                    chunk.similarity_score
                  )}`}
                >
                  {(chunk.similarity_score * 100).toFixed(1)}% match
                </span>
              </div>

              {/* RFC Specification Reference */}
              <div className="flex items-center justify-between text-[11px] text-slate-400 mb-2">
                <span className="font-mono text-slate-400">{chunk.source_reference}</span>
                {chunk.source_url && (
                  <a
                    href={chunk.source_url}
                    target="_blank"
                    rel="noopener noreferrer"
                    className="flex items-center space-x-1 text-cyan-400 hover:text-cyan-300 hover:underline"
                  >
                    <span>IETF Spec</span>
                    <ExternalLink className="w-3 h-3" />
                  </a>
                )}
              </div>

              {/* Passage Content */}
              <p className="text-slate-300 font-mono text-[11px] bg-slate-900/90 p-2.5 rounded-lg border border-slate-800/80 whitespace-pre-wrap leading-relaxed line-clamp-6 hover:line-clamp-none transition-all cursor-pointer">
                {chunk.content}
              </p>
            </div>
          ))
        )}
      </div>
    </div>
  );
}
