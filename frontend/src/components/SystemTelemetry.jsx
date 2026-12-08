import React, { useState } from 'react';
import {
  Cpu,
  HardDrive,
  Database,
  Layers,
  Power,
  RotateCcw,
  CheckCircle2,
  AlertCircle,
  HelpCircle,
  Server,
  Zap,
} from 'lucide-react';
import { api } from '../services/api';

export default function SystemTelemetry({
  systemInfo,
  modelStatus,
  indexStatus,
  adapterStatus,
  onUpdate,
}) {
  const [loadingAction, setLoadingAction] = useState(null);
  const [actionMessage, setActionMessage] = useState(null);

  const handleModelToggle = async () => {
    try {
      if (modelStatus?.is_loaded) {
        setLoadingAction('unload-model');
        await api.unloadModel();
        setActionMessage({ type: 'success', text: 'Model successfully unloaded from RAM.' });
      } else {
        setLoadingAction('load-model');
        await api.loadModel();
        setActionMessage({ type: 'success', text: 'Model loaded and dynamically quantized to INT8.' });
      }
      onUpdate();
    } catch (err) {
      setActionMessage({ type: 'error', text: err.message });
    } finally {
      setLoadingAction(null);
    }
  };

  const handleRebuildIndex = async () => {
    try {
      setLoadingAction('rebuild-index');
      const res = await api.buildIndex();
      setActionMessage({
        type: 'success',
        text: `FAISS index re-indexed successfully with ${res.total_vectors} passages.`,
      });
      onUpdate();
    } catch (err) {
      setActionMessage({ type: 'error', text: err.message });
    } finally {
      setLoadingAction(null);
    }
  };

  const handleUnloadAdapter = async () => {
    try {
      setLoadingAction('unload-adapter');
      await api.unloadAdapter();
      setActionMessage({ type: 'success', text: 'LoRA adapter detached. Pure base model active.' });
      onUpdate();
    } catch (err) {
      setActionMessage({ type: 'error', text: err.message });
    } finally {
      setLoadingAction(null);
    }
  };

  const cpuPercent = systemInfo?.cpu?.usage_percent ?? 0;
  const ramPercent = systemInfo?.memory?.usage_percent ?? 0;
  const ramUsedGb = systemInfo?.memory?.used_gb ?? 0;
  const ramTotalGb = systemInfo?.memory?.total_gb ?? 0;

  return (
    <div className="space-y-6">
      {/* Action Notification Banner */}
      {actionMessage && (
        <div
          className={`flex items-center justify-between p-4 rounded-xl border text-sm ${
            actionMessage.type === 'success'
              ? 'bg-emerald-950/40 border-emerald-500/40 text-emerald-300'
              : 'bg-rose-950/40 border-rose-500/40 text-rose-300'
          }`}
        >
          <div className="flex items-center space-x-2">
            {actionMessage.type === 'success' ? (
              <CheckCircle2 className="w-5 h-5 shrink-0 text-emerald-400" />
            ) : (
              <AlertCircle className="w-5 h-5 shrink-0 text-rose-400" />
            )}
            <span>{actionMessage.text}</span>
          </div>
          <button
            onClick={() => setActionMessage(null)}
            className="text-xs opacity-70 hover:opacity-100"
          >
            Dismiss
          </button>
        </div>
      )}

      {/* Telemetry Cards Grid */}
      <div className="grid grid-cols-1 md:grid-cols-2 lg:grid-cols-4 gap-4">
        {/* CPU Telemetry Card */}
        <div className="bg-slate-900/60 border border-slate-800 rounded-xl p-5 hover:border-slate-700 transition-all">
          <div className="flex items-center justify-between mb-3">
            <span className="text-xs font-semibold text-slate-400 uppercase tracking-wider flex items-center gap-1.5">
              <Cpu className="w-4 h-4 text-sky-400" />
              Processor (CPU)
            </span>
            <span className="text-xs px-2 py-0.5 rounded-full bg-slate-800 text-slate-300 border border-slate-700">
              {systemInfo?.cpu?.logical_cores ?? 8} Cores
            </span>
          </div>
          <div className="flex items-baseline justify-between mb-2">
            <span className="text-2xl font-bold text-white">{cpuPercent}%</span>
            <span className="text-xs text-slate-400 truncate max-w-[150px]">
              {systemInfo?.cpu?.processor ?? '12th Gen Intel Core'}
            </span>
          </div>
          <div className="w-full bg-slate-800 rounded-full h-2 overflow-hidden">
            <div
              className={`h-full transition-all duration-500 ${
                cpuPercent > 80 ? 'bg-rose-500' : cpuPercent > 50 ? 'bg-amber-400' : 'bg-sky-500'
              }`}
              style={{ width: `${Math.min(100, Math.max(5, cpuPercent))}%` }}
            />
          </div>
        </div>

        {/* System Memory Card */}
        <div className="bg-slate-900/60 border border-slate-800 rounded-xl p-5 hover:border-slate-700 transition-all">
          <div className="flex items-center justify-between mb-3">
            <span className="text-xs font-semibold text-slate-400 uppercase tracking-wider flex items-center gap-1.5">
              <HardDrive className="w-4 h-4 text-cyan-400" />
              System RAM
            </span>
            <span className="text-xs px-2 py-0.5 rounded-full bg-slate-800 text-slate-300 border border-slate-700">
              {ramUsedGb} / {ramTotalGb} GB
            </span>
          </div>
          <div className="flex items-baseline justify-between mb-2">
            <span className="text-2xl font-bold text-white">{ramPercent}%</span>
            <span className="text-xs text-slate-400">
              Available: {systemInfo?.memory?.available_gb ?? 0} GB
            </span>
          </div>
          <div className="w-full bg-slate-800 rounded-full h-2 overflow-hidden">
            <div
              className={`h-full transition-all duration-500 ${
                ramPercent > 85 ? 'bg-rose-500' : ramPercent > 70 ? 'bg-amber-400' : 'bg-cyan-500'
              }`}
              style={{ width: `${Math.min(100, Math.max(5, ramPercent))}%` }}
            />
          </div>
        </div>

        {/* SLM Model Lifecycle Card */}
        <div className="bg-slate-900/60 border border-slate-800 rounded-xl p-5 hover:border-slate-700 transition-all">
          <div className="flex items-center justify-between mb-3">
            <span className="text-xs font-semibold text-slate-400 uppercase tracking-wider flex items-center gap-1.5">
              <Zap className="w-4 h-4 text-amber-400" />
              SmolLM2 State
            </span>
            <span
              className={`text-xs px-2 py-0.5 rounded-full border ${
                modelStatus?.is_loaded
                  ? 'bg-emerald-500/10 text-emerald-400 border-emerald-500/30'
                  : 'bg-slate-800 text-slate-400 border-slate-700'
              }`}
            >
              {modelStatus?.is_loaded ? 'In Memory' : 'Unloaded'}
            </span>
          </div>
          <div className="text-sm font-semibold text-white truncate mb-1">
            {modelStatus?.model_name?.split('/').pop() || 'SmolLM2-1.7B-Instruct'}
          </div>
          <div className="flex items-center justify-between text-xs text-slate-400 mb-3">
            <span>Device: {modelStatus?.device || 'cpu'}</span>
            <span>RAM: {modelStatus?.memory_used_mb ?? 0} MB</span>
          </div>
          <button
            onClick={handleModelToggle}
            disabled={loadingAction === 'load-model' || loadingAction === 'unload-model'}
            className={`w-full py-1.5 px-3 rounded-lg text-xs font-medium border flex items-center justify-center space-x-1.5 transition-colors ${
              modelStatus?.is_loaded
                ? 'bg-rose-500/10 text-rose-300 border-rose-500/30 hover:bg-rose-500/20'
                : 'bg-sky-500/10 text-sky-300 border-sky-500/30 hover:bg-sky-500/20'
            }`}
          >
            <Power className="w-3.5 h-3.5" />
            <span>
              {loadingAction === 'load-model'
                ? 'Loading Model...'
                : loadingAction === 'unload-model'
                ? 'Unloading...'
                : modelStatus?.is_loaded
                ? 'Free Model RAM'
                : 'Preload Model (Int8)'}
            </span>
          </button>
        </div>

        {/* FAISS Vector DB Card */}
        <div className="bg-slate-900/60 border border-slate-800 rounded-xl p-5 hover:border-slate-700 transition-all">
          <div className="flex items-center justify-between mb-3">
            <span className="text-xs font-semibold text-slate-400 uppercase tracking-wider flex items-center gap-1.5">
              <Database className="w-4 h-4 text-emerald-400" />
              FAISS Index
            </span>
            <span
              className={`text-xs px-2 py-0.5 rounded-full border ${
                indexStatus?.is_indexed
                  ? 'bg-emerald-500/10 text-emerald-400 border-emerald-500/30'
                  : 'bg-rose-500/10 text-rose-400 border-rose-500/30'
              }`}
            >
              {indexStatus?.is_indexed ? 'Ready' : 'Not Loaded'}
            </span>
          </div>
          <div className="flex items-baseline justify-between mb-1">
            <span className="text-2xl font-bold text-white">
              {indexStatus?.total_vectors ?? 0}
            </span>
            <span className="text-xs text-slate-400">Passages Indexed</span>
          </div>
          <p className="text-xs text-slate-400 truncate mb-3">
            Embedder: all-MiniLM-L6-v2 (384-dim)
          </p>
          <button
            onClick={handleRebuildIndex}
            disabled={loadingAction === 'rebuild-index'}
            className="w-full py-1.5 px-3 rounded-lg text-xs font-medium border border-slate-700 bg-slate-800 text-slate-300 hover:bg-slate-700 transition-colors flex items-center justify-center space-x-1.5"
          >
            <RotateCcw className="w-3.5 h-3.5" />
            <span>
              {loadingAction === 'rebuild-index' ? 'Re-indexing...' : 'Refresh Vector Index'}
            </span>
          </button>
        </div>
      </div>

      {/* Research & Architectural Context Banner for Viva */}
      <div className="bg-slate-900/40 border border-slate-800 rounded-2xl p-6">
        <h3 className="text-base font-semibold text-white mb-2 flex items-center space-x-2">
          <Server className="w-5 h-5 text-sky-400" />
          <span>ReliQ Architecture & Hardware Optimization Strategy</span>
        </h3>
        <p className="text-sm text-slate-300 leading-relaxed mb-4">
          ReliQ investigates reliable, fact-grounded inference using Small Language Models on commodity consumer hardware (Lenovo IdeaPad 3, Intel Core i3-1215U, 8GB RAM).
          Local inference applies <strong className="text-sky-300">PyTorch Dynamic Int8 Quantization</strong> on linear layers, reducing memory consumption by ~50% with negligible loss in semantic quality. Heavy fine-tuning uses parameter-efficient Low-Rank Adaptation (LoRA, $r=8, \alpha=16$) executed via cloud GPU acceleration (Google Colab T4).
        </p>
        <div className="grid grid-cols-1 sm:grid-cols-3 gap-3 text-xs">
          <div className="bg-slate-800/60 p-3 rounded-lg border border-slate-700/60">
            <span className="text-slate-400 block mb-1">Domain Corpus</span>
            <span className="font-semibold text-white">IETF RFCs (TCP, UDP, ICMP, ARP, DNS, HTTP, OSPF, BGP)</span>
          </div>
          <div className="bg-slate-800/60 p-3 rounded-lg border border-slate-700/60">
            <span className="text-slate-400 block mb-1">Retrieval Engine</span>
            <span className="font-semibold text-white">FAISS IndexFlatIP (Inner Product) + MiniLM-L6</span>
          </div>
          <div className="bg-slate-800/60 p-3 rounded-lg border border-slate-700/60">
            <span className="text-slate-400 block mb-1">Active LoRA Adapter</span>
            <span className="font-semibold text-white">
              {adapterStatus?.is_adapter_active ? adapterStatus.adapter_name : 'None (Base SmolLM2 Active)'}
            </span>
          </div>
        </div>
      </div>
    </div>
  );
}
