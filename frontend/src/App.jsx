import React, { useState, useEffect, useCallback } from 'react';
import Navbar from './components/Navbar';
import ChatInterface from './components/ChatInterface';
import EvidencePanel from './components/EvidencePanel';
import ComparisonDashboard from './components/ComparisonDashboard';
import SystemTelemetry from './components/SystemTelemetry';
import { api } from './services/api';
import { ShieldCheck, AlertCircle, Database, Cpu, Layers, Terminal, Sparkles, Server } from 'lucide-react';

export default function App() {
  const [activeTab, setActiveTab] = useState('playground');
  const [isBackendHealthy, setIsBackendHealthy] = useState(false);
  const [systemInfo, setSystemInfo] = useState(null);
  const [modelStatus, setModelStatus] = useState(null);
  const [indexStatus, setIndexStatus] = useState(null);
  const [adapterStatus, setAdapterStatus] = useState(null);
  const [evidenceData, setEvidenceData] = useState(null);
  const [showEvidencePanel, setShowEvidencePanel] = useState(true);

  // Poll system statuses
  const refreshAllStatuses = useCallback(async () => {
    try {
      const health = await api.getHealth();
      setIsBackendHealthy(health.status === 'healthy' || health.status === 'degraded');
    } catch (_) {
      setIsBackendHealthy(false);
    }

    try {
      const sys = await api.getSystemInfo();
      setSystemInfo(sys);
    } catch (_) {}

    try {
      const model = await api.getModelStatus();
      setModelStatus(model);
    } catch (_) {}

    try {
      const idx = await api.getIndexStatus();
      setIndexStatus(idx);
    } catch (_) {}

    try {
      const adapter = await api.getAdapterStatus();
      setAdapterStatus(adapter);
    } catch (_) {}
  }, []);

  useEffect(() => {
    refreshAllStatuses();
    const interval = setInterval(refreshAllStatuses, 10000); // 10s telemetry heartbeat
    return () => clearInterval(interval);
  }, [refreshAllStatuses]);

  const handleInspectEvidence = (ragResponse) => {
    setEvidenceData(ragResponse);
    setShowEvidencePanel(true);
  };

  return (
    <div className="min-h-screen bg-[#030712] text-slate-100 flex flex-col font-sans relative overflow-x-hidden bg-cyber-grid">
      {/* Ambient Glow Orbs */}
      <div className="fixed top-0 left-1/4 w-96 h-96 bg-cyan-500/10 rounded-full blur-[128px] pointer-events-none" />
      <div className="fixed top-1/3 right-10 w-96 h-96 bg-blue-600/10 rounded-full blur-[140px] pointer-events-none" />
      <div className="fixed bottom-10 left-10 w-80 h-80 bg-indigo-500/10 rounded-full blur-[120px] pointer-events-none" />

      {/* Top Navigation */}
      <Navbar
        activeTab={activeTab}
        setActiveTab={setActiveTab}
        isBackendHealthy={isBackendHealthy}
        systemInfo={systemInfo}
        onRefresh={refreshAllStatuses}
      />

      {/* Standby Backend HUD Alert */}
      {!isBackendHealthy && (
        <div className="bg-gradient-to-r from-amber-950/40 via-amber-900/30 to-amber-950/40 border-b border-amber-500/25 px-4 py-2 text-xs text-amber-200/90 shadow-sm backdrop-blur-md">
          <div className="max-w-7xl mx-auto flex flex-wrap items-center justify-between gap-2">
            <div className="flex items-center space-x-2">
              <span className="w-2 h-2 rounded-full bg-amber-400 animate-ping shrink-0" />
              <AlertCircle className="w-4 h-4 text-amber-400 shrink-0" />
              <span>
                Backend offline or in standby mode on <code className="bg-black/40 px-1.5 py-0.5 rounded text-amber-300 font-mono">http://127.0.0.1:8001</code>.
              </span>
            </div>
            <div className="flex items-center space-x-2 text-[11px] text-amber-300/80">
              <span>Start in terminal:</span>
              <code className="bg-black/60 px-2 py-0.5 rounded border border-amber-500/30 font-mono text-amber-200 select-all">
                uvicorn backend.app.main:app --host 127.0.0.1 --port 8001 --reload
              </code>
              <button
                onClick={refreshAllStatuses}
                className="ml-2 underline text-amber-400 hover:text-amber-200 cursor-pointer font-medium"
              >
                Reconnect
              </button>
            </div>
          </div>
        </div>
      )}

      {/* Main Container */}
      <main className="flex-1 max-w-7xl w-full mx-auto px-4 sm:px-6 lg:px-8 py-6 relative z-10">
        {activeTab === 'playground' && (
          <div className="grid grid-cols-1 lg:grid-cols-12 gap-6 items-start">
            {/* Chat & Prompting Column */}
            <div className={showEvidencePanel ? 'lg:col-span-7' : 'lg:col-span-12'}>
              <ChatInterface
                onInspectEvidence={handleInspectEvidence}
                adapterStatus={adapterStatus}
              />
            </div>

            {/* Evidence & Grounding Inspector Column */}
            {showEvidencePanel && (
              <div className="lg:col-span-5 h-[760px] sticky top-20">
                <EvidencePanel
                  evidenceData={evidenceData}
                  onClose={() => setShowEvidencePanel(false)}
                />
              </div>
            )}
          </div>
        )}

        {activeTab === 'benchmark' && <ComparisonDashboard />}

        {activeTab === 'system' && (
          <SystemTelemetry
            systemInfo={systemInfo}
            modelStatus={modelStatus}
            indexStatus={indexStatus}
            adapterStatus={adapterStatus}
            onUpdate={refreshAllStatuses}
          />
        )}
      </main>

      {/* Futuristic Clean Footer */}
      <footer className="bg-slate-950/80 backdrop-blur-md border-t border-slate-800/80 py-4 text-xs text-slate-400 relative z-10">
        <div className="max-w-7xl mx-auto px-4 flex flex-col sm:flex-row items-center justify-between gap-3">
          <div className="flex items-center space-x-2">
            <div className="w-2 h-2 rounded-full bg-cyan-400" />
            <span className="font-semibold text-slate-200">ReliQ Platform</span>
            <span className="text-slate-600">•</span>
            <span className="text-slate-400">Deterministic SLM Reliability & Verification Framework</span>
          </div>
          <div className="flex items-center space-x-3 text-[11px] text-slate-400">
            <span className="px-2 py-0.5 rounded bg-slate-900 border border-slate-800 font-mono text-cyan-400">
              SmolLM2-1.7B
            </span>
            <span>•</span>
            <span className="px-2 py-0.5 rounded bg-slate-900 border border-slate-800 font-mono text-sky-400">
              PyTorch INT8 Dynamic
            </span>
            <span>•</span>
            <span className="px-2 py-0.5 rounded bg-slate-900 border border-slate-800 font-mono text-emerald-400">
              47 IETF RFCs
            </span>
          </div>
        </div>
      </footer>
    </div>
  );
}
