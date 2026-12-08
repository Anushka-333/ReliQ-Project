import React, { useState, useRef, useEffect } from 'react';
import {
  Send,
  Sparkles,
  Bot,
  User,
  Shield,
  Layers,
  Sliders,
  Trash2,
  Clock,
  CheckCircle2,
  AlertCircle,
  HelpCircle,
  ChevronDown,
  BookOpen,
  Terminal,
  Zap,
  Network,
  Cpu,
  ArrowRight,
} from 'lucide-react';
import { api } from '../services/api';

const PROTOCOL_CARDS = [
  {
    title: 'TCP Handshake',
    rfc: 'RFC 9293 / 793',
    query: 'Explain the TCP 3-way handshake mechanism and sequence number synchronization.',
    tag: 'Transport',
    color: 'from-cyan-500/20 to-blue-500/10 border-cyan-500/30 text-cyan-300',
  },
  {
    title: 'DNS Transport',
    rfc: 'RFC 1035 / 768',
    query: 'Why is UDP preferred over TCP for DNS queries?',
    tag: 'Application',
    color: 'from-blue-500/20 to-indigo-500/10 border-blue-500/30 text-blue-300',
  },
  {
    title: 'Traceroute TTL',
    rfc: 'RFC 792 (ICMP)',
    query: 'How does the traceroute tool utilize ICMP Time Exceeded messages to map network paths?',
    tag: 'Network',
    color: 'from-emerald-500/20 to-teal-500/10 border-emerald-500/30 text-emerald-300',
  },
  {
    title: 'OSPF vs BGP',
    rfc: 'RFC 2328 / 4271',
    query: 'Compare OSPF link-state routing vs BGP path-vector routing protocols.',
    tag: 'Routing',
    color: 'from-purple-500/20 to-pink-500/10 border-purple-500/30 text-purple-300',
  },
];

export default function ChatInterface({ onInspectEvidence, adapterStatus }) {
  // Query configuration states
  const [useRAG, setUseRAG] = useState(true);
  const [topK, setTopK] = useState(3);
  const [temperature, setTemperature] = useState(0.2);
  const [showConfig, setShowConfig] = useState(false);

  // Messaging states
  const [messages, setMessages] = useState([]);
  const [inputText, setInputText] = useState('');
  const [isLoading, setIsLoading] = useState(false);
  const [errorMsg, setErrorMsg] = useState(null);

  const messagesEndRef = useRef(null);
  const inputRef = useRef(null);

  const scrollToBottom = () => {
    messagesEndRef.current?.scrollIntoView({ behavior: 'smooth' });
  };

  useEffect(() => {
    scrollToBottom();
  }, [messages, isLoading]);

  const handleSend = async (queryText = inputText) => {
    const query = queryText.trim();
    if (!query || isLoading) return;

    setErrorMsg(null);
    setInputText('');

    const userMessageId = `user-${Date.now()}`;
    const assistantMessageId = `asst-${Date.now()}`;

    // Append user message
    setMessages((prev) => [
      ...prev,
      {
        id: userMessageId,
        role: 'user',
        content: query,
        timestamp: new Date().toLocaleTimeString([], { hour: '2-digit', minute: '2-digit' }),
      },
    ]);

    setIsLoading(true);

    try {
      if (useRAG) {
        // Execute RAG endpoint
        const response = await api.queryRAG({
          prompt: query,
          topK,
          temperature,
        });

        const newAsstMsg = {
          id: assistantMessageId,
          role: 'assistant',
          content: response.answer,
          timestamp: new Date().toLocaleTimeString([], { hour: '2-digit', minute: '2-digit' }),
          mode: 'rag',
          modelName: response.model_name,
          retrievalLatency: response.retrieval_latency_ms,
          generationLatency: response.generation_latency_ms,
          totalLatency: response.total_latency_ms,
          citations: response.citations,
          hasSufficientEvidence: response.has_sufficient_evidence,
          evidenceData: response,
        };

        setMessages((prev) => [...prev, newAsstMsg]);

        // Auto inspect evidence in panel
        if (onInspectEvidence) {
          onInspectEvidence(response);
        }
      } else {
        // Execute pure SLM baseline generation
        const response = await api.generateAnswer({
          prompt: query,
          temperature,
        });

        const newAsstMsg = {
          id: assistantMessageId,
          role: 'assistant',
          content: response.answer,
          timestamp: new Date().toLocaleTimeString([], { hour: '2-digit', minute: '2-digit' }),
          mode: 'direct',
          modelName: response.model_name,
          generationLatency: response.latency_ms,
          totalLatency: response.latency_ms,
          tokensGenerated: response.tokens_generated,
        };

        setMessages((prev) => [...prev, newAsstMsg]);
      }
    } catch (err) {
      setErrorMsg(err.message || 'Failed to generate response. Check if backend is running.');
      setMessages((prev) => [
        ...prev,
        {
          id: `err-${Date.now()}`,
          role: 'system',
          content: `⚠️ Inference error: ${err.message}`,
          timestamp: new Date().toLocaleTimeString([], { hour: '2-digit', minute: '2-digit' }),
          mode: 'error',
        },
      ]);
    } finally {
      setIsLoading(false);
      setTimeout(() => inputRef.current?.focus(), 100);
    }
  };

  const handleKeyDown = (e) => {
    if (e.key === 'Enter' && !e.shiftKey) {
      e.preventDefault();
      handleSend();
    }
  };

  const handleClear = () => {
    setMessages([]);
  };

  return (
    <div className="flex flex-col h-[760px] cyber-panel rounded-2xl overflow-hidden shadow-2xl relative">
      {/* Top Configuration Toolbar */}
      <div className="px-5 py-3.5 bg-slate-950/80 border-b border-cyan-500/15 flex flex-wrap items-center justify-between gap-3">
        <div className="flex items-center space-x-2.5">
          {/* RAG Mode Toggle with Glow */}
          <button
            onClick={() => setUseRAG(!useRAG)}
            className={`flex items-center space-x-2 px-3.5 py-1.5 rounded-xl text-xs font-semibold border transition-all cursor-pointer ${
              useRAG
                ? 'bg-gradient-to-r from-emerald-500/20 to-teal-500/15 text-emerald-300 border-emerald-500/40 shadow-sm shadow-emerald-500/10'
                : 'bg-slate-900/80 text-slate-400 border-slate-800 hover:text-slate-200'
            }`}
          >
            <Shield className={`w-3.5 h-3.5 ${useRAG ? 'text-emerald-400' : 'text-slate-500'}`} />
            <span>RFC Grounding: {useRAG ? 'ACTIVE' : 'BYPASS'}</span>
          </button>

          {/* Model Spec Badge */}
          <div className="hidden sm:flex items-center space-x-1 px-2.5 py-1.5 rounded-xl text-xs font-mono bg-slate-900/90 text-slate-300 border border-slate-800">
            <Cpu className="w-3.5 h-3.5 text-cyan-400" />
            <span>{adapterStatus?.is_adapter_active ? 'SmolLM2 + LoRA' : 'SmolLM2-1.7B (INT8)'}</span>
          </div>
        </div>

        <div className="flex items-center space-x-2">
          {/* Tuning Dropdown Toggle */}
          <button
            onClick={() => setShowConfig(!showConfig)}
            className={`flex items-center space-x-1.5 px-3 py-1.5 rounded-xl text-xs border transition-all cursor-pointer ${
              showConfig
                ? 'bg-cyan-500/15 text-cyan-300 border-cyan-500/40'
                : 'bg-slate-900/80 text-slate-400 border-slate-800 hover:text-slate-200'
            }`}
          >
            <Sliders className="w-3.5 h-3.5" />
            <span>Inference Config</span>
            <ChevronDown className={`w-3 h-3 transition-transform ${showConfig ? 'rotate-180' : ''}`} />
          </button>

          {/* Clear Messages */}
          {messages.length > 0 && (
            <button
              onClick={handleClear}
              title="Clear Session"
              className="p-1.5 rounded-xl text-slate-400 hover:text-rose-400 hover:bg-slate-900 border border-transparent hover:border-slate-800 transition-colors cursor-pointer"
            >
              <Trash2 className="w-4 h-4" />
            </button>
          )}
        </div>
      </div>

      {/* Expandable Parameters Drawer */}
      {showConfig && (
        <div className="px-5 py-3.5 bg-slate-950/95 border-b border-cyan-500/15 grid grid-cols-1 sm:grid-cols-2 gap-4 text-xs animate-in fade-in duration-150">
          <div>
            <div className="flex justify-between text-slate-400 mb-1">
              <span>Top-$k$ Evidence Passages:</span>
              <span className="font-mono text-cyan-400 font-semibold">{topK} Chunks</span>
            </div>
            <input
              type="range"
              min="1"
              max="5"
              step="1"
              value={topK}
              onChange={(e) => setTopK(Number(e.target.value))}
              className="w-full accent-cyan-500 cursor-pointer"
            />
          </div>
          <div>
            <div className="flex justify-between text-slate-400 mb-1">
              <span>Temperature (Factual Determinism):</span>
              <span className="font-mono text-cyan-400 font-semibold">{temperature}</span>
            </div>
            <input
              type="range"
              min="0.0"
              max="1.0"
              step="0.05"
              value={temperature}
              onChange={(e) => setTemperature(Number(e.target.value))}
              className="w-full accent-cyan-500 cursor-pointer"
            />
          </div>
        </div>
      )}

      {/* Messages Scroll Area */}
      <div className="flex-1 overflow-y-auto p-5 space-y-4">
        {messages.length === 0 ? (
          /* High-Tech Welcome Hero Card */
          <div className="max-w-xl mx-auto py-6 space-y-6 text-center animate-in fade-in duration-300">
            <div className="relative inline-block">
              <div className="w-16 h-16 rounded-2xl bg-gradient-to-tr from-cyan-500/20 via-sky-500/10 to-indigo-500/20 border border-cyan-500/30 flex items-center justify-center mx-auto shadow-lg shadow-cyan-500/10">
                <Network className="w-8 h-8 text-cyan-400 animate-pulse" />
              </div>
            </div>

            <div>
              <h2 className="text-lg font-bold text-white tracking-tight mb-1">
                ReliQ Protocol Intelligence Terminal
              </h2>
              <p className="text-xs text-slate-400 max-w-md mx-auto leading-relaxed">
                Query authoritative IETF standards. Answers are mathematically cross-referenced in FAISS vector space to eliminate hallucinations.
              </p>
            </div>

            {/* Pipeline visual diagram */}
            <div className="p-3 rounded-xl bg-slate-900/60 border border-slate-800 text-[11px] flex items-center justify-center space-x-2 text-slate-400">
              <span className="text-cyan-400 font-mono">User Query</span>
              <span>→</span>
              <span className="text-sky-300 font-mono">FAISS MiniLM-L6</span>
              <span>→</span>
              <span className="text-emerald-400 font-mono">RFC Grounding</span>
              <span>→</span>
              <span className="text-indigo-300 font-mono">SmolLM2 INT8</span>
            </div>

            {/* Protocol Quick-Action Launchers */}
            <div className="grid grid-cols-1 sm:grid-cols-2 gap-3 text-left">
              {PROTOCOL_CARDS.map((card, idx) => (
                <button
                  key={idx}
                  onClick={() => handleSend(card.query)}
                  className={`p-3 rounded-xl border bg-gradient-to-br ${card.color} hover:border-cyan-400/60 transition-all cursor-pointer group text-left`}
                >
                  <div className="flex items-center justify-between mb-1">
                    <span className="text-[10px] font-mono font-semibold px-2 py-0.5 rounded-full bg-slate-950/80 border border-white/10">
                      {card.rfc}
                    </span>
                    <span className="text-[10px] text-slate-400 group-hover:text-white transition-colors">
                      {card.tag}
                    </span>
                  </div>
                  <h4 className="text-xs font-semibold text-white mb-1 group-hover:text-cyan-300 transition-colors">
                    {card.title}
                  </h4>
                  <p className="text-[11px] text-slate-300 line-clamp-2 leading-relaxed">
                    {card.query}
                  </p>
                </button>
              ))}
            </div>
          </div>
        ) : (
          messages.map((msg) => {
            const isUser = msg.role === 'user';
            const isError = msg.mode === 'error';

            if (isError) {
              return (
                <div
                  key={msg.id}
                  className="max-w-2xl mx-auto p-3.5 rounded-xl bg-rose-950/40 border border-rose-500/40 text-xs text-rose-300 flex items-center space-x-2"
                >
                  <AlertCircle className="w-4 h-4 text-rose-400 shrink-0" />
                  <span>{msg.content}</span>
                </div>
              );
            }

            return (
              <div
                key={msg.id}
                className={`flex items-start gap-3 ${isUser ? 'flex-row-reverse' : 'flex-row'}`}
              >
                {/* Avatar Icon */}
                <div
                  className={`w-8 h-8 rounded-xl flex items-center justify-center shrink-0 text-xs font-semibold shadow-md ${
                    isUser
                      ? 'bg-gradient-to-tr from-cyan-600 to-blue-600 text-white shadow-cyan-500/20'
                      : 'bg-slate-900 border border-cyan-500/30 text-cyan-400 shadow-cyan-500/10'
                  }`}
                >
                  {isUser ? <User className="w-4 h-4" /> : <Network className="w-4 h-4" />}
                </div>

                {/* Message Bubble */}
                <div
                  className={`max-w-[85%] rounded-2xl p-4 text-xs sm:text-sm leading-relaxed ${
                    isUser
                      ? 'bg-gradient-to-r from-cyan-600 to-blue-600 text-white rounded-tr-none shadow-lg shadow-cyan-900/20'
                      : 'bg-slate-900/90 border border-slate-800 text-slate-100 rounded-tl-none shadow-xl'
                  }`}
                >
                  {/* Assistant Meta details */}
                  {!isUser && (
                    <div className="flex flex-wrap items-center gap-2 mb-2 pb-2.5 border-b border-slate-800 text-[11px] text-slate-400">
                      <span
                        className={`px-2 py-0.5 rounded-full font-mono text-[10px] font-semibold border ${
                          msg.mode === 'rag'
                            ? 'bg-emerald-950/80 text-emerald-300 border-emerald-500/40'
                            : 'bg-amber-950/80 text-amber-300 border-amber-500/40'
                        }`}
                      >
                        {msg.mode === 'rag' ? '✓ RFC Grounded' : '⚠ Pure SLM (No Context)'}
                      </span>

                      {msg.totalLatency && (
                        <span className="flex items-center space-x-1 text-slate-400 font-mono text-[11px]">
                          <Clock className="w-3 h-3 text-cyan-400" />
                          <span>{msg.totalLatency.toFixed(0)}ms</span>
                        </span>
                      )}

                      {msg.evidenceData && onInspectEvidence && (
                        <button
                          onClick={() => onInspectEvidence(msg.evidenceData)}
                          className="ml-auto text-cyan-400 hover:text-cyan-200 underline font-medium flex items-center space-x-1 cursor-pointer transition-colors"
                        >
                          <Layers className="w-3 h-3" />
                          <span>Inspect Evidence Radar</span>
                        </button>
                      )}
                    </div>
                  )}

                  {/* Message Content */}
                  <div className="whitespace-pre-wrap font-sans text-slate-200">{msg.content}</div>

                  {/* Citations list if present */}
                  {!isUser && msg.citations && msg.citations.length > 0 && (
                    <div className="mt-3 pt-2 border-t border-slate-800/80 flex flex-wrap items-center gap-1.5 text-[10px]">
                      <span className="text-slate-400">RFC Sources:</span>
                      {msg.citations.map((c, i) => (
                        <span
                          key={i}
                          className="px-2 py-0.5 rounded-md bg-cyan-950/60 text-cyan-300 border border-cyan-500/30 font-mono"
                        >
                          {c}
                        </span>
                      ))}
                    </div>
                  )}

                  {/* Timestamp */}
                  <div
                    className={`mt-2 text-[10px] ${
                      isUser ? 'text-cyan-200 text-right' : 'text-slate-400'
                    }`}
                  >
                    {msg.timestamp}
                  </div>
                </div>
              </div>
            );
          })
        )}

        {/* Loading Indicator */}
        {isLoading && (
          <div className="flex items-start gap-3">
            <div className="w-8 h-8 rounded-xl bg-slate-900 border border-cyan-500/30 flex items-center justify-center text-cyan-400">
              <Network className="w-4 h-4 animate-spin" />
            </div>
            <div className="p-4 rounded-2xl bg-slate-900/90 border border-cyan-500/20 rounded-tl-none text-xs text-slate-300 flex items-center space-x-2.5 shadow-xl">
              <span className="w-2 h-2 rounded-full bg-cyan-400 animate-ping" />
              <span>
                {useRAG
                  ? 'Searching FAISS vector index & verifying RFC grounding...'
                  : 'Synthesizing response from SmolLM2 weights...'}
              </span>
            </div>
          </div>
        )}

        <div ref={messagesEndRef} />
      </div>

      {/* Input Bar Console */}
      <div className="p-4 bg-slate-950/90 border-t border-cyan-500/15">
        <div className="flex items-center space-x-2">
          <div className="flex-1 relative">
            <input
              ref={inputRef}
              type="text"
              value={inputText}
              onChange={(e) => setInputText(e.target.value)}
              onKeyDown={handleKeyDown}
              disabled={isLoading}
              placeholder={
                useRAG
                  ? 'Ask any networking question (e.g. "What is TCP Fast Retransmit and 3 duplicate ACKs?")...'
                  : 'Testing ungrounded baseline SLM (RAG is off)...'
              }
              className="w-full px-4 py-3 rounded-xl bg-slate-900 border border-slate-800 text-slate-100 placeholder-slate-500 text-xs sm:text-sm focus:outline-none focus:border-cyan-500 focus:ring-1 focus:ring-cyan-500 transition-all disabled:opacity-50"
            />
          </div>
          <button
            onClick={() => handleSend()}
            disabled={isLoading || !inputText.trim()}
            className="px-5 py-3 rounded-xl bg-gradient-to-r from-cyan-500 via-sky-500 to-blue-600 hover:from-cyan-400 hover:to-blue-500 text-white font-semibold text-xs sm:text-sm flex items-center space-x-2 shadow-lg shadow-cyan-500/25 transition-all disabled:opacity-40 disabled:cursor-not-allowed cursor-pointer"
          >
            <span>Send</span>
            <Send className="w-4 h-4" />
          </button>
        </div>
      </div>
    </div>
  );
}
