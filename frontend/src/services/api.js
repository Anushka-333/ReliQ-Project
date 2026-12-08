/**
 * ReliQ API Client Service
 * Communicates with FastAPI backend (/api/v1)
 */

const API_BASE = '/api/v1';

async function request(endpoint, options = {}) {
  const url = `${API_BASE}${endpoint}`;
  const defaultHeaders = {
    'Content-Type': 'application/json',
  };

  const response = await fetch(url, {
    ...options,
    headers: {
      ...defaultHeaders,
      ...options.headers,
    },
  });

  if (!response.ok) {
    let errorDetail = `HTTP ${response.status}: ${response.statusText}`;
    try {
      const errorJson = await response.json();
      if (errorJson.detail) {
        errorDetail = typeof errorJson.detail === 'string' ? errorJson.detail : JSON.stringify(errorJson.detail);
      }
    } catch (_) {
      // Keep default error text if JSON parse fails
    }
    throw new Error(errorDetail);
  }

  return response.json();
}

export const api = {
  // Health & System Telemetry
  getHealth: () => request('/health'),
  getSystemInfo: () => request('/system-info'),

  // SLM Baseline & Lifecycle
  getModelStatus: () => request('/model-status'),
  loadModel: () => request('/model-load', { method: 'POST' }),
  unloadModel: () => request('/model-unload', { method: 'POST' }),

  generateAnswer: ({ prompt, systemPrompt, maxNewTokens = 256, temperature = 0.2, topP = 0.9 }) =>
    request('/generate', {
      method: 'POST',
      body: JSON.stringify({
        prompt,
        system_prompt: systemPrompt,
        max_new_tokens: maxNewTokens,
        temperature,
        top_p: topP,
      }),
    }),

  // RAG Pipeline
  queryRAG: ({ prompt, topK = 3, similarityThreshold = 0.30, maxNewTokens = 256, temperature = 0.2 }) =>
    request('/rag/query', {
      method: 'POST',
      body: JSON.stringify({
        prompt,
        top_k: topK,
        similarity_threshold: similarityThreshold,
        max_new_tokens: maxNewTokens,
        temperature,
      }),
    }),

  getIndexStatus: () => request('/rag/index-status'),
  buildIndex: () => request('/rag/build-index', { method: 'POST' }),

  // LoRA Adapter Management
  getAdapterStatus: () => request('/adapter/status'),
  loadAdapter: (adapterPath, adapterName) =>
    request('/adapter/load', {
      method: 'POST',
      body: JSON.stringify({
        adapter_path: adapterPath,
        adapter_name: adapterName,
      }),
    }),
  unloadAdapter: () => request('/adapter/unload', { method: 'POST' }),

  // Evaluation & Benchmark
  getBenchmarkResults: () => request('/evaluation/results'),
};
