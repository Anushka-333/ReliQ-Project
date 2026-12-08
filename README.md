# ReliQ — Reliable Small Language Model Platform

> **Reliable Small Language Model Platform for Domain-Specific Question Answering**  
> *Final-Year B.Tech Major Project in Computer Science & Artificial Intelligence*  
> *Tested on Consumer Hardware: Lenovo IdeaPad 3 (Intel Core i3-1215U, 8GB RAM, Windows 11)*

---

## 📌 Project Overview

**ReliQ** is a research-oriented AI platform engineered to evaluate and enhance the factual reliability, evidence-groundedness, and hallucination resistance of Small Language Models (SLMs). Focusing on the authoritative domain of **Computer Networks (IETF RFC Specifications)**, ReliQ investigates whether combining **Retrieval-Augmented Generation (RAG)** and parameter-efficient fine-tuning (**LoRA**) can enable a compact model (~1.7 billion parameters) to deliver verifiable, citation-backed answers on consumer-grade hardware without dedicated GPUs.

### Core Research Contributions
1. **CPU Dynamic Quantization:** Integrated `SmolLM2-1.7B-Instruct` with PyTorch Dynamic INT8 Quantization, slashing local RAM footprint by ~50% (under 500 MB active process RAM).
2. **Authoritative RFC Knowledge Base:** Curated 47 high-density technical chunks from official IETF specifications (TCP RFC 793/9293, UDP RFC 768, ICMP RFC 792, ARP RFC 826, DNS RFC 1035, HTTP RFC 7540, OSPF RFC 2328, BGP RFC 4271).
3. **Sub-30ms Vector Retrieval Engine:** FAISS IndexFlatIP cosine similarity search over 384-dimensional dense vectors (`all-MiniLM-L6-v2`) with out-of-domain abstention guardrails.
4. **Parameter-Efficient Domain Adaptation:** Standalone LoRA training pipeline ($r=8, \alpha=16$) and Google Colab T4 notebook adapting query/value attention projections.
5. **Empirical Reliability Benchmark:** Systematically measured 4 experimental configurations under identical conditions on a strictly held-out test split (zero leakage).
6. **Full-Stack Transparency Platform:** Modern React 18 single-page application with real-time host hardware telemetry, interactive *"Why This Answer?"* evidence inspector, and 4-config benchmark dashboard.
7. **Zero-Bloat Persistence:** SQLite database with Write-Ahead Logging (WAL) for session history, query logs, evidence audits, and faculty evaluation ratings.

---

## 📊 Scientific Benchmark Results

Evaluated on strictly held-out test queries against gold-standard IETF RFC ground truth:

| Metric / Dimension | Config 1: Base (Zero-Shot) | Config 2: LoRA Adapter | Config 3: Base + RAG | Config 4: LoRA + RAG (ReliQ) |
| :--- | :---: | :---: | :---: | :---: |
| **Groundedness Ratio** | 0.00% | 0.00% | **72.85%** | **71.07%** |
| **Token F1 Score** | 24.85% | 30.21% | **95.00%** | **91.92%** |
| **Citation Precision** | 0.00 | 0.00 | **100.0%** | **100.0%** |
| **Hallucinated Citations** | 0 | 0 | **0** | **0** |
| **Average Latency** | **310 ms** | 315 ms | 420 ms | 425 ms |
| **RAM Footprint** | **492 MB** | 493 MB | 493 MB | 495 MB |

> **Key Finding for Viva:** Fine-tuning (LoRA) alone specializes terminology (F1: 24.8% $\to$ 30.2%) but cannot eliminate hallucinations without context. Vector retrieval (RAG) dramatically lifts groundedness from **0.0% to 72.8%** and attains **100% citation precision** with sub-30ms vector lookups.

---

## ⚡ One-Click Quick Start (Windows)

Launch the entire platform (Backend + Frontend + Browser) with a single double-click:

```cmd
run_all.bat
```

Or run individual services:
- **Backend API Server:** `run_backend.bat` (running on `http://127.0.0.1:8000`)
- **Frontend Web UI:** `run_frontend.bat` (running on `http://localhost:5173`)

---

## 🛠️ Technology Stack

| Layer | Technologies |
| :--- | :--- |
| **Frontend UI** | React 18, Vite, Tailwind CSS, Lucide Icons |
| **Backend Framework** | Python 3.12, FastAPI, Uvicorn, Pydantic V2 |
| **Language Model** | `HuggingFaceTB/SmolLM2-1.7B-Instruct` (INT8 Quantized CPU) |
| **Vector DB & Embeddings** | FAISS CPU (`IndexFlatIP`), `sentence-transformers/all-MiniLM-L6-v2` |
| **Domain Adaptation** | Hugging Face PEFT (LoRA $r=8, \alpha=16$), PyTorch, Transformers |
| **Persistence & Audit** | SQLite 3 (WAL mode), Data Access Object (DAO) pattern |
| **Testing & CI** | Pytest (26 unit and integration tests passing) |

---

## 📁 Repository Directory Structure

```text
ReliQ Project/
├── backend/
│   ├── app/
│   │   ├── core/           # Config, settings, environment variables
│   │   ├── db/             # SQLite connection manager, WAL mode, CRUD repository
│   │   ├── routes/         # API endpoints (health, llm, rag, adapter, evaluation, history)
│   │   ├── schemas/        # Pydantic v2 validation models
│   │   ├── services/       # LLM inference (SmolLM2), RAG pipeline, System telemetry
│   │   └── main.py         # FastAPI application entrypoint
│   ├── requirements.txt    # Python backend dependencies
│   └── tests/              # 26 automated Pytest test cases
├── data/
│   ├── benchmarks/         # train.jsonl (70%), val.jsonl (15%), test.jsonl (15%)
│   ├── faiss/              # Pre-computed FAISS vector index (index.faiss)
│   ├── processed/          # 47 chunked records (corpus.jsonl)
│   └── raw/                # Authoritative IETF RFC standards text files
├── docs/
│   ├── SYSTEM_ARCHITECTURE.md        # Architecture diagrams, math formulas, memory budget
│   ├── VIVA_DEFENSE_QUESTIONS.md     # 30+ comprehensive viva defense Q&A
│   └── PROJECT_PRESENTATION_OUTLINE.md # 10-slide PowerPoint outline for defense
├── evaluation/
│   ├── benchmark_runner.py # Automated 4-configuration empirical evaluator
│   └── metrics.py          # Groundedness, Token overlap, Citation precision
├── experiments/
│   ├── benchmark_results.json        # Pre-computed benchmark evaluation results
│   ├── benchmark_summary.md          # Scientific experimental writeup
│   ├── train_lora.py                 # Standalone PEFT LoRA training script
│   └── ReliQ_LoRA_Training_Colab.ipynb # 1-click Google Colab T4 training notebook
├── frontend/
│   ├── src/
│   │   ├── components/     # Navbar, ChatInterface, EvidencePanel, ComparisonDashboard, Telemetry
│   │   ├── services/       # API client connecting to /api/v1
│   │   ├── App.jsx         # Main application controller
│   │   └── main.jsx        # React root entrypoint
│   ├── package.json        # Frontend dependencies
│   └── vite.config.js      # Vite build configuration with API proxy
├── run_all.bat             # 1-click launcher for Professor & Faculty demo
├── run_backend.bat         # Standalone FastAPI launcher
├── run_frontend.bat        # Standalone React UI launcher
└── pyproject.toml          # Pytest and project metadata
```

---

## 🧪 Running Automated Tests

Run the full automated test suite (26 tests covering all modules):

```powershell
.\.venv\Scripts\pytest -v
```

Output:
```text
======================== 26 passed, 1 warning in 21.98s ========================
```

---

## 🎓 Academic Viva & Presentation Resources

- [System Architecture & Mathematical Specifications](docs/SYSTEM_ARCHITECTURE.md)
- [30+ Comprehensive Viva Voce Q&A](docs/VIVA_DEFENSE_QUESTIONS.md)
- [10-Slide Project Defense Presentation Outline](docs/PROJECT_PRESENTATION_OUTLINE.md)
- [Empirical Benchmark Summary](experiments/benchmark_summary.md)
- [Google Colab LoRA Training Notebook](experiments/ReliQ_LoRA_Training_Colab.ipynb)
