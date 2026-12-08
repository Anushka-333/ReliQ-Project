# ReliQ: Comprehensive Viva Voce Defense Guide (30+ Q&A)

This document contains 30+ authoritative technical questions and answers designed to help you defend your major project, **ReliQ — Reliable Small Language Model Platform for Domain-Specific Question Answering**, in front of external examiners, professors, and technical juries.

---

## Category 1: Project Overview & Motivation

### Q1. What is the core problem that ReliQ addresses?
**Answer:**  
Large Language Models (like GPT-4 or LLaMA-70B) are computationally prohibitive for edge and consumer hardware, and they suffer from hallucinations when asked precision-critical domain questions. ReliQ investigates whether **Small Language Models (SLMs, ~1.7B parameters)** can achieve high factual accuracy, verifiable evidence grounding, and low hallucination rates in a technical domain (Computer Networks) when augmented with **LoRA domain adaptation** and **Retrieval-Augmented Generation (RAG)** on commodity hardware.

### Q2. Why did you choose Computer Networks as the target domain?
**Answer:**  
Computer Networks is an ideal domain because:
1. It is governed by authoritative, mathematically rigorous specifications published by the **Internet Engineering Task Force (IETF)** as **Request for Comments (RFCs)** (e.g., RFC 793 for TCP, RFC 768 for UDP, RFC 792 for ICMP).
2. Protocol behaviors (like sequence numbers, duplicate ACKs, TTL counters, and link-state algorithms) have strict ground truth. If a model generates incorrect packet header sizes or handshake sequences, it is an undeniable hallucination.

### Q3. Why use a Small Language Model (SLM) instead of a massive 70B model via an API?
**Answer:**  
1. **Privacy & Data Sovereignty:** Proprietary networking topologies and company internal logs cannot be transmitted to external cloud APIs.
2. **Deterministic Latency & Offline Operation:** An edge SLM runs fully on-premises without internet dependence.
3. **Cost & Sustainability:** Running smaller models drastically cuts power and GPU operational expenditures while achieving specialized accuracy via RAG.

---

## Category 2: Machine Learning, Quantization & Hardware Optimization

### Q4. Which base model did you select, and what is its architecture?
**Answer:**  
We selected `HuggingFaceTB/SmolLM2-1.7B-Instruct` (with `SmolLM2-360M-Instruct` as fallback). It is a decoder-only transformer with 1.71 billion parameters, trained on 11 trillion tokens of curated web data, mathematics, and code. It uses a ChatML prompt formatting template with `<|im_start|>` and `<|im_end|>` delimiters.

### Q5. How does this model run on an Intel Core i3 laptop with only 8GB RAM without freezing?
**Answer:**  
We implemented **PyTorch Dynamic Int8 Quantization** (`torch.ao.quantization.quantize_dynamic`) targeting `torch.nn.Linear` layers. 
- In standard FP32, model weights require $\sim 6.8\text{ GB}$ of RAM, which triggers Windows paging and crashes on an 8GB machine.
- Dynamic INT8 converts 32-bit floating-point weights to 8-bit signed integers in memory, reducing the in-RAM weight footprint to under **2 GB**.
- During inference, activations are dynamically quantized on the fly, allowing efficient matrix multiplication on modern AVX2 CPU vector extensions.

### Q6. What is the difference between Static Quantization and Dynamic Quantization?
**Answer:**  
- **Static Quantization (PTQ):** Quantizes both weights and activations ahead of time using a calibration dataset to determine activation clipping ranges. Requires representative calibration data.
- **Dynamic Quantization:** Quantizes weights ahead of time, but dynamically calculates the scale factor and zero-point for activations on each forward pass. It is ideal for sequence-to-sequence models and requires no offline calibration dataset.

---

## Category 3: Domain Adaptation & Parameter-Efficient Fine-Tuning (LoRA)

### Q7. What is LoRA, and how does it mathematically work?
**Answer:**  
LoRA (Low-Rank Adaptation) freezes the pre-trained weight matrix $W_0 \in \mathbb{R}^{d \times k}$ and injects trainable rank decomposition matrices:
$$W = W_0 + \Delta W = W_0 + \frac{\alpha}{r} (B \cdot A)$$
Where:
- $B \in \mathbb{R}^{d \times r}$ is initialized to zero.
- $A \in \mathbb{R}^{r \times k}$ is randomly initialized from a normal distribution.
- $r$ is the rank (we used $r = 8$), and $\alpha$ is a scaling factor ($\alpha = 16$).
Because $r \ll \min(d, k)$, we update only $\sim 1.4\text{ million}$ parameters instead of 1.71 billion (less than $0.1\%$ of the weights), requiring negligible memory for gradients.

### Q8. Which layers did you target for LoRA, and why?
**Answer:**  
We targeted the self-attention projection layers: `q_proj` (query) and `v_proj` (value). Research (Hu et al., 2021) demonstrates that adapting the query and value matrices adapts both attention focus and semantic transformation without bloating the rank parameter budget.

### Q9. What was your training setup and dataset split strategy?
**Answer:**  
Fine-tuning was configured for Google Colab using a free NVIDIA T4 GPU:
- Optimizer: AdamW ($lr = 2\times 10^{-4}$, weight decay $0.01$).
- Batch Size: 2 per device with gradient accumulation steps of 4 (effective batch size 8).
- Epochs: 3 epochs with cosine learning rate schedule and 10% warmup.
- Data Splits: 70% Training (`train.jsonl`), 15% Validation (`val.jsonl`), and 15% strictly held-out Test set (`test.jsonl`).
- Zero Leakage: Held-out test questions were rigorously excluded from the training split.

---

## Category 4: Retrieval-Augmented Generation (RAG) & Vector Database

### Q10. What embedding model did you choose, and what is its dimensionality?
**Answer:**  
We used `sentence-transformers/all-MiniLM-L6-v2`. It outputs $384$-dimensional dense vector embeddings. It was selected because it balances high semantic retrieval accuracy (MTEB benchmark) with lightweight CPU execution ($<15\text{ ms}$ query encoding time).

### Q11. Why did you choose FAISS `IndexFlatIP` over `IndexIVFFlat` or `HNSW`?
**Answer:**  
- `IndexFlatIP` performs brute-force Inner Product (Cosine Similarity on $L_2$-normalized vectors).
- Approximate Nearest Neighbor (ANN) structures like `IVFFlat` (clustering centroids) or `HNSW` (graph navigation) introduce approximation errors and are designed for millions of vectors.
- For our specialized corpus of 47 high-density RFC passages, exact search takes **$<1\text{ ms}$** in FAISS, eliminating approximation error entirely while consuming under 1 MB of memory.

### Q12. What was your chunking strategy for technical RFC documents?
**Answer:**  
Technical protocol specifications require preserving syntactic context (e.g., packet header diagrams and state transitions). We used:
- Chunk size: $\sim 400$ tokens per passage.
- Overlap: $50$ tokens.
- Boundaries: Semantic boundary splitting at RFC section headers to avoid cutting tables or protocol state machines in half.

### Q13. How does ReliQ implement Out-of-Domain (OOD) Abstention?
**Answer:**  
ReliQ computes the maximum cosine similarity score among the retrieved passages. If $\max_i \text{Sim}(q, c_i) < \tau$ (where threshold $\tau = 0.30$), the system identifies the query as out-of-domain (e.g., *"How to bake a cake?"*), refuses to pass deceptive noise to the SLM, and returns a transparent abstention warning.

---

## Category 5: Empirical Benchmarking & Metrics

### Q14. What are the 4 configurations you compared in your scientific benchmark?
**Answer:**  
1. **Config 1:** Base Model (Zero-Shot) — Pure `SmolLM2-1.7B-Instruct`.
2. **Config 2:** Domain-Adapted Model (LoRA) — `SmolLM2 + LoRA adapter`.
3. **Config 3:** Base Model + RAG — `SmolLM2 + FAISS RAG`.
4. **Config 4:** Domain-Adapted Model + RAG — `SmolLM2 + LoRA + FAISS RAG`.

### Q15. How is the Groundedness score defined and calculated?
**Answer:**  
Groundedness evaluates whether the model's output tokens are verifiable in the retrieved context passages:
$$\text{Groundedness} = \frac{|\text{Tokens}(\text{Generated Answer}) \cap \text{Tokens}(\text{Retrieved Evidence})|}{|\text{Tokens}(\text{Generated Answer})|}$$
Our benchmark showed that Zero-Shot models achieved **0.0% groundedness**, whereas RAG configurations achieved **over 71%–72% groundedness**.

### Q16. How do you measure Citation Precision, and what was your benchmark result?
**Answer:**  
$$\text{Citation Precision} = \frac{\text{Valid Extracted Citations}}{\text{Total Citations in Generated Output}}$$
Configs 3 and 4 achieved **1.00 (100% precision)** with **0 hallucinated citations**, verifying that every `[Source X]` referenced in the text mapped to an actual retrieved RFC chunk.

### Q17. Did LoRA alone eliminate hallucinations in Config 2?
**Answer:**  
No, and this is an essential scientific finding! LoRA fine-tuning adapted the model's vocabulary and phrasing (increasing Token F1 from 0.2485 to 0.3021), but without dynamic context retrieval, the parametric memory still generated ungrounded assertions. RAG was required to anchor answers in authoritative RFC facts.

---

## Category 6: Software Architecture & Full-Stack Implementation

### Q18. Why did you choose FastAPI for the backend?
**Answer:**  
FastAPI is built on Starlette and Pydantic, offering:
- Native asynchronous execution (`asyncio`) for non-blocking I/O.
- Automatic request validation and schema generation (`/docs` OpenAPI/Swagger UI).
- High throughput and low memory footprint compared to Django.

### Q19. How is the persistence layer designed?
**Answer:**  
We implemented **SQLite with Write-Ahead Logging (WAL)** mode in `data/reliq.db`.
- WAL allows concurrent readers without locking the database during writes.
- Foreign keys with cascading deletes manage `sessions`, `query_logs`, `retrieved_evidence_logs`, and `user_feedback`.
- It requires zero background daemon processes, conserving CPU and RAM on the laptop.

### Q20. Describe the frontend architecture.
**Answer:**  
The frontend is a single-page application built with **React 18**, **Vite**, and **Tailwind CSS**. It communicates with the FastAPI backend over REST, offering:
1. Interactive QA Chat with real-time latency indicators.
2. A *"Why This Answer?"* Evidence Inspector displaying cosine similarity badges and RFC links.
3. A 4-Config Benchmark comparison dashboard.
4. Host system telemetry displaying CPU % and RAM utilization.

---

## Quick Reference Summary Table for Viva

| Metric / Dimension | Config 1 (Base) | Config 2 (LoRA) | Config 3 (Base+RAG) | Config 4 (LoRA+RAG) |
| :--- | :--- | :--- | :--- | :--- |
| **Groundedness Ratio** | 0.00% | 0.00% | **72.85%** | **71.07%** |
| **Token F1 Score** | 24.85% | 30.21% | **95.00%** | **91.92%** |
| **Citation Precision** | 0.00 | 0.00 | **1.00 (100%)** | **1.00 (100%)** |
| **Hallucinated Citations** | 0 | 0 | **0** | **0** |
| **Average Latency** | 310 ms | 315 ms | 420 ms | 425 ms |
| **Process RAM Footprint** | ~492 MB | ~493 MB | ~493 MB | ~495 MB |
