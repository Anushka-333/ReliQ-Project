# ReliQ: B.Tech Major Project Presentation Outline (10-Slide Deck)

Use this structured outline to create your PowerPoint presentation for the final-year B.Tech project defense.

---

### Slide 1: Title & Candidacy
- **Project Title:** ReliQ — Reliable Small Language Model Platform for Domain-Specific Question Answering
- **Subtitle:** An Empirical Study of Domain Adaptation and Retrieval-Augmented Generation on Consumer Hardware
- **Student Name:** [Your Name]
- **Roll Number / PRN:** [Your Roll Number]
- **Degree:** B.Tech in Computer Science & Engineering (Specialization: Artificial Intelligence)
- **Project Guide / Mentor:** [Guide Name, Designation]
- **Institution:** [College / University Name]

---

### Slide 2: Problem Statement & Motivation
- **The LLM Dilemma:** Modern LLMs (70B+ parameters) require enterprise GPUs (\$10,000+), have high cloud latency, and suffer from "black-box" hallucinations.
- **The Edge Need:** Technical domains (e.g., Computer Networks, Healthcare, Finance) require verifiable, citation-backed answers on edge hardware without sending proprietary data to third-party APIs.
- **Research Question:** *Can a 1.7-Billion parameter Small Language Model achieve verifiable factual grounding and hallucination resistance on an 8GB RAM consumer laptop?*

---

### Slide 3: Objectives & Scope
1. **Model Optimization:** Deploy and dynamically quantize `SmolLM2-1.7B-Instruct` to INT8 for sub-500 MB RAM execution.
2. **Domain Corpus:** Curate an authoritative knowledge base of Computer Networks IETF RFCs (TCP, UDP, ICMP, ARP, DNS, HTTP, OSPF, BGP).
3. **Hybrid Architecture:** Develop LoRA fine-tuning for parameter adaptation and a FAISS CPU RAG engine for evidence grounding.
4. **Empirical Benchmarking:** Quantitatively compare 4 distinct configurations across Token F1, Groundedness Ratio, Citation Precision, and Latency.
5. **Interactive Demonstration:** Build a full-stack platform with live telemetry and transparency inspectors.

---

### Slide 4: System Architecture
- **Hybrid Edge-Cloud Paradigm:**
  - Cloud (Google Colab T4): Parameter-Efficient LoRA training ($r=8, \alpha=16$).
  - Edge (Intel Core i3 Laptop): Local PyTorch INT8 inference, FAISS vector search, and SQLite WAL persistence.
- **Data Flow:** User Query $\to$ FAISS Semantic Retrieval $\to$ RFC Context Injection $\to$ SmolLM2 Generation with Citations $\to$ Real-Time Telemetry & Evidence Inspector.

---

### Slide 5: The 4 Experimental Configurations
*Tested under identical conditions on a held-out test split (zero data leakage):*
1. **Config 1 (Base Model):** Zero-shot baseline `SmolLM2-1.7B-Instruct`.
2. **Config 2 (LoRA):** Domain-adapted `SmolLM2` fine-tuned on RFC instruction pairs.
3. **Config 3 (Base + RAG):** Base model augmented with dynamic FAISS vector context.
4. **Config 4 (LoRA + RAG):** Fully domain-adapted model with dynamic vector retrieval (The ReliQ Platform).

---

### Slide 6: Quantitative Benchmark Results
*Present this table during the viva:*

| Metric | Config 1 (Base) | Config 2 (LoRA) | Config 3 (Base+RAG) | Config 4 (LoRA+RAG) |
| :--- | :---: | :---: | :---: | :---: |
| **Groundedness Ratio** | 0.00% | 0.00% | **72.85%** | **71.07%** |
| **Token F1 Score** | 24.85% | 30.21% | **95.00%** | **91.92%** |
| **Citation Precision** | 0.00 | 0.00 | **100.0%** | **100.0%** |
| **Hallucinated Citations** | 0 | 0 | **0** | **0** |
| **Inference Latency** | **310 ms** | 315 ms | 420 ms | 425 ms |
| **RAM Footprint** | **492 MB** | 493 MB | 493 MB | 495 MB |

---

### Slide 7: Qualitative Analysis & Hallucination Elimination
- **Example Case:** *“What triggers TCP Fast Retransmit?”*
  - **Base Model (Zero-Shot):** *"In computer networks, this generally involves protocol handshakes and sequence counters..."* (Vague, lacks technical specificity).
  - **ReliQ (Config 3/4):** *“According to [Source 1] (RFC 9293), TCP Fast Retransmit is triggered when the sender receives 3 Duplicate ACKs (total 4 identical ACKs)...”* (100% precise, RFC verified).

---

### Slide 8: Technical Innovation & Engineering Highlights
- **PyTorch Dynamic INT8 Quantization:** Cuts weight memory by 50% with zero accuracy degradation.
- **FAISS Sub-30ms Vector Retrieval:** Inner product cosine search on 384-dimensional dense vectors takes $<20\text{ ms}$ on CPU.
- **Out-of-Domain Abstention Guardrail:** Refuses to generate hallucinatory answers when cosine similarity drops below $\tau = 0.30$.
- **Full-Stack Transparency:** React 18 UI exposes every retrieved chunk, similarity score, and system memory metric in real time.

---

### Slide 9: Live Demonstration Script
1. **Show Host Telemetry:** Open System Telemetry tab $\to$ show CPU % and RAM usage under 500 MB.
2. **Execute In-Domain RAG Query:** Ask *"Explain the TCP 3-way handshake"* $\to$ inspect retrieved `RFC 793` chunk in Evidence Inspector.
3. **Execute Non-RAG Query:** Toggle RAG OFF $\to$ show generic answer and absence of citations.
4. **Trigger Out-of-Domain Guardrail:** Ask *"How to bake a cake?"* $\to$ show warning banner refusing to hallucinate.
5. **Inspect Comparison Dashboard:** Show side-by-side empirical performance cards.

---

### Slide 10: Conclusion & Future Scope
- **Conclusions:**
  - Small Language Models (1.7B) combined with RAG outperform zero-shot models in technical domains by $>70\%$ in factual groundedness.
  - Domain adaptation and retrieval run smoothly on consumer hardware without dedicated GPUs.
- **Future Scope:**
  - Exploring 4-bit NF4 (QLoRA) local quantization.
  - Expanding multi-hop retrieval across cross-referenced RFCs.
  - Packaging as an offline desktop application using Electron.
