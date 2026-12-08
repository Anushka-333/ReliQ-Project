"""RAG Service: Manages semantic vector indexing, FAISS retrieval, and citation-grounded answering."""

import json
import os
import pickle
import time
from pathlib import Path
from typing import List, Optional, Tuple, Dict, Any

from backend.app.core.config import settings
from backend.app.schemas.rag import RetrievedChunk, RAGQueryRequest, RAGQueryResponse
from backend.app.services.llm_service import llm_service

# Lazy imports for SentenceTransformer and FAISS
SentenceTransformer = None
faiss = None
np = None


def _ensure_rag_libraries():
    global SentenceTransformer, faiss, np
    if SentenceTransformer is None:
        from sentence_transformers import SentenceTransformer as _ST
        import faiss as _faiss
        import numpy as _np

        SentenceTransformer = _ST
        faiss = _faiss
        np = _np


class RAGService:
    """Manages document vector indexing, semantic search, and grounded QA generation."""

    def __init__(self):
        self.workspace_root = Path(__file__).resolve().parents[3]
        self.index_dir = self.workspace_root / settings.FAISS_INDEX_DIR
        self.index_file = self.index_dir / "index.faiss"
        self.meta_file = self.index_dir / "index_metadata.pkl"
        self.corpus_file = self.workspace_root / "data" / "processed" / "corpus.jsonl"

        self.embedder = None
        self.faiss_index = None
        self.chunks_metadata: List[Dict[str, Any]] = []
        self.is_indexed: bool = False

    def _ensure_embedder(self):
        """Lazy load SentenceTransformer embedding model on CPU."""
        _ensure_rag_libraries()
        if self.embedder is None:
            print(f"[RAGService] Loading embedding model '{settings.EMBEDDING_MODEL_NAME}' on CPU...")
            self.embedder = SentenceTransformer(settings.EMBEDDING_MODEL_NAME, device="cpu")
            print("[RAGService] Embedding model ready.")

    def load_index(self) -> bool:
        """Load pre-computed FAISS index and chunk metadata from disk."""
        _ensure_rag_libraries()
        if self.is_indexed:
            return True

        if self.index_file.exists() and self.meta_file.exists():
            try:
                print(f"[RAGService] Loading FAISS index from {self.index_file}...")
                self.faiss_index = faiss.read_index(str(self.index_file))
                with open(self.meta_file, "rb") as f:
                    self.chunks_metadata = pickle.load(f)
                self.is_indexed = True
                print(f"[RAGService] Loaded FAISS index with {self.faiss_index.ntotal} vectors.")
                return True
            except Exception as e:
                print(f"[RAGService] Failed to load existing index: {e}")
                self.is_indexed = False
                return False
        return False

    def build_index(self, force: bool = False) -> int:
        """Build FAISS vector index from corpus.jsonl and persist to disk."""
        _ensure_rag_libraries()
        self._ensure_embedder()

        if not force and self.load_index():
            return self.faiss_index.ntotal

        if not self.corpus_file.exists():
            raise FileNotFoundError(f"Corpus file not found at {self.corpus_file}. Run prepare_dataset.py first.")

        print(f"[RAGService] Building new FAISS index from {self.corpus_file}...")
        chunks = []
        with open(self.corpus_file, "r", encoding="utf-8") as f:
            for line in f:
                if line.strip():
                    chunks.append(json.loads(line))

        if not chunks:
            raise ValueError("Corpus file contains no valid chunks.")

        texts = [f"{c['title']}\n{c['content']}" for c in chunks]

        start_time = time.perf_counter()
        embeddings = self.embedder.encode(
            texts,
            normalize_embeddings=True,
            show_progress_bar=False,
            convert_to_numpy=True,
        )
        embed_elapsed = round(time.perf_counter() - start_time, 2)
        print(f"[RAGService] Encoded {len(texts)} chunks in {embed_elapsed}s.")

        dimension = embeddings.shape[1]
        # IndexFlatIP calculates inner product; with normalized vectors, inner product == cosine similarity
        index = faiss.IndexFlatIP(dimension)
        index.add(embeddings.astype("float32"))

        # Persist to disk
        self.index_dir.mkdir(parents=True, exist_ok=True)
        faiss.write_index(index, str(self.index_file))
        with open(self.meta_file, "wb") as f:
            pickle.dump(chunks, f)

        self.faiss_index = index
        self.chunks_metadata = chunks
        self.is_indexed = True
        print(f"[RAGService] Successfully built and saved FAISS index with {index.ntotal} vectors.")
        return index.ntotal

    def retrieve(
        self,
        query: str,
        top_k: Optional[int] = None,
        similarity_threshold: Optional[float] = None,
    ) -> Tuple[List[RetrievedChunk], float]:
        """Perform semantic search against FAISS index and return top-k matches."""
        _ensure_rag_libraries()
        self._ensure_embedder()

        if not self.is_indexed:
            loaded = self.load_index()
            if not loaded:
                self.build_index()

        k = top_k or settings.DEFAULT_TOP_K
        threshold = similarity_threshold if similarity_threshold is not None else settings.SIMILARITY_THRESHOLD

        start_time = time.perf_counter()
        query_vector = self.embedder.encode(
            [query],
            normalize_embeddings=True,
            convert_to_numpy=True,
        ).astype("float32")

        scores, indices = self.faiss_index.search(query_vector, k)
        retrieval_latency_ms = round((time.perf_counter() - start_time) * 1000, 2)

        results = []
        for score, idx in zip(scores[0], indices[0]):
            if idx == -1:
                continue
            cos_sim = float(score)
            if cos_sim >= threshold:
                c_meta = self.chunks_metadata[idx]
                results.append(
                    RetrievedChunk(
                        chunk_id=c_meta["chunk_id"],
                        title=c_meta["title"],
                        source_reference=c_meta["source_reference"],
                        source_url=c_meta.get("source_url"),
                        content=c_meta["content"],
                        similarity_score=round(cos_sim, 4),
                    )
                )

        return results, retrieval_latency_ms

    def answer_query(self, request: RAGQueryRequest) -> RAGQueryResponse:
        """End-to-end RAG workflow: Retrieve evidence, check threshold, synthesize answer."""
        retrieved_chunks, retrieval_ms = self.retrieve(
            query=request.prompt,
            top_k=request.top_k,
            similarity_threshold=request.similarity_threshold,
        )

        # 1. Handle case with insufficient evidence
        if not retrieved_chunks:
            return RAGQueryResponse(
                query=request.prompt,
                answer=(
                    "Insufficient evidence in reference documents to verify an accurate answer. "
                    "The query does not match authoritative Computer Networks protocol specifications."
                ),
                has_sufficient_evidence=False,
                retrieved_chunks=[],
                citations=[],
                model_name=llm_service.model_name,
                retrieval_latency_ms=retrieval_ms,
                generation_latency_ms=0.0,
                total_latency_ms=retrieval_ms,
            )

        # 2. Format context with transparent citation markers
        context_blocks = []
        unique_citations = set()
        for idx, chunk in enumerate(retrieved_chunks, 1):
            unique_citations.add(chunk.source_reference)
            context_blocks.append(
                f"[Source {idx}] ({chunk.source_reference} - {chunk.title}):\n{chunk.content}"
            )
        context_str = "\n\n".join(context_blocks)

        system_instruction = (
            "You are ReliQ, a rigorous and evidence-grounded AI assistant for Computer Networks. "
            "Answer the question strictly based on the provided reference excerpts below. "
            "Cite sources where relevant using [Source X] notation. "
            "Do not invent facts, protocols, or details not found in the context."
        )

        user_prompt = (
            f"Context Information from Verified Technical Specifications:\n"
            f"---------------------\n"
            f"{context_str}\n"
            f"---------------------\n\n"
            f"Question: {request.prompt}\n\n"
            f"Authoritative Answer (grounded in above context):"
        )

        # 3. Model inference
        answer, gen_ms, tokens = llm_service.generate(
            prompt=user_prompt,
            system_prompt=system_instruction,
            max_new_tokens=request.max_new_tokens,
            temperature=request.temperature,
        )
        generation_ms = gen_ms
        total_ms = round(retrieval_ms + generation_ms, 2)

        return RAGQueryResponse(
            query=request.prompt,
            answer=answer,
            has_sufficient_evidence=True,
            retrieved_chunks=retrieved_chunks,
            citations=sorted(list(unique_citations)),
            model_name=llm_service.model_name,
            retrieval_latency_ms=retrieval_ms,
            generation_latency_ms=generation_ms,
            total_latency_ms=total_ms,
        )


# Singleton RAG service instance
rag_service = RAGService()
