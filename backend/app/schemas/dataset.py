"""Pydantic schemas for Knowledge Base corpus chunks and benchmark QA pairs."""

from typing import List, Optional
from pydantic import BaseModel, Field


class CorpusChunk(BaseModel):
    """Represents a chunk of domain knowledge in the RAG corpus."""

    chunk_id: str = Field(..., description="Unique identifier for the chunk, e.g. 'rfc9293_tcp_c001'")
    doc_id: str = Field(..., description="Parent document identifier, e.g. 'rfc9293_tcp'")
    title: str = Field(..., description="Human-readable title or section name")
    source_reference: str = Field(..., description="Authoritative citation (e.g. 'RFC 9293 Section 3.4')")
    source_url: Optional[str] = Field(None, description="Official specification URL")
    content: str = Field(..., min_length=20, description="Cleaned factual text content of the chunk")
    token_count: int = Field(..., ge=1, description="Approximate token count of content")


class QAPair(BaseModel):
    """Represents a benchmark question-answer-evidence item."""

    id: str = Field(..., description="Unique QA identifier, e.g. 'cn_qa_001'")
    question: str = Field(..., min_length=10, description="Computer networks domain question")
    reference_answer: str = Field(..., min_length=15, description="Gold-standard factual reference answer")
    category: str = Field(..., description="Networking layer or topic (e.g. 'Transport Layer', 'Network Layer')")
    difficulty: str = Field(default="Intermediate", description="'Basic', 'Intermediate', or 'Advanced'")
    supporting_chunk_ids: List[str] = Field(
        default_factory=list,
        description="List of chunk_ids that ground this answer in the reference corpus",
    )
    source_reference: str = Field(..., description="Authoritative reference source (RFC / Standard)")


class DatasetMetadata(BaseModel):
    """Summary statistics and split metadata for the benchmark dataset."""

    dataset_name: str
    version: str
    total_qa_pairs: int
    train_count: int
    val_count: int
    test_count: int
    total_corpus_chunks: int
    categories: List[str]
    split_ratio: str
    leakage_check_passed: bool
