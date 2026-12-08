from fastapi import APIRouter, HTTPException, status
from backend.app.db.repository import repository
from backend.app.schemas.rag import (
    RAGQueryRequest,
    RAGQueryResponse,
    IndexStatusResponse,
)
from backend.app.services.rag_service import rag_service


router = APIRouter(prefix="/rag", tags=["Retrieval-Augmented Generation (RAG)"])


@router.post(
    "/query",
    response_model=RAGQueryResponse,
    summary="Query with RAG evidence grounding",
    description="Retrieves relevant Computer Networks RFC passages and generates citation-backed answers.",
)
async def query_rag(request: RAGQueryRequest) -> RAGQueryResponse:
    """Execute end-to-end RAG question answering."""
    try:
        response = rag_service.answer_query(request)

        # Audit log into SQLite database
        try:
            repository.log_query(
                prompt=request.prompt,
                response=response.answer,
                mode="rag",
                model_name=response.model_name,
                has_sufficient_evidence=response.has_sufficient_evidence,
                retrieval_latency_ms=response.retrieval_latency_ms,
                generation_latency_ms=response.generation_latency_ms,
                total_latency_ms=response.total_latency_ms,
                citations=response.citations,
                retrieved_chunks=[c.model_dump() for c in response.retrieved_chunks],
            )
        except Exception:
            pass

        return response
    except Exception as e:
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"RAG query execution failed: {str(e)}",
        )



@router.get(
    "/index-status",
    response_model=IndexStatusResponse,
    summary="Get FAISS vector index status",
    description="Reports whether the vector index is loaded in memory and total vectors indexed.",
)
async def get_index_status() -> IndexStatusResponse:
    """Return status and vector count of the FAISS index."""
    if not rag_service.is_indexed:
        rag_service.load_index()

    vector_count = rag_service.faiss_index.ntotal if rag_service.faiss_index is not None else 0
    return IndexStatusResponse(
        is_indexed=rag_service.is_indexed,
        total_vectors=vector_count,
        embedding_model=rag_service.embedder.model_name_or_path if rag_service.embedder else "not_loaded",
        index_path=str(rag_service.index_file),
    )


@router.post(
    "/build-index",
    response_model=IndexStatusResponse,
    summary="Build or refresh FAISS vector index",
    description="Rebuilds the vector index from data/processed/corpus.jsonl.",
)
async def build_index() -> IndexStatusResponse:
    """Rebuild FAISS index from corpus."""
    try:
        total = rag_service.build_index(force=True)
        return IndexStatusResponse(
            is_indexed=True,
            total_vectors=total,
            embedding_model=str(rag_service.embedder),
            index_path=str(rag_service.index_file),
        )
    except Exception as e:
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"Failed to build vector index: {str(e)}",
        )
