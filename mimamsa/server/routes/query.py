import uuid
from fastapi import APIRouter
from pydantic import BaseModel
from typing import Optional

router = APIRouter()


class QueryRequest(BaseModel):
    question: str
    conversation_id: Optional[str] = None


class SourceInfo(BaseModel):
    path: str
    chunk_index: int
    rerank_score: float
    vector_score: float
    snippet: str


class QueryResponse(BaseModel):
    answer: str
    sources: list[SourceInfo]
    conversation_id: str
    elapsed_ms: int


@router.post("/query", response_model=QueryResponse)
async def query_documents(request: QueryRequest):
    from mimamsa.server.app import get_query_pipeline
    pipeline = get_query_pipeline()

    conversation_id = request.conversation_id or str(uuid.uuid4())
    result = pipeline.query(question=request.question, conversation_id=conversation_id)

    sources = [
        SourceInfo(
            path=rc.chunk.metadata.get("source_path", "unknown"),
            chunk_index=rc.chunk.metadata.get("chunk_index", 0),
            rerank_score=rc.rerank_score,
            vector_score=rc.vector_score,
            snippet=rc.chunk.text[:200],
        )
        for rc in result.sources
    ]

    return QueryResponse(
        answer=result.answer,
        sources=sources,
        conversation_id=conversation_id,
        elapsed_ms=result.elapsed_ms,
    )
