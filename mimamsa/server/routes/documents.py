from fastapi import APIRouter, Query
from typing import Optional

router = APIRouter()


@router.get("/documents")
async def list_documents(
    limit: int = Query(default=50, le=200),
    offset: int = 0,
    source: Optional[str] = None,
    tier: Optional[str] = None,
    has_tables: Optional[bool] = None,
    category: Optional[str] = None,
):
    """
    List ingested documents with rich metadata from SQLiteDocIndex.
    Falls back to scanning ChromaDB metadata if SQLiteDocIndex has no records
    (e.g. documents ingested before M2).
    """
    from mimamsa.server.app import get_doc_index, get_query_pipeline

    doc_index = get_doc_index()
    records = []

    if doc_index is not None:
        with doc_index._conn() as conn:
            conditions = []
            params: list = []
            if source:
                conditions.append("source = ?")
                params.append(source)
            if tier:
                conditions.append("tier = ?")
                params.append(tier)
            if has_tables is not None:
                conditions.append("has_tables = ?")
                params.append(int(has_tables))
            if category:
                conditions.append("category = ?")
                params.append(category)
            where = ("WHERE " + " AND ".join(conditions)) if conditions else ""
            rows = conn.execute(
                f"SELECT * FROM documents {where} LIMIT ? OFFSET ?",
                params + [limit, offset],
            ).fetchall()
        records = [
            {
                "doc_id": r["id"],
                "path": r["path"],
                "source": r["source"],
                "mime_type": r["mime_type"],
                "has_tables": bool(r["has_tables"]),
                "tier": r["tier"],
                "page_count": r["page_count"],
                "prose_token_count": r["prose_token_count"],
                "indexed_at": r["indexed_at"],
                "category": r["category"],
                "doc_date": r["doc_date"],
                "key_phrases": r["key_phrases"],
            }
            for r in rows
        ]

    # Fallback: scan ChromaDB chunk metadata for legacy documents
    if not records:
        pipeline = get_query_pipeline()
        store = pipeline.retrieval.store
        result = store.collection.get(include=["metadatas"], limit=limit, offset=offset)
        seen: dict = {}
        for meta in result["metadatas"]:
            doc_id = meta.get("doc_id")
            if not doc_id or doc_id in seen:
                continue
            if source and meta.get("source") != source:
                continue
            seen[doc_id] = {
                "doc_id": doc_id,
                "path": meta.get("source_path", "unknown"),
                "source": meta.get("source", "local"),
                "mime_type": meta.get("mime_type", ""),
                "has_tables": meta.get("has_tables", False),
                "tier": meta.get("tier", ""),
                "page_count": meta.get("page_count", 0),
                "prose_token_count": meta.get("prose_token_count", 0),
                "indexed_at": None,
                "category": meta.get("category"),
                "doc_date": meta.get("doc_date"),
                "key_phrases": meta.get("key_phrases"),
            }
        records = list(seen.values())

    return {"documents": records, "total": len(records)}
