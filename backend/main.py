from fastapi import FastAPI, File, HTTPException, UploadFile
from pydantic import BaseModel, Field

from rag import config
from rag.pipeline import RAGPipeline

app = FastAPI(
    title="RAG System API",
    description="Upload documents (PDF, TXT, MD, CSV) into ChromaDB and ask questions.",
    version="1.0.0",
)

pipeline = RAGPipeline()


class QueryRequest(BaseModel):
    question: str = Field(..., min_length=1)
    top_k: int = Field(default=config.TOP_K, ge=1, le=20)


class MatchResponse(BaseModel):
    text: str
    source: str
    page: int | str
    chunk_index: int | str
    distance: float


class QueryResponse(BaseModel):
    answer: str
    matches: list[MatchResponse]


class UploadResponse(BaseModel):
    doc_id: str
    filename: str
    chunks_indexed: int


@app.get("/health")
def health_check():
    return {"status": "ok"}


@app.post("/upload", response_model=UploadResponse)
async def upload_document(file: UploadFile = File(...)):
    if not file.filename:
        raise HTTPException(status_code=400, detail="Filename is required.")

    raw_bytes = await file.read()
    if not raw_bytes:
        raise HTTPException(status_code=400, detail="Uploaded file is empty.")

    try:
        result = pipeline.index_document(raw_bytes=raw_bytes, filename=file.filename)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc))
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"Indexing failed: {exc}")

    return UploadResponse(
        doc_id=result.doc_id,
        filename=result.filename,
        chunks_indexed=result.chunks_indexed,
    )


@app.post("/query", response_model=QueryResponse)
def query_documents(payload: QueryRequest):
    try:
        result = pipeline.query(question=payload.question, top_k=payload.top_k)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc))
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"Query failed: {exc}")

    matches = []
    for m in result.matches:
        matches.append(
            MatchResponse(
                text=m.text,
                source=str(m.metadata.get("source", "unknown")),
                page=m.metadata.get("page", "?"),
                chunk_index=m.metadata.get("chunk_index", "?"),
                distance=round(m.distance, 4),
            )
        )

    return QueryResponse(answer=result.answer, matches=matches)


@app.get("/documents")
def list_documents():
    return {"documents": pipeline.vector_store.list_documents()}


@app.delete("/documents/{source:path}")
def delete_document(source: str):
    deleted = pipeline.vector_store.delete_document(source)
    if deleted == 0:
        raise HTTPException(status_code=404, detail=f"Document '{source}' not found.")
    return {"source": source, "deleted_chunks": deleted}
