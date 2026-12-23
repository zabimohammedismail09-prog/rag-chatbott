from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import FastAPI, File, HTTPException, UploadFile
from pydantic import BaseModel, Field

from app import (
    DATA_DIR,
    ask_question,
    create_rag_chain,
    create_vectorstore,
    get_api_key,
    index_documents,
)

# Shared RAG components initialized when the API starts
state: dict = {}


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Initialize Gemini, ChromaDB, and the RAG chain on startup."""
    api_key = get_api_key()
    vectorstore = create_vectorstore(api_key)
    index_documents(vectorstore)
    chain = create_rag_chain(api_key)

    state["vectorstore"] = vectorstore
    state["chain"] = chain
    yield
    state.clear()


app = FastAPI(title="TechZone RAG Chatbot API", lifespan=lifespan)


class PredictRequest(BaseModel):
    question: str = Field(..., min_length=1, description="Question to ask about your documents.")


class PredictResponse(BaseModel):
    question: str
    answer: str
    sources: list[str]


def format_sources(docs) -> list[str]:
    """Return unique source filenames with sorted page numbers."""
    pages_by_source: dict[str, set[int]] = {}
    for doc in docs:
        source = doc.metadata.get("source_name", "unknown")
        pages_by_source.setdefault(source, set())
        page = doc.metadata.get("page")
        if isinstance(page, int):
            pages_by_source[source].add(page + 1)

    sources = []
    for source, pages in pages_by_source.items():
        if pages:
            page_list = ", ".join(str(p) for p in sorted(pages))
            label = "page" if len(pages) == 1 else "pages"
            sources.append(f"{source} ({label} {page_list})")
        else:
            sources.append(source)
    return sources


@app.get("/")
def home():
    """Home endpoint showing API status and indexed chunk count."""
    vectorstore = state["vectorstore"]
    return {
        "message": "RAG Chatbot API is running.",
        "indexed_chunks": vectorstore._collection.count(),
        "endpoints": {
            "home": "GET /",
            "predict": "POST /predict",
            "upload": "POST /upload",
            "docs": "GET /docs",
        },
    }


@app.post("/predict", response_model=PredictResponse)
def predict(request: PredictRequest):
    """Chatbot endpoint: answer a question using only indexed documents."""
    question = request.question.strip()
    if not question:
        raise HTTPException(status_code=400, detail="Question cannot be empty.")

    answer, docs = ask_question(state["vectorstore"], state["chain"], question)
    return PredictResponse(
        question=question,
        answer=answer,
        sources=format_sources(docs),
    )


@app.post("/upload")
async def upload_document(file: UploadFile = File(...)):
    """Upload a PDF or TXT file, save it to data/, and index it in ChromaDB."""
    filename = Path(file.filename or "").name
    suffix = Path(filename).suffix.lower()
    if not filename or suffix not in {".pdf", ".txt"}:
        raise HTTPException(
            status_code=400,
            detail="Only .pdf and .txt files are supported.",
        )

    DATA_DIR.mkdir(parents=True, exist_ok=True)
    destination = DATA_DIR / filename

    content = await file.read()
    destination.write_bytes(content)

    index_documents(state["vectorstore"])

    return {
        "message": f"Uploaded and indexed '{filename}'.",
        "filename": filename,
        "indexed_chunks": state["vectorstore"]._collection.count(),
    }
