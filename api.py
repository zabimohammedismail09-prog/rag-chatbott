import tempfile
from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.responses import HTMLResponse
from pydantic import BaseModel, Field

from app import (
    ask_question,
    create_rag_chain,
    create_vectorstore,
    get_api_key,
    load_documents,
    make_chunk_id,
    split_documents,
)

# Shared RAG components initialized when the API starts
state: dict = {}


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Initialize Gemini, ChromaDB, and the RAG chain on startup."""
    api_key = get_api_key()
    vectorstore = create_vectorstore(api_key)
    chain = create_rag_chain(api_key)

    state["vectorstore"] = vectorstore
    state["chain"] = chain
    yield
    state.clear()


app = FastAPI(title="PDF Chatbot API", lifespan=lifespan)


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


PAGE = """<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>RAG Chatbot</title>
<style>
  body { font-family: system-ui, sans-serif; max-width: 720px; margin: 0 auto; padding: 16px; background: #f5f7fb; color: #1b2030; }
  .card { background: #fff; border-radius: 10px; padding: 14px; margin-bottom: 12px; }
  #chat { height: 55vh; overflow-y: auto; }
  .msg { padding: 10px 12px; border-radius: 10px; margin: 8px 0; white-space: pre-wrap; }
  .user { background: #2563eb; color: #fff; margin-left: 15%; }
  .bot { background: #eef1f7; margin-right: 15%; }
  .row { display: flex; gap: 8px; }
  input { flex: 1; min-width: 0; padding: 10px; border: 1px solid #ccd; border-radius: 8px; }
  button { padding: 10px 16px; border: 0; border-radius: 8px; background: #2563eb; color: #fff; cursor: pointer; }
  button:disabled { opacity: .5; }
</style>
</head>
<body>
<h2>Chat with your PDF</h2>
<div class="card">
  <div class="row"><input type="file" id="file" accept=".pdf,.txt"><button id="up">Upload</button></div>
  <small id="status">Upload a PDF or TXT file to start.</small>
</div>
<div class="card" id="chat"></div>
<div class="row"><input id="q" placeholder="Ask about your document..."><button id="send">Send</button></div>
<script>
const $ = id => document.getElementById(id);

function add(text, who) {
  const d = document.createElement("div");
  d.className = "msg " + who;
  d.textContent = text;
  $("chat").appendChild(d);
  $("chat").scrollTop = $("chat").scrollHeight;
  return d;
}

async function call(url, options) {
  const res = await fetch(url, options);
  const data = await res.json().catch(() => ({}));
  if (!res.ok) throw new Error(data.detail || "Server error " + res.status);
  return data;
}

async function ask() {
  const question = $("q").value.trim();
  if (!question || $("send").disabled) return;
  add(question, "user");
  $("q").value = "";
  $("send").disabled = true;
  const reply = add("Thinking...", "bot");
  try {
    const data = await call("/predict", {
      method: "POST",
      headers: {"Content-Type": "application/json"},
      body: JSON.stringify({question})
    });
    reply.textContent = data.answer.replaceAll("**", "") + (data.sources.length ? "\\n\\nSources: " + data.sources.join("; ") : "");
  } catch (e) {
    reply.textContent = "Error: " + e.message;
  }
  $("send").disabled = false;
}

$("send").onclick = ask;
$("q").onkeydown = e => { if (e.key === "Enter") ask(); };

$("up").onclick = async () => {
  const file = $("file").files[0];
  if (!file) { $("status").textContent = "Choose a file first."; return; }
  const body = new FormData();
  body.append("file", file);
  $("up").disabled = true;
  $("status").textContent = "Uploading...";
  try {
    const data = await call("/upload", {method: "POST", body});
    $("status").textContent = data.message;
  } catch (e) {
    $("status").textContent = "Error: " + e.message;
  }
  $("up").disabled = false;
};
</script>
</body>
</html>"""


@app.get("/", response_class=HTMLResponse, include_in_schema=False)
def home():
    """Chat page."""
    return PAGE


@app.get("/health")
def health():
    """API status and indexed chunk count."""
    return {
        "message": "RAG Chatbot API is running.",
        "indexed_chunks": state["vectorstore"]._collection.count(),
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
def upload_document(file: UploadFile = File(...)):
    """Upload a PDF or TXT file. It replaces the previously indexed document."""
    filename = Path(file.filename or "").name
    if Path(filename).suffix.lower() not in {".pdf", ".txt"}:
        raise HTTPException(status_code=400, detail="Only .pdf and .txt files are supported.")

    # Read the file in a temporary folder, which is deleted afterwards
    with tempfile.TemporaryDirectory() as folder:
        (Path(folder) / filename).write_bytes(file.file.read())
        try:
            chunks = split_documents(load_documents(Path(folder)))
        except Exception:
            raise HTTPException(status_code=400, detail="Could not read this file.")

    if not chunks:
        raise HTTPException(status_code=400, detail="No text found. Scanned PDFs are not supported.")

    vectorstore = state["vectorstore"]
    old_ids = set(vectorstore.get()["ids"])
    new_ids = [make_chunk_id(chunk) for chunk in chunks]
    vectorstore.add_documents(documents=chunks, ids=new_ids)

    # Remove the previous document only after the new one is saved
    stale = list(old_ids - set(new_ids))
    if stale:
        vectorstore.delete(ids=stale)

    return {
        "message": f"Ready. Ask questions about '{filename}'.",
        "filename": filename,
        "indexed_chunks": vectorstore._collection.count(),
    }
