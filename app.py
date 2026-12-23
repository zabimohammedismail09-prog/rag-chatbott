import hashlib
import os
from pathlib import Path

from dotenv import load_dotenv
from langchain_chroma import Chroma
from langchain_community.document_loaders import PyPDFLoader, TextLoader
from langchain_core.documents import Document
from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import ChatPromptTemplate
from langchain_google_genai import ChatGoogleGenerativeAI, GoogleGenerativeAIEmbeddings
from langchain_text_splitters import RecursiveCharacterTextSplitter

# --- Configuration ---
DATA_DIR = Path("data")
CHROMA_DIR = Path("chroma_db")
COLLECTION_NAME = "documents"

EMBEDDING_MODEL = "models/gemini-embedding-2"
# Using gemini-3.5-flash-lite because it is currently available and responsive.
# You can swap this for another model like "gemini-3.8-flash" when available.
LLM_MODEL = "gemini-3.5-flash-lite"

CHUNK_SIZE = 1000
CHUNK_OVERLAP = 150
TOP_K = 4


def get_api_key() -> str:
    """Load GEMINI_API_KEY from the .env file."""
    load_dotenv()
    api_key = os.getenv("GEMINI_API_KEY")
    if not api_key:
        raise ValueError(
            "GEMINI_API_KEY not found. Create a .env file with GEMINI_API_KEY=your_key."
        )
    return api_key


def load_documents(data_dir: Path) -> list[Document]:
    """Load all .pdf and .txt files from the data folder using LangChain loaders."""
    if not data_dir.exists():
        data_dir.mkdir(parents=True, exist_ok=True)
        return []

    documents: list[Document] = []
    for file_path in sorted(data_dir.iterdir()):
        suffix = file_path.suffix.lower()
        if suffix == ".pdf":
            loader = PyPDFLoader(str(file_path))
            documents.extend(loader.load())
        elif suffix == ".txt":
            loader = TextLoader(str(file_path), encoding="utf-8")
            documents.extend(loader.load())

    return documents


def split_documents(documents: list[Document]) -> list[Document]:
    """Split documents into overlapping chunks of ~1000 characters."""
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=CHUNK_SIZE,
        chunk_overlap=CHUNK_OVERLAP,
    )
    chunks = splitter.split_documents(documents)

    # Add a chunk_index per source file for clear source display
    counts: dict[str, int] = {}
    for chunk in chunks:
        source_name = Path(chunk.metadata.get("source", "unknown")).name
        chunk.metadata["source_name"] = source_name
        idx = counts.get(source_name, 0)
        chunk.metadata["chunk_index"] = idx
        counts[source_name] = idx + 1

    return chunks


def make_chunk_id(doc: Document) -> str:
    """Create a deterministic ID so reruns never create duplicates."""
    source_name = doc.metadata.get("source_name", "unknown")
    chunk_idx = doc.metadata.get("chunk_index", 0)
    content_hash = hashlib.sha256(
        f"{source_name}:{chunk_idx}:{doc.page_content}".encode("utf-8")
    ).hexdigest()[:16]
    return f"{source_name}_chunk_{chunk_idx}_{content_hash}"


def create_vectorstore(api_key: str) -> Chroma:
    """Initialize Gemini embeddings and persistent local ChromaDB."""
    embeddings = GoogleGenerativeAIEmbeddings(
        model=EMBEDDING_MODEL,
        google_api_key=api_key,
    )
    return Chroma(
        collection_name=COLLECTION_NAME,
        embedding_function=embeddings,
        persist_directory=str(CHROMA_DIR),
    )


def index_documents(vectorstore: Chroma) -> None:
    """Load, chunk, embed, and store only new chunks in ChromaDB."""
    documents = load_documents(DATA_DIR)
    if not documents:
        print(f"No .pdf or .txt files found in '{DATA_DIR}/'.")
        return

    chunks = split_documents(documents)
    if not chunks:
        print("No readable text found in the documents.")
        return

    chunk_ids = [make_chunk_id(chunk) for chunk in chunks]
    existing_ids = set(vectorstore.get(ids=chunk_ids)["ids"])

    new_docs: list[Document] = []
    new_ids: list[str] = []
    for chunk, chunk_id in zip(chunks, chunk_ids):
        if chunk_id not in existing_ids:
            new_docs.append(chunk)
            new_ids.append(chunk_id)

    if new_docs:
        vectorstore.add_documents(documents=new_docs, ids=new_ids)
        print(
            f"Indexed {len(new_docs)} new chunk(s) "
            f"({len(existing_ids)} already stored)."
        )
    else:
        print(f"All {len(chunks)} chunk(s) are already indexed in ChromaDB.")


def format_docs(docs: list[Document]) -> str:
    """Format retrieved chunks into a context string for the prompt."""
    blocks = []
    for i, doc in enumerate(docs, start=1):
        source = doc.metadata.get("source_name", "unknown")
        chunk_idx = doc.metadata.get("chunk_index", "?")
        page = doc.metadata.get("page")
        page_label = f", page {page + 1}" if isinstance(page, int) else ""
        blocks.append(f"[Source {i}: {source}{page_label}, chunk {chunk_idx}]\n{doc.page_content}")
    return "\n\n---\n\n".join(blocks)


def create_rag_chain(api_key: str):
    """Build a LangChain LCEL chain that answers strictly from retrieved chunks."""
    llm = ChatGoogleGenerativeAI(
        model=LLM_MODEL,
        google_api_key=api_key,
    )

    prompt = ChatPromptTemplate.from_template(
        "You are a helpful assistant that answers questions ONLY using the provided context.\n"
        "If the answer cannot be found in the context, reply with exactly:\n"
        "I don't know based on the document.\n\n"
        "Context:\n{context}\n\n"
        "Question: {question}\n"
        "Answer:"
    )

    return prompt | llm | StrOutputParser()


def ask_question(vectorstore: Chroma, chain, question: str) -> tuple[str, list[Document]]:
    """Retrieve the top 4 chunks and generate a grounded answer."""
    count = vectorstore._collection.count()
    if count == 0:
        return "I don't know based on the document.", []

    retriever = vectorstore.as_retriever(search_kwargs={"k": min(TOP_K, count)})
    docs = retriever.invoke(question)
    if not docs:
        return "I don't know based on the document.", []

    context = format_docs(docs)
    answer = chain.invoke({"context": context, "question": question}).strip()
    return answer, docs


def chat_loop(vectorstore: Chroma, chain) -> None:
    """Run an interactive terminal Q&A loop."""
    print("\nReady! Ask a question about your document (type 'exit' or 'quit' to stop).\n")

    while True:
        try:
            question = input("You: ").strip()
        except (KeyboardInterrupt, EOFError):
            print("\nGoodbye!")
            break

        if not question:
            continue
        if question.lower() in {"exit", "quit"}:
            print("Goodbye!")
            break

        answer, docs = ask_question(vectorstore, chain, question)

        print(f"\nAssistant: {answer}\n")
        if not docs:
            print("Sources: (none)\n")
        else:
            # Show only unique source filenames and sorted page numbers
            pages_by_source: dict[str, set[int]] = {}
            for doc in docs:
                source = doc.metadata.get("source_name", "unknown")
                pages_by_source.setdefault(source, set())
                page = doc.metadata.get("page")
                if isinstance(page, int):
                    pages_by_source[source].add(page + 1)

            parts = []
            for source, pages in pages_by_source.items():
                if pages:
                    page_list = ", ".join(str(p) for p in sorted(pages))
                    label = "page" if len(pages) == 1 else "pages"
                    parts.append(f"{source} ({label} {page_list})")
                else:
                    parts.append(source)

            print(f"Sources: {'; '.join(parts)}\n")


def main() -> None:
    api_key = get_api_key()
    vectorstore = create_vectorstore(api_key)
    index_documents(vectorstore)

    if vectorstore._collection.count() == 0:
        print(f"Add a PDF or TXT file to '{DATA_DIR}/' and run this script again.")
        return

    chain = create_rag_chain(api_key)
    chat_loop(vectorstore, chain)


if __name__ == "__main__":
    main()
