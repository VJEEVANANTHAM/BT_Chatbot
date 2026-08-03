import atexit
import hashlib
import os
import re
from contextlib import suppress
from pathlib import Path

import numpy as np
import uvicorn
from dotenv import load_dotenv
from fastapi import FastAPI, HTTPException
from langchain_core.documents import Document
from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.runnables import RunnableLambda, RunnablePassthrough
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_google_genai import ChatGoogleGenerativeAI, GoogleGenerativeAIEmbeddings
from langchain_qdrant import QdrantVectorStore
from pydantic import BaseModel, Field
from qdrant_client import QdrantClient


BASE_DIR = Path(__file__).resolve().parent
KNOWLEDGE_FILE = BASE_DIR / "bt_telecom_knowledge.txt"
QDRANT_PATH = BASE_DIR / "qdrant_data"
COLLECTION_NAME = "bt_telecom_support"
INDEX_HASH_FILE = QDRANT_PATH / f"{COLLECTION_NAME}.sha256"
BROADBAND_TERMS = {
    "broadband",
    "broad band",
    "boardband",
    "internet",
    "wifi",
    "wi-fi",
    "router",
    "hub",
    "speed",
    "slow",
    "connection",
    "disconnect",
    "dropout",
    "dropouts",
    "outage",
    "fibre",
    "fiber",
    "ont",
    "ethernet",
    "master socket",
    "signal",
    "latency",
    "ping",
}


class ChatRequest(BaseModel):
    question: str = Field(..., min_length=3, examples=["Why is my broadband slow?"])


class Source(BaseModel):
    title: str
    snippet: str
    score: float


class ChatResponse(BaseModel):
    answer: str
    confidence: float
    sources: list[Source]


def require_env(name: str) -> str:
    value = os.getenv(name)
    if not value:
        raise RuntimeError(f"Missing required environment variable: {name}")
    return value


def load_documents() -> list[Document]:
    if not KNOWLEDGE_FILE.exists():
        raise RuntimeError(f"Knowledge file not found: {KNOWLEDGE_FILE}")

    raw_text = KNOWLEDGE_FILE.read_text(encoding="utf-8")
    sections = [section.strip() for section in raw_text.split("\n## ") if section.strip()]
    documents: list[Document] = []

    for section in sections:
        section = section if section.startswith("## ") else f"## {section}"
        lines = section.splitlines()
        title = lines[0].replace("##", "").strip()
        body = "\n".join(lines[1:]).strip()
        documents.append(Document(page_content=body, metadata={"title": title}))

    splitter = RecursiveCharacterTextSplitter(chunk_size=700, chunk_overlap=120)
    return splitter.split_documents(documents)


def knowledge_hash() -> str:
    return hashlib.sha256(KNOWLEDGE_FILE.read_bytes()).hexdigest()


def index_is_current() -> bool:
    return INDEX_HASH_FILE.exists() and INDEX_HASH_FILE.read_text().strip() == knowledge_hash()


def mark_index_current() -> None:
    QDRANT_PATH.mkdir(exist_ok=True)
    INDEX_HASH_FILE.write_text(knowledge_hash(), encoding="utf-8")


def build_vector_store(embeddings: GoogleGenerativeAIEmbeddings) -> QdrantVectorStore:
    documents = load_documents()
    client = QdrantClient(path=str(QDRANT_PATH))

    collections = {item.name for item in client.get_collections().collections}
    if COLLECTION_NAME in collections and index_is_current():
        return QdrantVectorStore(
            client=client,
            collection_name=COLLECTION_NAME,
            embedding=embeddings,
        )

    if COLLECTION_NAME in collections:
        client.delete_collection(COLLECTION_NAME)

    client.close()
    store = QdrantVectorStore.from_documents(
        documents=documents,
        embedding=embeddings,
        path=str(QDRANT_PATH),
        collection_name=COLLECTION_NAME,
    )
    mark_index_current()
    return store


def confidence_from_scores(scores: list[float]) -> float:
    if not scores:
        return 0.0
    values = np.array(scores, dtype=np.float32)
    best = float(np.max(values))
    return round(max(0.0, min(1.0, best)), 2)


load_dotenv(BASE_DIR / ".env")

GEMINI_API_KEY = require_env("GEMINI_API_KEY")

embeddings_model = GoogleGenerativeAIEmbeddings(
    model=os.getenv("GEMINI_EMBEDDING_MODEL", "models/gemini-embedding-001"),
    google_api_key=GEMINI_API_KEY,
)

chat_model = ChatGoogleGenerativeAI(
    model=os.getenv("GEMINI_CHAT_MODEL", "gemini-2.5-flash"),
    google_api_key=GEMINI_API_KEY,
    temperature=float(os.getenv("GEMINI_TEMPERATURE", "0.2")),
)

prompt = ChatPromptTemplate.from_messages(
    [
        (
            "system",
            "You are a BT Telecom customer support assistant clone for demos. "
            "Use only the supplied context to answer. Be concise, practical, and polite. "
            "If the answer is not in the context, say you do not have that information "
            "and suggest contacting BT support.",
        ),
        ("human", "Context:\n{context}\n\nCustomer question: {question}"),
    ]
)


def format_docs(docs: list[Document]) -> str:
    return "\n\n".join(
        f"{doc.metadata.get('title', 'BT knowledge base')}: {doc.page_content}"
        for doc in docs
    )


def is_broadband_question(question: str) -> bool:
    text = question.lower()
    return any(term in text for term in BROADBAND_TERMS)


def fallback_answer(question: str, docs: list[Document]) -> str:
    if not docs:
        return (
            "I do not have enough broadband information in the support data to answer that. "
            "Please contact BT support for help with this broadband issue."
        )

    if not is_broadband_question(question):
        return (
            "I can only answer from the supplied BT support data. I do not have enough "
            "information in that data to answer this question."
        )

    points: list[str] = []
    seen: set[str] = set()
    for doc in docs:
        for sentence in re.split(r"(?<=[.!?])\s+", doc.page_content.strip()):
            cleaned = sentence.strip()
            if cleaned and cleaned not in seen:
                points.append(cleaned)
                seen.add(cleaned)
            if len(points) == 4:
                break
        if len(points) == 4:
            break

    return "Based on the BT broadband support data: " + " ".join(points)


def build_sources(scored_docs: list[tuple[Document, float]]) -> list[Source]:
    sources: list[Source] = []
    seen: set[tuple[str, str]] = set()

    for doc, score in scored_docs:
        title = doc.metadata.get("title", "BT knowledge base")
        snippet = doc.page_content[:220].replace("\n", " ")
        key = (title, snippet)
        if key in seen:
            continue

        seen.add(key)
        sources.append(
            Source(
                title=title,
                snippet=snippet,
                score=round(float(score), 3),
            )
        )

    return sources


def build_chain(store: QdrantVectorStore):
    retriever = store.as_retriever(search_kwargs={"k": 4})
    return (
        {
            "context": retriever | RunnableLambda(format_docs),
            "question": RunnablePassthrough(),
        }
        | prompt
        | chat_model
        | StrOutputParser()
    )


vector_store = build_vector_store(embeddings_model)
qa_chain = build_chain(vector_store)

app = FastAPI(
    title="BT Telecom RAG Support Bot",
    description="A BT-style customer support chatbot using LangChain, Qdrant, NumPy, and Gemini.",
    version="1.0.0",
)


def close_vector_store() -> None:
    with suppress(Exception):
        if vector_store is not None:
            vector_store.client.close()


atexit.register(close_vector_store)


@app.on_event("shutdown")
def shutdown() -> None:
    close_vector_store()


@app.get("/health")
def health() -> dict[str, str]:
    return {"status": "ok", "collection": COLLECTION_NAME}


@app.post("/chat", response_model=ChatResponse)
def chat(request: ChatRequest) -> ChatResponse:
    try:
        scored_docs = vector_store.similarity_search_with_score(request.question, k=4)
        docs = [doc for doc, _score in scored_docs]
        answer = qa_chain.invoke(request.question)
    except Exception as exc:
        with suppress(Exception):
            scored_docs = vector_store.similarity_search_with_score(request.question, k=4)
            docs = [doc for doc, _score in scored_docs]
            answer = fallback_answer(request.question, docs)
            sources = build_sources(scored_docs)
            return ChatResponse(
                answer=answer,
                confidence=confidence_from_scores([source.score for source in sources]),
                sources=sources,
            )
        raise HTTPException(status_code=502, detail=f"RAG pipeline failed: {exc}") from exc

    sources = build_sources(scored_docs)

    return ChatResponse(
        answer=answer,
        confidence=confidence_from_scores([source.score for source in sources]),
        sources=sources,
    )


@app.post("/reload")
def reload_index() -> dict[str, str]:
    global vector_store, qa_chain

    close_vector_store()
    vector_store = None
    qa_chain = None

    client = QdrantClient(path=str(QDRANT_PATH))
    try:
        collections = {item.name for item in client.get_collections().collections}
        if COLLECTION_NAME in collections:
            client.delete_collection(COLLECTION_NAME)
    finally:
        client.close()

    vector_store = build_vector_store(embeddings_model)
    qa_chain = build_chain(vector_store)
    mark_index_current()
    return {"status": "reloaded", "collection": COLLECTION_NAME}


if __name__ == "__main__":
    uvicorn.run(
        app,
        host=os.getenv("HOST", "127.0.0.1"),
        port=int(os.getenv("PORT", "8000")),
    )
"""

Promt -> emmbedding text ->RAG (sematic serach) top relvent data -> llm

"""
