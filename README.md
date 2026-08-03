# BT Telecom RAG Support Bot

This project is a BT-style telecom customer support chatbot built with FastAPI,
LangChain, NumPy, Qdrant, and the Gemini API.

The bot answers customer questions by retrieving relevant support information
from a local knowledge base, then asking Gemini to generate a grounded response
from that retrieved context. Broadband support data covers speed problems,
dropouts, router lights, Wi-Fi coverage, full fibre/ONT setup, outages, gaming
latency, and minimum guaranteed speed checks.

## Project Files

`main.py` contains the FastAPI application and the full RAG pipeline.

`bt_telecom_knowledge.txt` contains the support knowledge used for retrieval.
You can edit this file to add more customer support policies, broadband help,
billing notes, mobile support steps, or complaint-handling guidance.

`requirements.txt` contains the Python dependencies.

`.env` stores the Gemini API key and optional model settings.

`qdrant_data/` is the local Qdrant vector database folder. It is created after
the first successful run.

## Environment Variables

The app reads values from `.env`.

Required:

```env
GEMINI_API_KEY=your_api_key_here
```

Optional:

```env
GEMINI_CHAT_MODEL=gemini-2.5-flash
GEMINI_EMBEDDING_MODEL=models/gemini-embedding-001
GEMINI_TEMPERATURE=0.2
HOST=127.0.0.1
PORT=8000
```

## Install

```powershell
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
```

## Run

You can now start the API directly from `main.py`:

```powershell
.\.venv\Scripts\python.exe main.py
```

Or with Uvicorn:

```powershell
.\.venv\Scripts\python.exe -m uvicorn main:app --host 127.0.0.1 --port 8000
```

Open the API docs:

```text
http://127.0.0.1:8000/docs
```

## Test Commands

Health check:

```powershell
Invoke-RestMethod -Uri http://127.0.0.1:8000/health -Method Get
```

Ask the bot a question:

```powershell
$body = @{ question = "My broadband is very slow, what should I do?" } | ConvertTo-Json
Invoke-RestMethod -Uri http://127.0.0.1:8000/chat -Method Post -ContentType "application/json" -Body $body
```

Reload the Qdrant index after editing `bt_telecom_knowledge.txt`:

```powershell
Invoke-RestMethod -Uri http://127.0.0.1:8000/reload -Method Post
```

## How The Code Works

`load_dotenv(BASE_DIR / ".env")` loads the Gemini API key and model settings.
`require_env("GEMINI_API_KEY")` stops the app early if the key is missing.

`load_documents()` reads `bt_telecom_knowledge.txt`. Each section beginning with
`##` becomes a LangChain `Document`, and the section title is stored as metadata.
The text splitter then breaks longer support notes into smaller chunks for
better retrieval.

`GoogleGenerativeAIEmbeddings` creates vector embeddings for each knowledge
chunk. These vectors allow semantic search, so the bot can find relevant text
even when the customer does not use the exact same words as the knowledge base.

`build_vector_store()` creates or reopens a local Qdrant collection named
`bt_telecom_support`. Qdrant stores the knowledge chunks and their embedding
vectors inside `qdrant_data/`. The app stores a hash of
`bt_telecom_knowledge.txt` and automatically rebuilds the collection when the
knowledge file changes.

`ChatGoogleGenerativeAI` configures Gemini as the response-generating LLM.
The default model is `gemini-2.5-flash`, but this can be changed in `.env`.

`prompt` defines the assistant behavior. It tells Gemini to behave like a
BT-style telecom support assistant and answer only from the retrieved context.
If the Gemini response step fails after retrieval, the API returns a concise
fallback answer assembled from the retrieved knowledge base snippets instead of
dropping the request.

`build_chain()` creates the LangChain RAG flow:

1. Retrieve the top matching Qdrant documents.
2. Format those documents into context text.
3. Send the customer question and context to Gemini.
4. Parse Gemini's response as a plain string.

`confidence_from_scores()` uses NumPy to calculate a simple confidence value
from the best Qdrant similarity score.

`/health` confirms the API is running.

`/chat` accepts a customer question, runs the RAG chain, performs similarity
search for source snippets, and returns:

```json
{
  "answer": "Generated customer support answer",
  "confidence": 0.75,
  "sources": []
}
```

`/reload` deletes and rebuilds the Qdrant collection. Use it after changing the
knowledge file.

`if __name__ == "__main__"` runs the API with Uvicorn, so the app can be started
with `python main.py`.
