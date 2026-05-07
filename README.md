# RAG Assistant 🧠

A fully local, offline-capable **Retrieval-Augmented Generation (RAG)** system built on top of **ChromaDB**, **SentenceTransformers**, and **Ollama**. Ask natural-language questions about your PDF documents and get accurate, cited answers — no cloud API keys required.

---

## Table of Contents

1. [What is RAG?](#1-what-is-rag)
2. [System Architecture](#2-system-architecture)
3. [Project Structure](#3-project-structure)
4. [Component Deep-Dive](#4-component-deep-dive)
   - [Loader](#41-loader--pipelineloaderpy)
   - [Splitter](#42-splitter--pipelinesplitterpy)
   - [Embedding Manager](#43-embedding-manager--pipelineembeddingspy)
   - [Vector Store](#44-vector-store--pipelinevector_storepy)
   - [Retriever](#45-retriever--pipelineretrieverpy)
   - [Augmentation](#46-augmentation--pipelineaugmentationpy)
   - [LLM](#47-llm--pipelinellmpy)
   - [Pipeline Orchestrator](#48-pipeline-orchestrator--pipelinepipelinepy)
5. [Frontend (Web UI)](#5-frontend-web-ui)
6. [Installation](#6-installation)
7. [Running the Application](#7-running-the-application)
8. [CLI Reference](#8-cli-reference)
9. [How a Query Flows Through the System](#9-how-a-query-flows-through-the-system)
10. [Configuration & Tuning](#10-configuration--tuning)
11. [Supported Ollama Models](#11-supported-ollama-models)
12. [Troubleshooting](#12-troubleshooting)

---

## 1. What is RAG?

**Retrieval-Augmented Generation** is a technique that improves the accuracy and relevance of Large Language Model (LLM) responses by:

1. **Retrieving** relevant passages from a private knowledge base (your PDFs)
2. **Augmenting** the LLM prompt with those passages as context
3. **Generating** an answer grounded in your actual documents — not hallucinated

This means the LLM cannot make things up: it can only answer based on what is in your documents. If the answer is not there, it says so.

```
User Question
     │
     ▼
 Embedding          ← converts question to a vector
     │
     ▼
 Vector Search      ← finds the most similar chunks in your PDFs
     │
     ▼
 Prompt Builder     ← inserts those chunks as context around the question
     │
     ▼
 Ollama LLM         ← generates a grounded answer
     │
     ▼
 Answer + Sources
```

---

## 2. System Architecture

```
┌─────────────────────────────────────────────────────────────────┐
│                        RAG-llama                                │
│                                                                 │
│  ┌──────────────┐    ┌──────────────────────────────────────┐  │
│  │   frontend/  │    │             pipeline/                │  │
│  │  templates/  │    │                                      │  │
│  │  index.html  │◄───│  loader → splitter → embeddings      │  │
│  └──────┬───────┘    │     ↓          ↓          ↓          │  │
│         │            │  vector_store ← chunks + vectors      │  │
│  ┌──────▼───────┐    │     ↓                                 │  │
│  │   app.py     │    │  retriever ← query embedding          │  │
│  │   (Flask)    │◄───│     ↓                                 │  │
│  └──────────────┘    │  augmentation → prompt + context      │  │
│                      │     ↓                                 │  │
│  ┌──────────────┐    │  llm (Ollama) → answer               │  │
│  │   main.py    │◄───│                                      │  │
│  │   (CLI)      │    └──────────────────────────────────────┘  │
│  └──────────────┘                                               │
│                                                                 │
│  data/                                                          │
│    pdf/          ← your PDF documents go here                  │
│    vector_store/ ← ChromaDB persisted embeddings               │
│  models/         ← cached SentenceTransformer model            │
└─────────────────────────────────────────────────────────────────┘
```

---

## 3. Project Structure

```
RAG-llama/
│
├── app.py                  # Flask web server (chatbot UI entry point)
├── main.py                 # CLI interactive Q&A entry point
│
├── pipeline/               # Core RAG pipeline package
│   ├── __init__.py         # Public API — exports all key classes/functions
│   ├── utils.py            # Shared helpers (print_banner, print_section)
│   ├── loader.py           # Stage 1: PDF loading
│   ├── splitter.py         # Stage 2: Text chunking
│   ├── embeddings.py       # Stage 3: SentenceTransformer embedding
│   ├── vector_store.py     # Stage 4: ChromaDB storage & search
│   ├── retriever.py        # Stage 5: Query → top-K chunks
│   ├── augmentation.py     # Stage 6: Context builder + RAG prompt template
│   ├── llm.py              # Stage 7: Ollama LLM chain setup
│   └── pipeline.py         # Orchestrator — wires all stages together
│
├── frontend/
│   └── templates/
│       └── index.html      # Professional chatbot web UI
│
├── data/
│   ├── pdf/                # ← PUT YOUR PDF FILES HERE
│   ├── text_files/         # optional plain-text documents
│   └── vector_store/       # ChromaDB auto-created here (do not edit)
│
├── models/                 # SentenceTransformer model cached here
├── notebook/               # Jupyter notebooks for exploration
│   └── pdfLoader.ipynb     # Original RAG pipeline notebook
│
├── pyproject.toml          # Project metadata
└── README.md               # This file
```

---

## 4. Component Deep-Dive

### 4.1 Loader — `pipeline/loader.py`

**Responsibility:** Find and load every PDF from a directory into a flat list of LangChain `Document` objects (one object per PDF page).

**Key function:** `load_pdfs(pdf_dir: str) → List[Document]`

**What it does:**
- Recursively scans `pdf_dir` for `*.pdf` files using `Path.glob("**/*.pdf")`
- Uses LangChain's `PyPDFLoader` to extract text from each page
- Attaches `source_file` (filename) and `file_type` (`'pdf'`) metadata to every page
- Skips broken PDFs gracefully with an error log

**Why this matters:** Metadata attached here (file name, page number) flows through the entire pipeline and surfaces in the chatbot's source citations.

---

### 4.2 Splitter — `pipeline/splitter.py`

**Responsibility:** Break long PDF pages into smaller, overlapping chunks that fit within the embedding model's context window and improve retrieval precision.

**Key function:** `split_documents(documents, chunk_size=1000, chunk_overlap=200) → List[Document]`

**What it does:**
- Uses LangChain's `RecursiveCharacterTextSplitter`
- Splits on paragraph breaks (`\n\n`), then line breaks (`\n`), then spaces, then characters
- Each chunk is at most `chunk_size` characters long
- Chunks overlap by `chunk_overlap` characters so context is not lost at boundaries

**Why overlap matters:** If a key sentence spans the end of one chunk and the start of another, overlap ensures that complete sentence is always retrievable.

**Defaults:**
| Parameter | Default | Effect |
|-----------|---------|--------|
| `chunk_size` | `1000` | Max chars per chunk |
| `chunk_overlap` | `200` | Overlap between adjacent chunks |

---

### 4.3 Embedding Manager — `pipeline/embeddings.py`

**Responsibility:** Convert text (chunks or queries) into dense numerical vectors that encode semantic meaning.

**Class:** `EmbeddingManager(model_name="all-MiniLM-L6-v2", model_dir="./models")`

**Key method:** `embed(texts: List[str]) → np.ndarray` — returns shape `(N, 384)`

**How it works:**
- Uses the `sentence-transformers` library with the `all-MiniLM-L6-v2` model
- Model is downloaded from HuggingFace on first run, then cached locally in `./models/`
- Produces 384-dimensional embeddings — compact and fast while remaining highly accurate

**Why `all-MiniLM-L6-v2`:**
- Small (80 MB), fast on CPU, no GPU required
- Excellent semantic similarity performance for retrieval tasks
- Fully offline after the first download

---

### 4.4 Vector Store — `pipeline/vector_store.py`

**Responsibility:** Persistently store document embeddings and run fast approximate nearest-neighbour (ANN) search at query time.

**Class:** `VectorStore(collection_name="pdf_documents", persist_dir="./data/vector_store")`

**Key methods:**
- `add_documents(chunks, embeddings)` — bulk insert chunks + vectors into ChromaDB
- `query(query_embedding, top_k)` — return the `top_k` nearest chunks

**How it works:**
- Uses **ChromaDB** with `PersistentClient` — data is written to disk so it survives restarts
- Each document gets a UUID-based ID, its metadata, raw text, and the embedding vector
- ChromaDB uses **cosine distance** internally; we convert to cosine similarity (`1 - distance`) for display

**Why ChromaDB:**
- Zero infrastructure — runs entirely in-process, no server needed
- Persistent by default — no need to re-embed on every run
- Production-ready vector index (HNSW under the hood)

---

### 4.5 Retriever — `pipeline/retriever.py`

**Responsibility:** Take a user query, embed it, and return the most semantically similar document chunks from the vector store.

**Class:** `Retriever(vector_store, embedding_manager)`

**Key method:** `retrieve(query, top_k=5, score_threshold=0.0) → List[Dict]`

**Each result dict contains:**
```python
{
    "rank": 1,                        # position in results
    "id": "doc_abc123_0",             # ChromaDB document ID
    "content": "IP routing is...",    # raw chunk text
    "metadata": {                     # from the loader
        "source_file": "1.0 IP Routing.pdf",
        "page": 0,
        ...
    },
    "similarity_score": 0.872         # cosine similarity (0–1)
}
```

**How it works:**
1. Embeds the query with `EmbeddingManager.embed([query])`
2. Calls `VectorStore.query()` to get the top-K nearest chunks
3. Converts ChromaDB distances to similarity scores
4. Filters out any results below `score_threshold`

---

### 4.6 Augmentation — `pipeline/augmentation.py`

**Responsibility:** Format the retrieved chunks into a structured context string and define the prompt template used to instruct the LLM.

**Key function:** `build_context(retrieved_docs) → str`

**Key constant:** `RAG_PROMPT` — a `PromptTemplate` with variables `{context}` and `{question}`

**What the context looks like:**
```
[Source: 1.0 IP Routing.pdf | Page: 0 | Score: 0.872]
IP routing is the process of moving packets from one network...

---

[Source: 3.0 OSPF Protocol.pdf | Page: 2 | Score: 0.791]
OSPF (Open Shortest Path First) is a link-state routing protocol...
```

**The RAG Prompt:**
```
You are a helpful assistant. Use ONLY the context below to answer the question.
If the answer is not contained in the context, say "I don't have enough information..."

Context:
{context}

Question: {question}

Answer:
```

This strict prompt prevents the LLM from going beyond the retrieved context.

---

### 4.7 LLM — `pipeline/llm.py`

**Responsibility:** Connect to a locally-running Ollama model and return a LangChain runnable chain.

**Key function:** `build_llm_chain(model="mistral:7b") → Runnable`

**How it works:**
- Creates an `OllamaLLM` instance from `langchain_ollama`
- Composes it with the RAG prompt using LangChain's pipe operator: `RAG_PROMPT | llm`
- The resulting chain accepts `{"context": ..., "question": ...}` and returns the answer string
- Ollama must be running locally (it starts automatically if you have the Ollama app installed)

---

### 4.8 Pipeline Orchestrator — `pipeline/pipeline.py`

**Responsibility:** Wire all 7 stages together into a single `RAGPipeline` class that handles initialisation and query execution.

**Class:** `RAGPipeline(model, pdf_dir, vector_store_dir, top_k, force_ingest)`

**Initialisation sequence:**
1. Create `EmbeddingManager` (load/download the embedding model)
2. Open `VectorStore` (connect to ChromaDB)
3. If collection is empty **or** `force_ingest=True`:
   - Run `load_pdfs()` → `split_documents()` → `embed()` → `add_documents()`
4. Create `Retriever`
5. Call `build_llm_chain()` to connect to Ollama

**Query method:** `ask(question: str) → str`
1. `Retriever.retrieve(question)` — get top-K chunks
2. `build_context(retrieved)` — format into context string
3. `chain.invoke({context, question})` — generate and return the answer

---

## 5. Frontend (Web UI)

**Location:** `frontend/templates/index.html`  
**Server:** `app.py` (Flask)  
**API Endpoints:**

| Endpoint | Method | Description |
|----------|--------|-------------|
| `/` | GET | Serves the chatbot HTML page |
| `/api/chat` | POST | `{"question": "..."}` → `{"answer": "...", "sources": [...]}` |
| `/api/status` | GET | `{"ready": true, "chunks": 260}` — health check |

**UI Features:**
- Dark professional design with sidebar and status panel
- **Live status indicator** — polls `/api/status` every 5 seconds
- **Typing animation** while the LLM is generating
- **Source citations** with file name, page number, and a visual similarity score bar
- **Suggestion chips** for quick-start questions
- **New Conversation** button to clear the chat
- **Auto-resizing** textarea input
- Fully responsive (collapses sidebar on mobile)

---

## 6. Installation

### Prerequisites

| Tool | Purpose | Install |
|------|---------|---------|
| Python 3.10+ | Runtime | [python.org](https://python.org) |
| Ollama | Local LLM server | [ollama.com](https://ollama.com) |

### 1. Install Python dependencies

```bash
pip install langchain langchain-community langchain-core langchain-ollama
pip install sentence-transformers chromadb
pip install flask pypdf
```

### 2. Pull your Ollama model

```bash
ollama pull mistral:7b
```

Make sure Ollama is running (it should start automatically on Windows/Mac after installation).

### 3. Add your PDFs

Place all PDF files inside `data/pdf/`:
```
data/
└── pdf/
    ├── document1.pdf
    ├── document2.pdf
    └── ...
```

---

## 7. Running the Application

### Web UI (recommended)

```bash
python app.py
```

Then open **http://127.0.0.1:5000** in your browser.

### CLI (terminal chat)

```bash
python main.py
```

---

## 8. CLI Reference

Both `app.py` and `main.py` accept the same arguments:

| Flag | Default | Description |
|------|---------|-------------|
| `--model` | `mistral:7b` | Ollama model name to use |
| `--pdf_dir` | `./data` | Directory to scan for PDFs |
| `--store_dir` | `./data/vector_store` | ChromaDB persistence directory |
| `--top_k` | `5` | Number of chunks to retrieve per query |
| `--reingest` | `False` | Force re-embed all PDFs (use after adding new PDFs) |
| `--port` | `5000` | (app.py only) Flask port |
| `--host` | `127.0.0.1` | (app.py only) Flask host |

**Examples:**

```bash
# Use a different model
python app.py --model llama3

# Re-ingest after adding new PDFs
python app.py --reingest

# Retrieve more chunks for complex questions
python app.py --top_k 8

# Run on a custom port, accessible on the network
python app.py --host 0.0.0.0 --port 8080
```

---

## 9. How a Query Flows Through the System

Here is a step-by-step trace of what happens when you ask *"What is OSPF?"*:

```
1. User types "What is OSPF?" in the browser

2. JavaScript POSTs {"question": "What is OSPF?"} to /api/chat

3. Flask receives the request → calls pipeline.retriever.retrieve(question)

4. EmbeddingManager.embed(["What is OSPF?"])
   → produces a 384-dim vector, e.g. [0.12, -0.34, 0.88, ...]

5. VectorStore.query(query_vector, top_k=5)
   → ChromaDB scans ~260 stored chunk vectors using cosine similarity
   → returns the 5 most similar chunks

6. build_context(retrieved_docs)
   → formats chunks into a structured context string:
      [Source: 3.0 OSPF Protocol.pdf | Page: 0 | Score: 0.91]
      OSPF (Open Shortest Path First) is a link-state routing protocol...

7. chain.invoke({"context": "...", "question": "What is OSPF?"})
   → the RAG prompt is rendered with context + question
   → sent to Ollama (mistral:7b running locally)
   → LLM reads ONLY the provided context and generates an answer

8. Flask returns {"answer": "OSPF stands for...", "sources": [...]}

9. JavaScript renders the answer in the chat UI
   → sources collapse panel shows the 5 cited PDFs with score bars
```

Total latency: ~1–5 seconds depending on model size and hardware.

---

## 10. Configuration & Tuning

### Chunk Size vs. Retrieval Quality

| `chunk_size` | `chunk_overlap` | Effect |
|-------------|----------------|--------|
| 500 | 100 | Precise retrieval, less context per chunk |
| 1000 *(default)* | 200 *(default)* | Good balance |
| 2000 | 400 | More context per chunk, slower embedding |

### Top-K vs. Answer Quality

| `top_k` | Effect |
|---------|--------|
| 3 | Fast, focused on highest-similarity chunks |
| 5 *(default)* | Good balance |
| 8–10 | More context for complex multi-part questions |

### Score Threshold

The `score_threshold` parameter in `Retriever.retrieve()` filters out low-quality matches. Default is `0.0` (return all results). Set to `0.5` or higher to enforce relevance.

---

## 11. Supported Ollama Models

Any model available via `ollama pull` works. Recommended options:

| Model | Command | Notes |
|-------|---------|-------|
| Mistral 7B *(default)* | `ollama pull mistral:7b` | Best balance of speed and quality |
| LLaMA 3 8B | `ollama pull llama3` | Strong reasoning |
| Phi-3 Mini | `ollama pull phi3` | Very fast, good for lower-end hardware |
| Gemma 7B | `ollama pull gemma:7b` | Google's model, strong at factual Q&A |
| LLaMA 3 70B | `ollama pull llama3:70b` | Best quality, needs 48 GB+ RAM |

Switch models with `--model`:
```bash
python app.py --model phi3
```

---

## 12. Troubleshooting

### `ImportError: cannot import name 'PipelinePromptTemplate'`
Version mismatch between `langchain` and `langchain-core`. The pipeline uses `langchain_core.prompts` directly to avoid this. Ensure you have compatible versions:
```bash
pip install --upgrade langchain langchain-core langchain-community langchain-ollama
```

### Retriever returns empty results
- Check that the vector store was populated: the startup log shows *"X docs stored"*
- If count is 0, run with `--reingest`
- Ensure PDFs are in `data/pdf/` (not `data/` directly)

### Ollama connection error
- Make sure Ollama is running: open the Ollama desktop app or run `ollama serve`
- Confirm the model is pulled: `ollama list`

### Re-indexing after adding new PDFs
```bash
python app.py --reingest
```
This re-processes all PDFs and adds new embeddings. Note: existing embeddings are **not** removed automatically — to start fresh, delete `data/vector_store/` and run with `--reingest`.

### Slow responses
- Use a smaller model (`phi3`, `mistral:7b`)
- Reduce `--top_k` to 3
- The embedding model runs on CPU — first query may be slightly slower while it warms up
