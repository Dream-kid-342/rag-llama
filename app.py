"""
app.py
------
Flask web server — exposes the RAG pipeline as a chatbot API
and serves the frontend UI.

Run:
    python app.py
    python app.py --model mistral:7b --port 5000 --reingest
"""

import argparse
import threading
import logging
from flask import Flask, request, jsonify, render_template

from pipeline import RAGPipeline

app = Flask(__name__, template_folder="frontend/templates")

# Suppress basic Flask/Werkzeug logging for a cleaner terminal
log = logging.getLogger('werkzeug')
log.setLevel(logging.ERROR)

# Global pipeline instance (initialised once at startup)
_pipeline: RAGPipeline | None = None
_pipeline_lock = threading.Lock()


# ── Routes ────────────────────────────────────────────────────────────────────

@app.route("/")
def index():
    """Serve the chatbot UI."""
    return render_template("index.html")


@app.route("/api/chat", methods=["POST"])
def chat():
    """
    POST /api/chat
    Body (JSON): { "question": "What is OSPF?" }
    Response:    { "answer": "...", "sources": [...] }
    """
    data = request.get_json(silent=True)
    if not data or not data.get("question", "").strip():
        return jsonify({"error": "No question provided"}), 400

    question = data["question"].strip()

    with _pipeline_lock:
        if _pipeline is None:
            return jsonify({"error": "Pipeline not ready yet"}), 503

        # Retrieve so we can return source metadata to the UI
        retrieved = _pipeline.retriever.retrieve(question, top_k=_pipeline.top_k)

    from pipeline.augmentation import build_context
    context = build_context(retrieved)

    from pipeline.utils import print_section
    print_section("LLM", "Generating answer ...")
    answer = _pipeline.chain.invoke({"context": context, "question": question})
    print_section("LLM", f"Generated Answer:\n{answer}\n")

    sources = [
        {
            "file": doc["metadata"].get("source_file", "unknown"),
            "page": doc["metadata"].get("page", "?"),
            "score": round(doc["similarity_score"], 3),
        }
        for doc in retrieved
    ]

    return jsonify({"answer": answer, "sources": sources})


@app.route("/api/status")
def status():
    """Health-check endpoint — lets the frontend know the pipeline is ready."""
    ready = _pipeline is not None
    count = _pipeline.vector_store.collection.count() if ready else 0
    return jsonify({"ready": ready, "chunks": count})


# ── Entry point ───────────────────────────────────────────────────────────────

def parse_args():
    parser = argparse.ArgumentParser(description="RAG Chatbot — Flask + Ollama")
    parser.add_argument("--model",     default="mistral:7b",          help="Ollama model (default: mistral:7b)")
    parser.add_argument("--pdf_dir",   default="./data",               help="PDF directory (default: ./data)")
    parser.add_argument("--store_dir", default="./data/vector_store",  help="ChromaDB directory")
    parser.add_argument("--top_k",     type=int, default=5,            help="Chunks to retrieve (default: 5)")
    parser.add_argument("--reingest",  action="store_true",            help="Force re-ingest PDFs")
    parser.add_argument("--port",      type=int, default=5000,         help="Port (default: 5000)")
    parser.add_argument("--host",      default="127.0.0.1",            help="Host (default: 127.0.0.1)")
    return parser.parse_args()


def init_pipeline(args):
    global _pipeline
    _pipeline = RAGPipeline(
        model=args.model,
        pdf_dir=args.pdf_dir,
        vector_store_dir=args.store_dir,
        top_k=args.top_k,
        force_ingest=args.reingest,
    )


if __name__ == "__main__":
    args = parse_args()

    # Initialise the pipeline before starting Flask
    init_pipeline(args)

    print(f"\n  Server starting at http://{args.host}:{args.port}")
    print("  Open your browser and start chatting!\n")

    app.run(host=args.host, port=args.port, debug=False)
