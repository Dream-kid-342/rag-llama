"""
main.py
-------
Entry point for the RAG pipeline.

Usage:
    python main.py                          # mistral:7b (default)
    python main.py --model llama3
    python main.py --model phi3 --top_k 8
    python main.py --reingest               # force re-ingest of PDFs
"""

import argparse
from pipeline import RAGPipeline


def parse_args():
    parser = argparse.ArgumentParser(description="RAG Pipeline — Ollama + ChromaDB")
    parser.add_argument(
        "--model", default="mistral:7b",
        help="Ollama model name (default: mistral:7b)",
    )
    parser.add_argument(
        "--pdf_dir", default="./data",
        help="Directory containing PDFs to ingest (default: ./data)",
    )
    parser.add_argument(
        "--store_dir", default="./data/vector_store",
        help="ChromaDB persistence directory (default: ./data/vector_store)",
    )
    parser.add_argument(
        "--top_k", type=int, default=5,
        help="Number of chunks to retrieve per query (default: 5)",
    )
    parser.add_argument(
        "--reingest", action="store_true",
        help="Force re-ingest PDFs even if vector store already has documents",
    )
    return parser.parse_args()


def main():
    args = parse_args()

    pipeline = RAGPipeline(
        model=args.model,
        pdf_dir=args.pdf_dir,
        vector_store_dir=args.store_dir,
        top_k=args.top_k,
        force_ingest=args.reingest,
    )

    print("=" * 60)
    print(f"  Model : {args.model}")
    print(f"  Top-K : {args.top_k}")
    print("  Type 'exit' or 'quit' to stop.")
    print("=" * 60 + "\n")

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

        answer = pipeline.ask(question)
        print(f"\nAssistant: {answer}\n")
        print("-" * 60)


if __name__ == "__main__":
    main()
