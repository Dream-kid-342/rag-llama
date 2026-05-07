"""
pipeline/loader.py
------------------
Responsible for discovering and loading PDF files from a directory.
"""

from pathlib import Path
from typing import List, Any

from langchain_community.document_loaders import PyPDFLoader

from .utils import print_section


def load_pdfs(pdf_dir: str) -> List[Any]:
    """
    Recursively find and load every PDF under *pdf_dir*.

    Each document page gets two extra metadata fields:
        source_file : filename only (not the full path)
        file_type   : 'pdf'

    Returns a flat list of LangChain Document objects (one per page).
    """
    pdf_dir = Path(pdf_dir)
    pdf_files = list(pdf_dir.glob("**/*.pdf"))
    print_section("Loader", f"Found {len(pdf_files)} PDF file(s) in '{pdf_dir}'")

    all_docs: List[Any] = []
    for pdf_file in pdf_files:
        print_section("Loader", f"Loading: {pdf_file.name}")
        try:
            loader = PyPDFLoader(str(pdf_file))
            documents = loader.load()
            for doc in documents:
                doc.metadata["source_file"] = pdf_file.name
                doc.metadata["file_type"] = "pdf"
            all_docs.extend(documents)
        except Exception as exc:
            print_section("Loader", f"[!] Error loading '{pdf_file.name}': {exc}")

    print_section("Loader", f"Total pages loaded: {len(all_docs)}")
    return all_docs
