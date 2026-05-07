"""
pipeline/pipeline.py
--------------------
RAGPipeline — the main orchestrator that wires together all pipeline stages:
    Loader → Splitter → EmbeddingManager → VectorStore → Retriever
    → Augmentation → LLM
"""

from .loader import load_pdfs
from .splitter import split_documents
from .embeddings import EmbeddingManager
from .vector_store import VectorStore
from .retriever import Retriever
from .augmentation import build_context
from .llm import build_llm_chain
from .utils import print_banner, print_section


class RAGPipeline:
    """
    End-to-end Retrieval-Augmented Generation pipeline.

    On first run (or when *force_ingest=True*) the pipeline:
        1. Loads all PDFs from *pdf_dir*
        2. Splits them into chunks
        3. Generates embeddings
        4. Persists everything to ChromaDB

    On subsequent runs the stored vectors are reused automatically.

    Args:
        model          : Ollama model name (e.g. 'mistral:7b', 'llama3')
        pdf_dir        : directory containing PDF files to ingest
        vector_store_dir: ChromaDB persistence directory
        top_k          : number of chunks to retrieve per query
        force_ingest   : if True, re-embed and re-store PDFs even if the
                         collection already has documents
    """

    def __init__(
        self,
        model: str = "mistral:7b",
        pdf_dir: str = "./data",
        vector_store_dir: str = "./data/vector_store",
        top_k: int = 5,
        force_ingest: bool = False,
    ):
        print_banner("RAG Pipeline Initialising")

        # Stage 1: Embeddings
        self.embedding_manager = EmbeddingManager(model_dir="./models")

        # Stage 2: Vector Store
        self.vector_store = VectorStore(persist_dir=vector_store_dir)

        # Stage 3: Ingest PDFs if needed
        if self.vector_store.collection.count() == 0 or force_ingest:
            print_section("Pipeline", "Ingesting PDFs ...")
            docs = load_pdfs(pdf_dir)
            chunks = split_documents(docs)
            embeddings = self.embedding_manager.embed(
                [c.page_content for c in chunks]
            )
            self.vector_store.add_documents(chunks, embeddings)
        else:
            count = self.vector_store.collection.count()
            print_section(
                "Pipeline",
                f"Using existing vector store ({count} chunks). "
                "Pass --reingest to re-ingest PDFs.",
            )

        # Stage 4: Retriever
        self.retriever = Retriever(self.vector_store, self.embedding_manager)
        self.top_k = top_k

        # Stage 5: LLM chain
        self.chain = build_llm_chain(model)

        print_section("Pipeline", "Ready. Ask me anything!\n")

    def ask(self, question: str) -> str:
        """
        Run a full RAG query and return the generated answer.

        Steps:
            1. Retrieve top-K relevant chunks for *question*
            2. Build a context string from those chunks
            3. Invoke the LLM with the prompt + context
        """
        # 1. Retrieve
        retrieved = self.retriever.retrieve(question, top_k=self.top_k)

        # 2. Augment
        context = build_context(retrieved)

        # 3. Generate
        print_section("LLM", "Generating answer ...")
        answer = self.chain.invoke({"context": context, "question": question})
        return answer
