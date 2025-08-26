"""
uv add llama-index-llms-ollama

End-to-end example: Use Ollama embeddings with LlamaIndex VectorStoreIndex.

Prereqs:
  - Ollama running locally: `ollama serve`
  - Model pulled: e.g. `ollama pull llama3.2` or an embedding model such as
    `ollama pull mxbai-embed-large` or `ollama pull nomic-embed-text`
  - Python deps: `uv add llama-index llama-index-embeddings-ollama` (or pip)

Notes:
  - For best retrieval performance, prefer an embedding-focused model
    (e.g., "mxbai-embed-large" or "nomic-embed-text") over a chat model.
"""

from __future__ import annotations

from typing import List
from llama_index.core import VectorStoreIndex, Document, Settings
from llama_index.embeddings.ollama import OllamaEmbedding
from llama_index.llms.ollama import Ollama


def build_index_with_ollama_embed(docs: List[Document]) -> VectorStoreIndex:
    """
    Build a VectorStoreIndex using an Ollama embedding model.

    Args:
        docs: List of LlamaIndex Document objects to index.

    Returns:
        A VectorStoreIndex ready for retrieval and querying.
    """
    # 1) Plug in your Ollama embedding model (you can swap the model_name)
    # For general demos: "llama3.2"
    # For better retrieval: "mxbai-embed-large" or "nomic-embed-text"
    embed_model = OllamaEmbedding(
        model_name="llama3.2",
        base_url="http://localhost:11434",
        # Extra inference params (usually unnecessary for embeddings)
        ollama_additional_kwargs={"mirostat": 0},
    )

    # 2) Tell LlamaIndex to use this embedder globally
    Settings.embed_model = embed_model

    # Tell LlamaIndex to use Ollama for LLM calls (instead of OpenAI)
    Settings.llm = Ollama(
        model="llama3.2",  # or "llama3.1", etc.
        base_url="http://localhost:11434",
        request_timeout=120.0,
    )

    # 3) Build the index from your documents
    index = VectorStoreIndex.from_documents(docs)
    return index


def main() -> None:
    """Create an index, run a retrieval-style query, and print results."""
    # Sample corpus
    documents = [
        Document(text="Paris is the capital of France and known for the Eiffel Tower."),
        Document(text="Bangkok is the capital of Thailand, famous for its vibrant street life."),
        Document(text="Hanoi is the capital of Vietnam, known for its rich history."),
        Document(text="The sky appears blue due to Rayleigh scattering of sunlight."),
    ]

    # Build index
    index = build_index_with_ollama_embed(documents)

    # Create a retriever / query engine
    # Top-k controls how many nodes are returned; adjust as needed
    query_engine = index.as_query_engine(similarity_top_k=2)

    # Ask something semantically relevant
    query = "Which city is the capital of Vietnam?"
    response = query_engine.query(query)
    print(f"\nQuery: {query}\n")
    print("Answer:")
    print(response)

    # If you want to inspect which chunks were retrieved:
    # (Available when using response.source_nodes)
    print("\nRetrieved source nodes (top-2):")
    for i, node in enumerate(response.source_nodes[:2], start=1):
        print(f"\n[{i}] Score={node.score:.4f}")
        print(node.text)


if __name__ == "__main__":
    main()
