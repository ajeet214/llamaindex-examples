""""
uv add llama-index-embeddings-ollama

note:
The mirostat parameter is mainly for generation control, not embeddings — you can omit it for embeddings unless you want deterministic behavior.
"""

from llama_index.embeddings.ollama import OllamaEmbedding

# Initialize Ollama embedding client
ollama_embedding = OllamaEmbedding(
    model_name="llama3.2",
    base_url="http://localhost:11434",
    ollama_additional_kwargs={"mirostat": 0},
)

# Get embeddings for multiple passages
pass_embedding = ollama_embedding.get_text_embedding_batch(
    ["This is a passage!", "This is another passage"],
    show_progress=True  # Shows tqdm-style progress bar
)
print(pass_embedding)

# Get embedding for a query (used in retrieval / similarity search)
query_embedding = ollama_embedding.get_query_embedding("Where is blue?")
print(query_embedding)
