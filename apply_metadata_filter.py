from llama_index.core.schema import TextNode
from llama_index.core.vector_stores import (
    MetadataFilter,
    MetadataFilters,
    FilterOperator,
)
from llama_index.core import VectorStoreIndex, Settings
from llama_index.embeddings.ollama import OllamaEmbedding

embed_model = OllamaEmbedding(
        model_name="llama3.2",
        base_url="http://localhost:11434"
    )

# 2) Tell LlamaIndex to use this embedder globally
Settings.embed_model = embed_model

node_01 = TextNode(
    text="This document has None in the metadata",
    id_="node_01",
    metadata={"start_date": "None"},
)
node_02 = TextNode(
    text="This document has start date in the metadata",
    id_="node_02",
    metadata={"start_date": "20/03/2023"},
)

doc_index = VectorStoreIndex([node_01, node_02])

# Debug: Check what's actually stored
print("Index nodes:\n", [node.metadata for node in doc_index.docstore.docs.values()])

filter_null_start_date = MetadataFilter(key="start_date", operator=FilterOperator.EQ, value="None")
filters = MetadataFilters(filters=[filter_null_start_date])
retriever = doc_index.as_retriever(filters=filters, similarity_top_k=1)
nodes = retriever.retrieve("this")

print("Retrieved nodes:\n", [(node.node_id, node.metadata) for node in nodes])
