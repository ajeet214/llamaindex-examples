from llama_index.core.bridge.pydantic import BaseModel, Field
from llama_index.llms.ollama import Ollama
from llama_index.core.llms import ChatMessage


class Song(BaseModel):

    name: str = Field(description="title name of the song")
    artist: str = Field(description="name of the singer who sang the song")


llm = Ollama(
    model="llama3.2:latest",
    request_timeout=120.0,
    # Manually set the context window to limit memory usage
    context_window=8000,
)

sllm = llm.as_structured_llm(Song)

response = sllm.chat([ChatMessage(role="user", content="Name a random famous song")])
print(response.message.content)
