from llama_index.llms.ollama import Ollama

llm = Ollama(
    model="llama3.2:latest",
    request_timeout=120.0,
    # Manually set the context window to limit memory usage
    context_window=8000,
)

response = llm.stream_complete("Who is Paul Graham?")

for r in response:
    print(r.delta, end="")