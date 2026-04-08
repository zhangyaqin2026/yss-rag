from langchain_ollama import ChatOllama, OllamaEmbeddings

def get_llm():
    return ChatOllama(
        model="qwen:7b",  # 确保你在终端执行过 ollama pull qwen:7b
        base_url="http://localhost:11434", # 直接走本地端口，不走pip代理
        temperature=0.1,
    )

def get_embeddings():
    return OllamaEmbeddings(
        model="nomic-embed-text:latest",
        base_url="http://localhost:11434",
    )