import os

from dotenv import load_dotenv
from langchain_ollama import ChatOllama, OllamaEmbeddings

load_dotenv()

base_url = os.getenv("OLLAMA_BASE_URL", "http://localhost:11434")

llm = ChatOllama(
    model="qwen2.5:14b",
    base_url=base_url,
    temperature=0,
    num_ctx=8192,
)

embeddings = OllamaEmbeddings(
    model="nomic-embed-text",
    base_url=base_url,
)

response = llm.invoke("Привет! Ответь коротко: готов к прохождению курса по LangChain?")
print("LLM:", response.content)

vec = embeddings.embed_query("Проверка локальных эмбеддингов")
print("Длина вектора эмбеддинга:", len(vec))
