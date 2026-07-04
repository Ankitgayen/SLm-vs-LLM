from langchain_chroma import Chroma
from langchain_ollama import OllamaEmbeddings

print("Loading embeddings...")

embeddings = OllamaEmbeddings(
    model="nomic-embed-text:latest"
)

print("Loading Chroma...")

vector_store = Chroma(
    persist_directory="../data/chroma_db",
    embedding_function=embeddings
)

print("Counting documents...")

print(vector_store._collection.count())