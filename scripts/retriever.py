from langchain_community.vectorstores import FAISS
from langchain_ollama import OllamaEmbeddings

# Load embedding model
embeddings = OllamaEmbeddings(
    model="nomic-embed-text:latest"
)

# Load FAISS vector store
vector_store = FAISS.load_local(
    "../data/faiss_db",
    embeddings,
    allow_dangerous_deserialization=True
)

# Create retriever
retriever = vector_store.as_retriever(
    search_kwargs={"k": 3}
)


def retrieve(question: str):
    """
    Retrieve top-k similar solved examples.
    """
    return retriever.invoke(question)