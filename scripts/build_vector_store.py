import os
import pandas as pd

from langchain_core.documents import Document
from langchain_community.vectorstores import FAISS
from langchain_ollama import OllamaEmbeddings

print("Loading knowledge base...")

df = pd.read_csv("../data/processed/rag_knowledge_base.csv")

documents = []

for _, row in df.iterrows():

    documents.append(
        Document(
            page_content=f"""
Question:
{row['question']}

Solution:
{row['answer']}
""",
            metadata={
                "question": row["question"],
                "answer": row["answer"]
            }
        )
    )

print(f"Loaded {len(documents)} documents")

print("Loading Ollama Embeddings...")

embeddings = OllamaEmbeddings(
    model="nomic-embed-text:latest"
)

print("Creating FAISS Vector Store...")

vector_store = FAISS.from_documents(
    documents=documents,
    embedding=embeddings
)

os.makedirs("../data/faiss_db", exist_ok=True)

vector_store.save_local("../data/faiss_db")

print("=" * 50)
print("FAISS Vector Store Created Successfully")
print(f"Indexed {len(documents)} documents")
print("=" * 50)