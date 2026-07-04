from dotenv import load_dotenv

from langchain_groq import ChatGroq
import os
from retriever import retrieve

load_dotenv("../.env", override=True)

api=os.getenv("GROQ_API_KEY")
llm = ChatGroq(
    model="llama-3.1-8b-instant",
    temperature=0,
    api_key=api
)


def get_prediction(question):

    docs = retrieve(question)

    context = "\n\n".join(
        [doc.page_content for doc in docs]
    )

    prompt = f"""
You are given solved examples of similar mathematical problems.

==========================
Solved Examples
==========================

{context}

==========================
New Question
==========================

{question}

Use the solved examples only as guidance.

Think step by step.

Return your answer exactly in this format:

FINAL_ANSWER: <number>

Do not explain.
"""

    response = llm.invoke(prompt)

    return response.content