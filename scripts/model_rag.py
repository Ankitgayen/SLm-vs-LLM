from dotenv import load_dotenv

from langchain_google_genai import ChatGoogleGenerativeAI

from retriever import retrieve

load_dotenv()

llm = ChatGoogleGenerativeAI(
    model="gemini-2.5-flash",
    temperature=0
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