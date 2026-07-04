from langchain_groq import ChatGroq
from dotenv import load_dotenv
import os

load_dotenv("../.env", override=True)

print(os.getenv("GROQ_API_KEY"))
from dotenv import find_dotenv

print(find_dotenv())

api=os.getenv("GROQ_API_KEY")
llm = ChatGroq(
    model="llama-3.1-8b-instant",
    temperature=0,
    api_key=api
)

def get_prediction(question):

    prompt = f"""
    Solve the following math problem.

    Question:
    {question}

    Return only the final numeric answer.
    """

    response = llm.invoke(prompt)

    return response.content