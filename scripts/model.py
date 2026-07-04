from langchain_google_genai import ChatGoogleGenerativeAI
from dotenv import load_dotenv
import os

load_dotenv()

llm = ChatGoogleGenerativeAI(
    model="gemini-2.5-flash",
    temperature=0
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