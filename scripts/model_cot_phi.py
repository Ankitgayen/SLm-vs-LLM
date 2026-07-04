from langchain_groq import ChatGroq
from dotenv import load_dotenv
import os

load_dotenv("../.env", override=True)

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

    Let's think step by step.

    After completing your reasoning, write the final answer on a new line in the format:

    FINAL_ANSWER: <number>

    Example output:
    Janet sells 16 - 3 - 4 = 9 eggs.

    9 * 2 = 18

    FINAL_ANSWER: 18

    """

    response = llm.invoke(prompt)


    return response.content