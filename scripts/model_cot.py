from langchain_google_genai import ChatGoogleGenerativeAI
from dotenv import load_dotenv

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