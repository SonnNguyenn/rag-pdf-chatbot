import os

from openai import OpenAI
from dotenv import load_dotenv

load_dotenv()

client = OpenAI(
    api_key=os.getenv("OPENAI_API_KEY")
)


def generate_answer(question, context):

    prompt = f"""
    Answer the user's question using ONLY
    the provided context.

    If the answer is not available in the
    context, say you don't know.

    Context:
    {context}

    Question:
    {question}
    """

    response = client.responses.create(
        model="gpt-4.1-mini",
        input=prompt
    )

    return response.output_text