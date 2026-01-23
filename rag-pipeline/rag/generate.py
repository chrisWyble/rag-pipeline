import os
from typing import List

from dotenv import load_dotenv
from openai import OpenAI

from index.retrieve import retrieve


# ---------- Config ----------
MODEL = "gpt-4o-mini"  # cheapest reasoning model
TOP_K = 4
# ---------------------------

load_dotenv()
client = OpenAI(api_key=os.getenv("OPENAI_API_KEY"))


def build_context(chunks: List[dict]) -> str:
    context_blocks = []

    for c in chunks:
        block = f"""
            Source: {c['source']}
            Content:
            {c['text']}
            """
        context_blocks.append(block.strip())

    return "\n\n---\n\n".join(context_blocks)


def generate_answer(question: str) -> str:
    retrieved_chunks = retrieve(question, top_k=TOP_K)

    context = build_context(retrieved_chunks)

    system_prompt = (
        "You are a helpful assistant answering questions using ONLY the provided context.\n"
        "If the answer cannot be found in the context, say:\n"
        "\"I don’t have enough information to answer that.\"\n\n"
        "Do not use outside knowledge.\n"
        "Do not make assumptions.\n"
        "Be concise and factual."
    )

    user_prompt = f"""
Context:
{context}

Question:
{question}
"""

    response = client.chat.completions.create(
        model=MODEL,
        messages=[
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_prompt},
        ],
        temperature=0.2
    )

    return response.choices[0].message.content.strip()


if __name__ == "__main__":
    question = "What time does MoMA close on Fridays?"
    answer = generate_answer(question)

    print("\nAnswer:\n")
    print(answer)
