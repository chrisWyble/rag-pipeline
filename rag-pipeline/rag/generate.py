import os
from typing import List

from dotenv import load_dotenv

from index.retrieve import retrieve
from rag.llm import chat
from rag.cost import estimate_cost

# ---------- Config ----------
MODEL = "gpt-4o-mini"  # cheap + strong
TOP_K = 4
# ---------------------------

load_dotenv()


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

    messages = [
        {"role": "system", "content": system_prompt},
        {"role": "user", "content": user_prompt},
    ]

    answer, usage = chat(
        messages=messages,
        model=MODEL,
        temperature=0.2
    )

    cost = estimate_cost(MODEL, usage)

    print(f"Cost: ${cost:.6f}")
    print(f"Tokens: {usage.total_tokens}")

    return answer


if __name__ == "__main__":
    question = "Who is Jin Sun?"
    answer = generate_answer(question)

    print("\nAnswer:\n")
    print(answer)
