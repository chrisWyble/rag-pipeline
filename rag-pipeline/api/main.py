import time
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel

from rag.generate import generate_answer

app = FastAPI(title="RAG API", version="1.0")


class QuestionRequest(BaseModel):
    question: str


class AnswerResponse(BaseModel):
    answer: str
    latency_seconds: float


@app.post("/query", response_model=AnswerResponse)
def query_rag(request: QuestionRequest):
    if not request.question.strip():
        raise HTTPException(status_code=400, detail="Question cannot be empty")

    start = time.time()
    answer = generate_answer(request.question)
    latency = time.time() - start

    return AnswerResponse(
        answer=answer,
        latency_seconds=round(latency, 3)
    )
