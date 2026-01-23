import time
from rag.generate import generate_answer

def keyword_recall(answer: str, keywords: list[str]) -> float:
    hits = sum(1 for k in keywords if k.lower() in answer.lower())
    return hits / len(keywords)

def run_eval(eval_data):
    results = []

    for item in eval_data:
        start = time.time()
        answer = generate_answer(item["question"])
        latency = time.time() - start

        recall = keyword_recall(answer, item["expected_keywords"])

        results.append({
            "question": item["question"],
            "recall": recall,
            "latency_sec": round(latency, 2)
        })

    return results
