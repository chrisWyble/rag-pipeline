import json
import time
from pathlib import Path

from rag.generate import generate_answer

# Resolve project root dynamically
PROJECT_ROOT = Path(__file__).resolve().parents[1]
EVAL_FILE = PROJECT_ROOT  / "eval" / "eval_cases.json"
print(EVAL_FILE)

def run_eval():
    if not EVAL_FILE.exists():
        raise FileNotFoundError(f"Eval file not found: {EVAL_FILE}")

    with EVAL_FILE.open("r", encoding="utf-8") as f:
        cases = json.load(f)

    print(f"Loaded {len(cases)} eval cases")

    passed = 0

    for idx, case in enumerate(cases, start=1):
        print("\n==============================")
        print(f"Case {idx}")

        question = case["question"]

        start = time.time()
        answer = generate_answer(question)
        latency = round(time.time() - start, 2)

        print("Q:", question)
        print("A:", answer)
        print("Latency:", latency, "sec")

        if case.get("expect_refusal"):
            if "don’t have enough information" in answer.lower() or \
               "don't have enough information" in answer.lower():
                passed += 1
            else:
                print("❌ Expected refusal")
        else:
            keywords = case["expected_contains"]
            if any(k.lower() in answer.lower() for k in keywords):
                passed += 1
            else:
                print("❌ Expected keywords not found:", keywords)

    print("\n==============================")
    print(f"✅ Passed {passed}/{len(cases)} cases")


if __name__ == "__main__":
    run_eval()
