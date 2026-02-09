import json
import time
from rag.generate import generate_answer

EVAL_FILE = "data/eval/eval_cases.json"


def run_eval():
    with open(EVAL_FILE, "r", encoding="utf-8") as f:
        cases = json.load(f)

    passed = 0

    for case in cases:
        start = time.time()
        answer = generate_answer(case["question"])
        latency = round(time.time() - start, 2)

        print("\n-------------------------")
        print("Q:", case["question"])
        print("A:", answer)
        print("Latency:", latency, "sec")

        if case.get("expect_refusal"):
            if "don’t have enough information" in answer.lower():
                passed += 1
            else:
                print("❌ Expected refusal")
        else:
            if any(k.lower() in answer.lower() for k in case["expected_contains"]):
                passed += 1
            else:
                print("❌ Expected keywords not found")

    print(f"\n✅ Passed {passed}/{len(cases)} cases")


if __name__ == "__main__":
    run_eval()
