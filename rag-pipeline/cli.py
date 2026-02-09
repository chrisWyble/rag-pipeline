import sys
import time

from rag.generate import generate_answer


def main():
    if len(sys.argv) < 2:
        print("Usage: python cli.py \"your question here\"")
        sys.exit(1)

    question = " ".join(sys.argv[1:])

    start = time.time()
    answer = generate_answer(question)
    latency = time.time() - start

    print("\nQuestion:")
    print(question)

    print("\nAnswer:")
    print(answer)

    print(f"\nLatency: {latency:.2f}s")


if __name__ == "__main__":
    main()
