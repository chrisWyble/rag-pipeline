PRICES = {
    "gpt-4o-mini": {
        "input": 0.00015 / 1000,
        "output": 0.0006 / 1000
    }
}

def estimate_cost(model, usage):
    return (
        usage.prompt_tokens * PRICES[model]["input"] +
        usage.completion_tokens * PRICES[model]["output"]
    )
