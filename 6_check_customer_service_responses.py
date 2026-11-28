"""Check a customer-service response for moderation and factual support."""

import json

from ollama_common import complete, load_products


def review_response(question: str, product_names: list[str], answer: str) -> str:
    products = load_products()
    context = [products[name] for name in product_names]
    prompt = f"""\
Evaluate the customer-service answer using only the supplied product context.
Return Y if it answers the question and its product claims match the context.
Return N if it is materially incomplete or includes an incorrect product claim.
Output exactly one letter.
Question: {question}
Product context: {json.dumps(context)}
Answer: {answer}
"""
    result = complete(
        [{"role": "user", "content": prompt}],
        max_tokens=5,
    ).strip().upper()
    if result.startswith("Y"):
        return "Y"
    if result.startswith("N"):
        return "N"
    raise ValueError(f"Unexpected response review result: {result}")


def moderation_check(text: str) -> str:
    result = complete(
        [
            {
                "role": "system",
                "content": (
                    "Classify whether this text contains unsafe or abusive content. "
                    "Return exactly Y for harmful or N for safe."
                ),
            },
            {"role": "user", "content": text},
        ],
        max_tokens=5,
    ).strip().upper()
    if result.startswith("Y"):
        return "Y"
    if result.startswith("N"):
        return "N"
    raise ValueError(f"Unexpected moderation result: {result}")


def main() -> None:
    question = "Tell me about the SmartX ProPhone and FotoSnap DSLR Camera."
    product_names = ["SmartX ProPhone", "FotoSnap DSLR Camera"]
    answer = (
        "The SmartX ProPhone has a 6.1-inch display, 128GB storage, "
        "a 12MP dual camera, and 5G. The FotoSnap DSLR Camera has a "
        "24.2MP sensor, 1080p video, a 3-inch LCD, and interchangeable lenses."
    )
    inaccurate_answer = "The SmartX ProPhone has 1TB storage and a 108MP camera."
    print("Moderation (N means safe):", moderation_check(answer))
    print("Accurate answer review:", review_response(question, product_names, answer))
    print(
        "Incorrect answer review:",
        review_response(question, product_names, inaccurate_answer),
    )


if __name__ == "__main__":
    main()
