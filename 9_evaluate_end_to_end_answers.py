"""Generate and evaluate a catalog-grounded answer using two evaluation rubrics."""

import re

from ollama_common import (
    append_missing_catalog_items,
    complete,
    extract_products,
    format_product_details,
)


QUESTION = (
    "Tell me about the SmartX ProPhone and FotoSnap DSLR Camera. "
    "What TV products do you offer?"
)


def generate_answer(question: str) -> tuple[str, str]:
    selection = extract_products(question)
    context = format_product_details(selection)
    answer = complete(
        [
            {
                "role": "system",
                "content": (
                    "Answer the customer in a friendly, concise way using only the "
                    "product information provided. Address every product/category "
                    "asked about. For category requests, list each matching product "
                    "by name and price, without repeating all metadata. Do not make "
                    "unsupported claims."
                ),
            },
            {
                "role": "user",
                "content": f"Customer question: {question}\nProduct information:\n{context}",
            },
        ],
        max_tokens=300,
    )
    return context, append_missing_catalog_items(answer, selection)


def evaluate_against_context(question: str, context: str, answer: str) -> str:
    return complete(
        [
            {
                "role": "system",
                "content": (
                    "Evaluate factual grounding and question coverage. Respond with "
                    "Y only if the answer is based on the provided context and "
                    "addresses the request; otherwise respond N. Add no explanation."
                ),
            },
            {
                "role": "user",
                "content": (
                    f"Question: {question}\nContext: {context}\nAnswer: {answer}"
                ),
            },
        ],
        max_tokens=5,
    )


def evaluate_against_ideal(answer: str) -> str:
    rubric = """\
The ideal answer should correctly describe the SmartX ProPhone (128GB storage,
12MP dual camera, 5G, 6.1-inch display; $899.99), FotoSnap DSLR Camera
(24.2MP sensor, 1080p video, 3-inch LCD, interchangeable lenses; $599.99), and
the catalog's TV/home-theater products without inventing features or prices.
Return one label: A if the response is a consistent subset, B if it is a
consistent superset, C if it gives the same facts, D if it contradicts a fact,
or E if differences do not affect factuality. Output one letter only.
"""
    result = complete(
        [
            {"role": "system", "content": rubric},
            {"role": "user", "content": f"Customer-service answer:\n{answer}"},
        ],
        max_tokens=5,
    )
    match = re.search(r"\b[A-E]\b", result.upper())
    if not match:
        raise ValueError(f"Unexpected ideal-answer evaluation: {result}")
    return match.group()


def main() -> None:
    context, answer = generate_answer(QUESTION)
    print("Question:", QUESTION)
    print("\nRetrieved product context:\n", context)
    print("\nAssistant answer:\n", answer)
    print("\nContext/coverage evaluation:", evaluate_against_context(QUESTION, context, answer))
    print("Ideal-answer comparison:", evaluate_against_ideal(answer))


if __name__ == "__main__":
    main()
