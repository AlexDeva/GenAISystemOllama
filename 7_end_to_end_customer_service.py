"""Run catalog lookup, customer response generation, and response evaluation."""

import argparse

from ollama_common import (
    append_missing_catalog_items,
    complete,
    extract_products,
    format_product_details,
)


def process_user_message(question: str) -> tuple[str, dict[str, list[str]], str]:
    selection = extract_products(question)
    product_details = format_product_details(selection)
    answer = complete(
        [
            {
                "role": "system",
                "content": (
                    "You are a helpful electronics-store assistant. Answer clearly "
                    "and accurately using only the supplied catalog details. Do not "
                    "invent products or product specifications. Answer every part of "
                    "the question. For category availability, list every matching "
                    "product by name and price; do not repeat all metadata."
                ),
            },
            {
                "role": "user",
                "content": f"Customer query: {question}\nRelevant catalog details:\n{product_details}",
            },
        ],
        max_tokens=300,
    )
    answer = append_missing_catalog_items(answer, selection)
    evaluation = complete(
        [
            {
                "role": "system",
                "content": (
                    "Check whether the answer addresses the question and uses only "
                    "the supplied product facts. Respond with Y or N only."
                ),
            },
            {
                "role": "user",
                "content": (
                    f"Question: {question}\nCatalog details: {product_details}\n"
                    f"Answer: {answer}"
                ),
            },
        ],
        max_tokens=5,
    ).strip().upper()
    if not evaluation.startswith(("Y", "N")):
        raise ValueError(f"Unexpected answer evaluation: {evaluation}")
    return answer, selection, evaluation[0]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--interactive",
        action="store_true",
        help="Continue accepting customer messages until an empty line is entered.",
    )
    args = parser.parse_args()
    questions = (
        []
        if args.interactive
        else [
            "Tell me about the SmartX ProPhone and FotoSnap DSLR Camera. "
            "What TVs do you offer?"
        ]
    )
    while True:
        if args.interactive:
            try:
                question = input("Customer (Enter to quit): ").strip()
            except EOFError:
                break
            if not question:
                break
        else:
            question = questions[0]
            questions.clear()

        answer, selection, evaluation = process_user_message(question)
        print("Selected products:", selection)
        print("Assistant:", answer)
        print("Response quality check:", evaluation)
        if not args.interactive:
            break


if __name__ == "__main__":
    main()
