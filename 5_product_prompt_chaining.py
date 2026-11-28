"""Extract relevant catalog items, retrieve their details, then answer the customer."""

from ollama_common import (
    append_missing_catalog_items,
    complete,
    extract_products,
    format_product_details,
)


def answer_customer(question: str) -> tuple[dict[str, list[str]], str]:
    selection = extract_products(question)
    product_details = format_product_details(selection)
    response = complete(
        [
            {
                "role": "system",
                "content": (
                    "You are a friendly electronics-store customer-service assistant. "
                    "Answer every part using only the supplied product information. "
                    "When asked which products are available, list every matching "
                    "product by name and price. Keep details brief and ask one useful "
                    "follow-up question. If the information is empty, say you could "
                    "not find a matching catalog item."
                ),
            },
            {
                "role": "user",
                "content": f"Customer query: {question}\nProduct information: {product_details}",
            },
        ],
        max_tokens=350,
    )
    return selection, append_missing_catalog_items(response, selection)


def main() -> None:
    questions = [
        "Tell me about the SmartX ProPhone and the FotoSnap DSLR Camera. Also, what TVs do you have?",
        "My router isn't working.",
    ]
    for question in questions:
        selected, answer = answer_customer(question)
        print(f"Customer: {question}")
        print("Selected catalog items:", selected)
        print("Assistant:", answer, "\n")


if __name__ == "__main__":
    main()
