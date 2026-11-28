"""Demonstrate structured product reasoning without exposing private reasoning."""

from ollama_common import complete


PRODUCTS = """\
- TechPro Ultrabook: $799.99
- BlueWave Gaming Laptop: $1199.99
- PowerLite Convertible: $699.99
- TechPro Desktop: $999.99
- BlueWave Chromebook: $249.99
"""


def answer_product_question(question: str) -> str:
    system_message = f"""\
Answer questions using only this product list:
{PRODUCTS}
Check the given prices carefully and correct false assumptions. If asked whether
product A is more expensive than product B, calculate A's price minus B's price.
If the result is negative, explicitly say A is cheaper by the absolute difference.
If the question is not about these products, say the catalog does not provide that
information. Give a concise answer and do not reveal private step-by-step reasoning.
"""
    return complete(
        [
            {"role": "system", "content": system_message},
            {"role": "user", "content": question},
        ],
        max_tokens=180,
    )


def main() -> None:
    questions = [
        "The BlueWave Chromebook costs $249.99 and the TechPro Desktop costs $999.99. "
        "Is the Chromebook more expensive? If not, by how much is it cheaper?",
        "Do you sell TVs?",
    ]
    for question in questions:
        print(f"Question: {question}")
        print("Answer:", answer_product_question(question), "\n")


if __name__ == "__main__":
    main()
