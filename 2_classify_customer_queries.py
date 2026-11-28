"""Classify customer-service messages into primary and secondary categories."""

import json

from ollama_common import complete


SYSTEM_MESSAGE = """\
Classify the customer message into exactly one primary and one secondary category.
Return only a JSON object with the string keys "primary" and "secondary".
Primary categories and valid secondary categories:
- Billing: Unsubscribe or upgrade; Add a payment method; Explanation for charge; Dispute a charge
- Technical Support: General troubleshooting; Device compatibility; Software updates
- Account Management: Password reset; Update personal information; Close account; Account security
- General Inquiry: Product information; Pricing; Feedback; Speak to a human
"""


def classify(message: str) -> dict[str, str]:
    response = complete(
        [
            {"role": "system", "content": SYSTEM_MESSAGE},
            {"role": "user", "content": f"Customer query: ####{message}####"},
        ],
        max_tokens=100,
        json_mode=True,
    )
    result = json.loads(response)
    if not isinstance(result, dict) or set(result) != {"primary", "secondary"}:
        raise ValueError(f"Model returned an invalid classification: {response}")
    return result


def main() -> None:
    queries = [
        "I want you to delete my profile and all of my user data.",
        "Tell me more about your flat-screen TVs.",
    ]
    for query in queries:
        print(f"Query: {query}")
        print(json.dumps(classify(query), indent=2), "\n")


if __name__ == "__main__":
    main()
