"""Evaluate product/category extraction against a small reference test set."""

from ollama_common import extract_products


TEST_CASES: list[tuple[str, dict[str, set[str]]]] = [
    (
        "Which TV can I buy if I'm on a budget?",
        {
            "Televisions and Home Theater Systems": {
                "CineView 4K TV",
                "SoundMax Home Theater",
                "CineView 8K TV",
                "SoundMax Soundbar",
                "CineView OLED TV",
            }
        },
    ),
    (
        "What computers do you have?",
        {
            "Computers and Laptops": {
                "TechPro Ultrabook",
                "BlueWave Gaming Laptop",
                "PowerLite Convertible",
                "TechPro Desktop",
                "BlueWave Chromebook",
            }
        },
    ),
    (
        "Tell me about the SmartX ProPhone and FotoSnap DSLR Camera.",
        {
            "Smartphones and Accessories": {"SmartX ProPhone"},
            "Cameras and Camcorders": {"FotoSnap DSLR Camera"},
        },
    ),
    (
        "Tell me about the CineView 8K TV and GameSphere X.",
        {
            "Televisions and Home Theater Systems": {"CineView 8K TV"},
            "Gaming Consoles and Accessories": {"GameSphere X"},
        },
    ),
    ("I would like a hot tub time machine.", {}),
]


def score_selection(
    actual: dict[str, list[str]], expected: dict[str, set[str]]
) -> bool:
    normalized_actual = {
        category: set(names) for category, names in actual.items() if names
    }
    return normalized_actual == expected


def main() -> None:
    passed = 0
    for index, (question, expected) in enumerate(TEST_CASES, start=1):
        actual = extract_products(question)
        is_correct = score_selection(actual, expected)
        passed += int(is_correct)
        print(f"Case {index}: {'PASS' if is_correct else 'FAIL'}")
        print("  Query:", question)
        print("  Expected:", expected)
        print("  Actual:", actual)
    print(f"\nExact-match accuracy: {passed}/{len(TEST_CASES)} ({passed / len(TEST_CASES):.0%})")


if __name__ == "__main__":
    main()
