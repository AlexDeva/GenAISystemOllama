"""Basic Ollama chat, role messages, response constraints, and token counts."""

from ollama_common import OLLAMA_MODEL, chat, complete, format_token_count


def main() -> None:
    prompts = [
        "What is the capital of France?",
        "Reverse the letters in l-o-l-l-i-p-o-p. Output only the reversed letters.",
    ]
    for prompt in prompts:
        answer = complete([{"role": "user", "content": prompt}], max_tokens=180)
        print(f"Prompt: {prompt}\nAnswer: {answer}\n")
    letters = "l-o-l-l-i-p-o-p"
    print(f"Reference reversal (Python): {''.join(reversed(letters))}\n")

    examples = [
        [
            {"role": "system", "content": "Write in a playful rhyming style."},
            {"role": "user", "content": "Write a very short poem about a happy carrot."},
        ],
        [
            {"role": "system", "content": "Answer in exactly one sentence."},
            {"role": "user", "content": "Tell me a story about a happy carrot."},
        ],
    ]
    for messages in examples:
        print("Role-based response:", complete(messages, max_tokens=100), "\n")

    token_response = chat(examples[0], max_tokens=100)
    print("Configured model:", OLLAMA_MODEL)
    print("Token counts (from Ollama):", format_token_count(token_response))


if __name__ == "__main__":
    main()
