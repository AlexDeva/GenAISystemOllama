# BuildSystemsOllama

Nine standalone Python examples adapted from the notebooks under `ref`. The
reference files are unchanged. Each numbered script can be run separately from
the project folder and uses the shared `ollama_common.py` helper and the
project-local product catalog.

## Requirements

- Python 3.10 or later
- Ollama installed and running at `http://127.0.0.1:11434`
- The `qwen3:1.7b` model available in Ollama
- The Python Ollama client

Install the client and download the model if needed:

```powershell
python -m pip install ollama
ollama pull qwen3:1.7b
```

The URL and model are configured in `ollama_common.py` as `OLLAMA_URL` and
`OLLAMA_MODEL`. Product metadata is stored in `products.json`; update that file
to change the catalog. Keep product names and their category values consistent.

## Run the examples

From `D:\workspace\AI\BuildSystemsOllama`, run any script with:

```powershell
python .\1_language_models_chat_tokens.py
```

The complete sequence is:

```powershell
python .\1_language_models_chat_tokens.py
python .\2_classify_customer_queries.py
python .\3_moderation_and_prompt_injection.py
python .\4_product_reasoning.py
python .\5_product_prompt_chaining.py
python .\6_check_customer_service_responses.py
python .\7_end_to_end_customer_service.py
python .\8_evaluate_product_extraction.py
python .\9_evaluate_end_to_end_answers.py
```

Run the end-to-end customer-service example interactively with:

```powershell
python .\7_end_to_end_customer_service.py --interactive
```

## File guide

| File | Purpose |
| --- | --- |
| `1_language_models_chat_tokens.py` | Basic prompts, role messages, response constraints, and Ollama token counts. |
| `2_classify_customer_queries.py` | Classifies customer messages into primary/secondary support categories. |
| `3_moderation_and_prompt_injection.py` | Demonstrates model-based content moderation and instruction-override detection. |
| `4_product_reasoning.py` | Answers product questions using a constrained product list and price facts. |
| `5_product_prompt_chaining.py` | Chains product extraction, catalog lookup, and customer response generation. |
| `6_check_customer_service_responses.py` | Checks sample responses for safety and factual accuracy. |
| `7_end_to_end_customer_service.py` | Runs product lookup, response generation, and a response-quality check. |
| `8_evaluate_product_extraction.py` | Measures exact-match product/category selection accuracy on sample cases. |
| `9_evaluate_end_to_end_answers.py` | Generates a customer answer and evaluates it against context and an ideal rubric. |
| `ollama_common.py` | Shared local Ollama client, catalog loading, JSON parsing, and prompt helpers. |
| `products.json` | Local copy of the reference product catalog used by the examples. |

These are learning examples, not production moderation or safety controls.
Model-generated classifications and evaluations can vary between runs. The
customer-service examples append a catalog-backed list when the model omits a
selected product or its price.
