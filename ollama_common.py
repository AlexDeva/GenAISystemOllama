"""Shared helpers for the standalone Ollama examples."""

import json
import re
from pathlib import Path
from typing import Any

import ollama


OLLAMA_URL = "http://127.0.0.1:11434"
OLLAMA_MODEL = "qwen3:1.7b"
PRODUCTS_FILE = Path(__file__).with_name("products.json")
CLIENT = ollama.Client(host=OLLAMA_URL)


def chat(
    messages: list[dict[str, str]],
    *,
    temperature: float = 0,
    max_tokens: int = 500,
    json_mode: bool = False,
) -> Any:
    """Send a chat request to the configured local Ollama model."""
    kwargs: dict[str, Any] = {
        "model": OLLAMA_MODEL,
        "messages": messages,
        "options": {"temperature": temperature, "num_predict": max_tokens},
        "think": False,
    }
    if json_mode:
        kwargs["format"] = "json"
    return CLIENT.chat(**kwargs)


def complete(
    messages: list[dict[str, str]],
    *,
    temperature: float = 0,
    max_tokens: int = 500,
    json_mode: bool = False,
) -> str:
    """Return only the assistant text from an Ollama chat response."""
    response = chat(
        messages,
        temperature=temperature,
        max_tokens=max_tokens,
        json_mode=json_mode,
    )
    return response.message.content.replace("</think>", "").strip()


def load_products() -> dict[str, dict[str, Any]]:
    """Read the project-local product catalog."""
    with PRODUCTS_FILE.open(encoding="utf-8") as product_file:
        products = json.load(product_file)
    if not isinstance(products, dict):
        raise ValueError(f"{PRODUCTS_FILE.name} must contain a JSON object.")
    return products


def products_by_category() -> dict[str, list[str]]:
    products = load_products()
    result: dict[str, list[str]] = {}
    for product_name, details in products.items():
        category = details.get("category")
        if category:
            result.setdefault(category, []).append(product_name)
    return result


def parse_json_list(response_text: str) -> list[dict[str, Any]]:
    """Parse common list and object forms returned for a JSON selection prompt."""
    decoder = json.JSONDecoder()
    parsed: Any = None
    for index, character in enumerate(response_text):
        if character not in "[{":
            continue
        try:
            parsed, _ = decoder.raw_decode(response_text[index:])
        except json.JSONDecodeError:
            continue
        break

    if isinstance(parsed, list) and all(isinstance(item, dict) for item in parsed):
        return parsed
    if isinstance(parsed, dict):
        if "category" in parsed and "products" in parsed:
            return [parsed]
        if isinstance(parsed.get("categories"), list):
            return [
                item for item in parsed["categories"] if isinstance(item, dict)
            ]
        if isinstance(parsed.get("products"), list):
            catalog = products_by_category()
            product_categories = {
                product: category
                for category, names in catalog.items()
                for product in names
            }
            return [
                {"category": product_categories[name], "products": [name]}
                for name in parsed["products"]
                if name in product_categories
            ]

        catalog = products_by_category()
        product_categories = {
            product: category
            for category, names in catalog.items()
            for product in names
        }
        selections: list[dict[str, Any]] = []
        for key, value in parsed.items():
            if key in catalog and isinstance(value, list):
                selections.append({"category": key, "products": value})
            elif key in product_categories:
                selections.append(
                    {"category": product_categories[key], "products": [key]}
                )
        if selections:
            return selections
    raise ValueError(f"Model response did not contain a valid JSON list: {response_text}")


PRODUCT_SELECTION_INSTRUCTIONS = """\
You select products from a fixed catalog for an electronics-store customer-service assistant.
Return only a JSON array. Each array item must have "category" (an exact catalog category)
and "products" (an array containing exact product names from that category).
Include all products in a category when the customer asks broadly about that category.
For a specifically named product, include only that product. For an indirect request, include
only products clearly relevant to the request. Do not select products based on price or features
unless the customer asks about products of that category. Return [] when nothing in the catalog
is relevant. Do not invent categories or products.
Catalog (category -> product names):
"""


def extract_products(user_text: str, *, max_tokens: int = 500) -> dict[str, list[str]]:
    catalog = products_by_category()
    messages = [
        {
            "role": "system",
            "content": PRODUCT_SELECTION_INSTRUCTIONS + json.dumps(catalog, indent=2),
        },
        {
            "role": "user",
            "content": f"Customer query (between ####): ####{user_text}####",
        },
    ]
    selections = parse_json_list(
        complete(messages, max_tokens=max_tokens, json_mode=True)
    )

    products = load_products()
    query = user_text.lower()
    normalized_query = re.sub(r"[^a-z0-9]", "", query)
    category_keywords = {
        "Computers and Laptops": (
            "laptop", "laptops", "computer", "computers", "chromebook",
            "chromebooks", "desktop", "desktops", "ultrabook", "ultrabooks",
        ),
        "Smartphones and Accessories": (
            "smartphone", "smartphones", "smart phone", "mobile phone", "phone",
            "phones", "charger", "chargers", "prophone", "miniphone", "smartx",
            "mobitech", "powercase", "earbud", "earbuds",
        ),
        "Televisions and Home Theater Systems": (
            "tv", "tvs", "television", "televisions", "home theater", "soundbar",
            "soundbars", "cineview", "soundmax",
        ),
        "Gaming Consoles and Accessories": (
            "gaming", "game console", "console", "controller", "racing wheel",
            "video game", "vr headset", "gamesphere", "progamer",
        ),
        "Audio Equipment": (
            "audio", "headphone", "headphones", "speaker", "speakers", "earbud",
            "earbuds", "turntable", "turntables", "soundbar", "soundbars",
            "audiophonic", "wavesound",
        ),
        "Cameras and Camcorders": (
            "camera", "cameras", "camcorder", "camcorders", "videographer",
            "videographers", "photography", "fotosnap", "actioncam", "zoommaster",
        ),
    }
    selected: dict[str, list[str]] = {}
    for item in selections:
        category = item.get("category")
        names = item.get("products", [])
        if not isinstance(names, list):
            raise ValueError(f"Invalid category/product selection from model: {item}")
        if not names:
            if category not in catalog:
                raise ValueError(f"Invalid category/product selection from model: {item}")
            category_is_mentioned = any(
                re.search(r"\b" + re.escape(keyword) + r"\b", query)
                for keyword in category_keywords[category]
            )
            if category_is_mentioned:
                selected.setdefault(category, []).extend(catalog[category])
            continue
        for name in names:
            if name not in products:
                raise ValueError(f"Model selected an unknown product: {name}")
            actual_category = products[name].get("category")
            category_is_mentioned = any(
                re.search(r"\b" + re.escape(keyword) + r"\b", query)
                for keyword in category_keywords.get(actual_category, ())
            )
            if category_is_mentioned:
                selected.setdefault(actual_category, [])
                if name not in selected[actual_category]:
                    selected[actual_category].append(name)

    query_words = set(re.findall(r"[a-z0-9]+", query))
    explicitly_named_categories = set()
    for name, details in products.items():
        normalized_name = re.sub(r"[^a-z0-9]", "", name.lower())
        name_words = set(re.findall(r"[a-z0-9]+", name.lower()))
        if normalized_name in normalized_query or name_words.issubset(query_words):
            category = details.get("category")
            explicitly_named_categories.add(category)
            selected.setdefault(category, [])
            if name not in selected[category]:
                selected[category].append(name)
    for category, keywords in category_keywords.items():
        category_is_mentioned = any(
            re.search(r"\b" + re.escape(keyword) + r"\b", query)
            for keyword in keywords
        )
        if category_is_mentioned and category not in explicitly_named_categories:
            selected.setdefault(category, [])
            for name in catalog[category]:
                if name not in selected[category]:
                    selected[category].append(name)
    return selected


def format_product_details(selection: dict[str, list[str]]) -> str:
    products = load_products()
    details = [
        products[name]
        for names in selection.values()
        for name in names
    ]
    return json.dumps(details, indent=2, ensure_ascii=False)


def append_missing_catalog_items(
    answer: str, selection: dict[str, list[str]]
) -> str:
    """Append catalog facts for selected products omitted by the model answer."""
    products = load_products()
    answer_lower = answer.lower()
    selected_names = [
        name for names in selection.values() for name in names
    ]
    missing: list[str] = []
    for name in selected_names:
        price = f"{products[name]['price']:.2f}"
        name_position = answer_lower.find(name.lower())
        section_end = len(answer)
        if name_position >= 0:
            for other_name in selected_names:
                if other_name == name:
                    continue
                other_position = answer_lower.find(
                    other_name.lower(), name_position + len(name)
                )
                if other_position >= 0:
                    section_end = min(section_end, other_position)
        product_section = (
            answer[name_position:section_end] if name_position >= 0 else ""
        )
        if name_position < 0 or price not in product_section:
            missing.append(f"- {name}: ${price}")
    if not missing:
        return answer
    return (
        answer.rstrip()
        + "\n\nAdditional catalog items not fully covered above:\n"
        + "\n".join(missing)
    )


def format_token_count(response: Any) -> dict[str, int | None]:
    """Return Ollama's actual token counts when present."""
    prompt_tokens = getattr(response, "prompt_eval_count", None)
    completion_tokens = getattr(response, "eval_count", None)
    total = (
        prompt_tokens + completion_tokens
        if prompt_tokens is not None and completion_tokens is not None
        else None
    )
    return {
        "prompt_tokens": prompt_tokens,
        "completion_tokens": completion_tokens,
        "total_tokens": total,
    }
