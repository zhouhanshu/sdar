#!/usr/bin/env python3
"""Prepare WebShop 1k Lucene input files for the local SDAR setup."""

import json
import sys
from pathlib import Path


SDAR_ROOT = Path(__file__).resolve().parents[2]
WEBSHOP_ROOT = SDAR_ROOT / "agent_system/environments/env_package/webshop/webshop"
SEARCH_ROOT = WEBSHOP_ROOT / "search_engine"
DATA_ROOT = WEBSHOP_ROOT / "data"

sys.path.insert(0, str(WEBSHOP_ROOT))

from web_agent_site.engine.engine import load_products  # noqa: E402


def make_doc(product):
    options = product.get("options", {})
    option_texts = []
    for option_name, option_contents in options.items():
        option_texts.append(f"{option_name}: {', '.join(option_contents)}")

    bullet_points = product.get("BulletPoints") or [""]
    contents = " ".join(
        [
            product.get("Title", ""),
            product.get("Description", ""),
            bullet_points[0] or "",
            ", and ".join(option_texts),
        ]
    ).lower()

    return {
        "id": product["asin"],
        "contents": contents,
        "product": product,
    }


def write_jsonl(path, docs):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w") as f:
        for doc in docs:
            f.write(json.dumps(doc) + "\n")


def main():
    products, *_ = load_products(
        filepath=DATA_ROOT / "items_shuffle_1000.json",
        attrpath=DATA_ROOT / "items_ins_v2_1000.json",
        num_products=1000,
        human_goals=False,
    )
    docs = [make_doc(product) for product in products]
    write_jsonl(SEARCH_ROOT / "resources_100/documents.jsonl", docs[:100])
    write_jsonl(SEARCH_ROOT / "resources_1k/documents.jsonl", docs[:1000])
    print(f"wrote {len(docs[:1000])} docs to {SEARCH_ROOT / 'resources_1k'}")


if __name__ == "__main__":
    main()
