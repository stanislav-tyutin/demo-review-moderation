import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
import torch
from sentence_transformers import SentenceTransformer
from tqdm.auto import tqdm

from src.masker import mask_broker_names

import config

DATA_DIR = Path("data/external")
OUTPUT_DIR = Path("data/processed")
EMBEDDING_MODEL = "paraphrase-multilingual-mpnet-base-v2"
BATCH_SIZE = 512
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"


def load_reviews(path: Path) -> list[dict]:
    with open(path) as f:
        data = json.load(f)

    records = []
    for broker_entry in data:
        broker_categories = broker_entry.get("categories", [])
        for r in broker_entry["reviews"]:
            categories = r.get("categories") or broker_categories
            records.append(
                {
                    "id": r["id"],
                    "rating": r["rating"],
                    "text": mask_broker_names(r["text"]) if config.MASK_BROKER_NAMES else r["text"],
                    "locale": r["locale"],
                    "hidden": r.get("hidden", False),
                    "is_informative": bool(r.get("is_informative")),
                    "categories": categories,
                }
            )
    return records


def make_embedding_text(record: dict) -> str:
    return f"Rating: {record['rating']} | Locale: {record['locale']} | {record['text']}"


def encode_batches(model: SentenceTransformer, texts: list[str]) -> np.ndarray:
    all_embeddings = []
    for i in tqdm(range(0, len(texts), BATCH_SIZE), desc="Encoding batches"):
        batch = texts[i : i + BATCH_SIZE]
        embeddings = model.encode(batch, show_progress_bar=False)
        all_embeddings.append(embeddings)
    return np.vstack(all_embeddings)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--test", action="store_true", help="Process only 2 batches and save to test file")
    args = parser.parse_args()

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    print(f"Loading reviews from {DATA_DIR / 'all_reviews.json'}...")
    records = load_reviews(DATA_DIR / "all_reviews.json")

    if args.test:
        n = BATCH_SIZE * 2
        records = records[:n]
        print(f"TEST MODE: using first {n} reviews")

    print(f"Loaded {len(records)} reviews")

    texts = [make_embedding_text(r) for r in records]

    print(f"Loading model '{EMBEDDING_MODEL}' on {DEVICE}...")
    model = SentenceTransformer(EMBEDDING_MODEL, device=DEVICE)

    print("Computing embeddings...")
    embeddings = encode_batches(model, texts)
    print(f"Embedding shape: {embeddings.shape}")

    df = pd.DataFrame(records)
    embedding_list = [embeddings[i].tolist() for i in range(len(embeddings))]

    table = pa.table(
        {
            "id": pa.array(df["id"].values, type=pa.int64()),
            "vector": pa.array(embedding_list, type=pa.list_(pa.float32())),
            "text": pa.array(df["text"].values, type=pa.utf8()),
            "rating": pa.array(df["rating"].values, type=pa.int64()),
            "locale": pa.array(df["locale"].values, type=pa.utf8()),
            "hidden": pa.array(df["hidden"].values, type=pa.bool_()),
            "is_informative": pa.array(df["is_informative"].values, type=pa.bool_()),
            "categories": pa.array(
                [list(cats) for cats in df["categories"].values],
                type=pa.list_(pa.utf8()),
            ),
        }
    )

    filename = "reviews_with_embeddings_test.parquet" if args.test else "reviews_with_embeddings.parquet"
    output_path = OUTPUT_DIR / filename
    pq.write_table(table, output_path)
    print(f"Saved to {output_path}")


if __name__ == "__main__":
    main()
