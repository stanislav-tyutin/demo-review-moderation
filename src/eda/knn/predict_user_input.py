import sys
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from sentence_transformers import SentenceTransformer

DATA_PATH = Path("data/processed/reviews_with_embeddings.parquet")
EMBEDDING_MODEL = "paraphrase-multilingual-mpnet-base-v2"
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
N_NEAREST = 10
CONFIDENCE = 0.9


def load_data(path: Path) -> tuple[np.ndarray, pd.DataFrame]:
    df = pd.read_parquet(path)
    vectors = np.stack(df["vector"].values).astype(np.float32)
    norms = np.linalg.norm(vectors, axis=1, keepdims=True)
    norms[norms == 0] = 1
    vectors /= norms
    return vectors, df


def nearest(vectors: np.ndarray, query_vec: np.ndarray, n: int) -> tuple[np.ndarray, np.ndarray]:
    sims = vectors @ query_vec
    top = np.argpartition(sims, -n - 1)[-n - 1 :]
    top = top[np.argsort(sims[top])][::-1]
    return sims[top], top


def predict(neighbors: pd.DataFrame, sims: np.ndarray) -> tuple[bool | None, list[str]]:
    if len(neighbors) == 0:
        return None, []

    exact = sims >= 1.0
    if exact.any():
        row = neighbors.iloc[exact.argmax()]
        return row["is_informative"], sorted(list(row["categories"])[:3])

    inf_vals = neighbors["is_informative"].unique()
    is_informative = inf_vals[0] if len(inf_vals) == 1 else None

    all_cats = [c for cats in neighbors["categories"] for c in cats]
    top3 = sorted([cat for cat, _ in Counter(all_cats).most_common(3)])
    return is_informative, top3


def main():
    print(f"Loading model '{EMBEDDING_MODEL}' on {DEVICE}...", end=" ", flush=True)
    model = SentenceTransformer(EMBEDDING_MODEL, device=DEVICE)
    print("done")

    print(f"Loading {DATA_PATH}...", end=" ", flush=True)
    vectors, df = load_data(DATA_PATH)
    print(f"{len(df)} reviews, {vectors.shape[1]}D vectors\n")

    while True:
        try:
            rating = input("Rating (1-5): ").strip()
            if not rating:
                continue
            rating = int(rating)
            if rating < 1 or rating > 5:
                print("Rating must be between 1 and 5")
                continue

            text = input("Review text: ").strip()
            if not text:
                print("Text cannot be empty")
                continue
        except KeyboardInterrupt:
            print("\nExiting.")
            sys.exit(0)

        embedding_text = f"Rating: {rating} | Locale: en | {text}"
        vec = model.encode(embedding_text, show_progress_bar=False).astype(np.float32)
        vec /= np.linalg.norm(vec) + 1e-12

        sims, idxs = nearest(vectors, vec, N_NEAREST)

        confident = sims > CONFIDENCE
        nbrs = df.iloc[idxs[confident]]
        nbr_sims = sims[confident]

        pred_inf, pred_cats = predict(nbrs, nbr_sims)

        pred_inf_str = str(pred_inf) if pred_inf is not None else "?"
        pred_cats_str = ",".join(pred_cats) if pred_cats else "?"

        print(f"\n  Input:   rating={rating}  locale=en  text=\"{text[:120]}\"")
        print(f"  Predicted: inf={pred_inf_str}  cats={pred_cats_str}")
        print(f"  Neighbors: {len(nbrs)} (confident > {CONFIDENCE})")
        print(f"  Top sim:   {nbr_sims[0]:.4f}" if len(nbr_sims) else "  Top sim:   N/A")
        print()

        try:
            input("Press Enter...")
        except KeyboardInterrupt:
            print("\nExiting.")
            sys.exit(0)


if __name__ == "__main__":
    main()