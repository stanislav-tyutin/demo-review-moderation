import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.neighbors import NearestNeighbors

import config
from src import preprocessing


class KNNIndex:
    def __init__(self):
        self._index: NearestNeighbors | None = None
        self._metadata: list[dict] = []

    def build(self, df: pd.DataFrame | None = None):
        if df is not None:
            print("[INIT] Building KNN index...      using provided DataFrame")
        else:
            print("[INIT] Building KNN index...      loading reviews_with_embeddings.parquet")
            df = pd.read_parquet(config.EMBEDDINGS_PATH)

        df = df[
            df["is_informative"].notna()
            & df["categories"].apply(lambda c: isinstance(c, (list, np.ndarray)) and len(c) > 0)
        ].copy()

        vectors = np.stack(df["vector"].values).astype(np.float32)
        n_indexed = len(df)

        for _, row in df.iterrows():
            cats = row["categories"]
            if isinstance(cats, np.ndarray):
                cats = cats.tolist()
            self._metadata.append({
                "text": row["text"],
                "rating": int(row["rating"]),
                "categories": cats,
                "hidden": bool(row["hidden"]),
                "is_informative": bool(row["is_informative"]),
            })

        print(f"[INIT] Building KNN index...      {n_indexed} rows indexed (after label filter)")

        feedback_path = Path(config.FEEDBACK_PATH)
        n_feedback = 0
        if feedback_path.exists():
            with open(feedback_path) as f:
                feedback = json.load(f)

            for fb in feedback:
                if not fb.get("was_override"):
                    continue
                review = fb["review"]
                dec = fb["moderator_decision"]

                preproc = preprocessing.preprocess(review)
                vectors = np.vstack([vectors, preproc["embedding"]])
                self._metadata.append({
                    "text": review["text"],
                    "rating": int(review["rating"]),
                    "categories": dec["categories"],
                    "hidden": dec["hidden"],
                    "is_informative": dec["is_informative"],
                })
                n_feedback += 1

            print(f"[INIT] Appending feedback...      {n_feedback} moderator overrides added")

        self._index = NearestNeighbors(metric="cosine", n_neighbors=config.KNN_K)
        self._index.fit(vectors)

    def _similarity(self, distance: float) -> float:
        return float(1.0 - distance)

    def lookup(self, embedding: np.ndarray) -> dict:
        if self._index is None:
            raise RuntimeError("KNN index not built")

        embedding = embedding.reshape(1, -1).astype(np.float32)
        distances, indices = self._index.kneighbors(embedding)

        neighbors = []
        for i in range(len(indices[0])):
            idx = indices[0][i]
            meta = self._metadata[idx]
            sim = self._similarity(distances[0][i])
            neighbors.append({
                "text": meta["text"],
                "rating": meta["rating"],
                "categories": list(meta["categories"]),
                "hidden": meta["hidden"],
                "is_informative": meta["is_informative"],
                "similarity": sim,
            })

        best_similarity = neighbors[0]["similarity"]

        confidence = 0.0
        consensus = None
        if best_similarity >= 0.99:
            confidence = 1.0
            consensus = {
                "categories": list(neighbors[0]["categories"]),
                "hidden": neighbors[0]["hidden"],
                "is_informative": neighbors[0]["is_informative"],
            }
        elif best_similarity >= config.KNN_FAST_EXIT_THRESHOLD:
            if (
                len({n["hidden"] for n in neighbors}) == 1
                and len({n["is_informative"] for n in neighbors}) == 1
                and len({frozenset(n["categories"]) for n in neighbors}) == 1
            ):
                confidence = 1.0
                consensus = {
                    "categories": list(neighbors[0]["categories"]),
                    "hidden": neighbors[0]["hidden"],
                    "is_informative": neighbors[0]["is_informative"],
                }

        return {
            "neighbors": neighbors,
            "confidence": confidence,
            "consensus": consensus,
            "best_similarity": best_similarity,
        }
