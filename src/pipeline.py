from datetime import datetime, timezone

from src import preprocessing
from src import rules
from src import knn
from src import few_shots
from src import llm
from src import router

import config


class Pipeline:
    def __init__(self, knn_df=None):
        self._init_log("Initialising pipeline")
        self._init_log("Loading embedding model... " + config.EMBEDDING_MODEL)
        preprocessing._get_model()

        self.knn_index = knn.KNNIndex()
        self.knn_index.build(knn_df)

        self._init_log("Loading few-shots...")
        f1 = few_shots.build_few_shots("call1", [], max_total=config.FEW_SHOT_MAX_TOTAL)
        f2 = few_shots.build_few_shots("call2", [], max_total=config.FEW_SHOT_MAX_TOTAL)
        self._init_log(f"  {len(f1)} call1 anchors, {len(f2)} call2 anchors loaded")
        self._init_log("Ready.")

    def _init_log(self, msg: str):
        ts = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S")
        print(f"[INIT] [{ts}] {msg}")

    def _step_log(self, step: str, msg: str):
        ts = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S")
        print(f"[STEP] [{ts}] {step}: {msg}")

    def process_review(self, review: dict) -> dict:
        preproc = None
        try:
            preproc = preprocessing.preprocess(review)
        except Exception as e:
            self._step_log("preprocessing", f"ERROR: {e}")
            return {
                "categories": ["Other"],
                "hidden": False,
                "is_informative": False,
                "action": "escalate",
                "min_confidence": 0.0,
                "exit_stage": "preprocessing",
                "exit_reason": f"preprocessing_error: {e}",
                "escalate": True,
            }

        rule_result = rules.apply_rules(preproc, preproc["rating"])
        if rule_result is not None:
            rule_result["exit_stage"] = "rules"
            rule_result["min_confidence"] = 1.0
            rule_result["action"] = "auto"
            return rule_result

        try:
            knn_result = self.knn_index.lookup(preproc["embedding"])
        except Exception as e:
            self._step_log("knn", f"ERROR: {e}")
            knn_result = {"confidence": 0.0, "best_similarity": 0.0, "neighbors": []}

        if knn_result["confidence"] == 1.0 and knn_result["consensus"]:
            return {
                **knn_result["consensus"],
                "exit_stage": "knn",
                "exit_reason": "knn_full_consensus",
                "escalate": False,
                "min_confidence": 1.0,
                "action": "auto",
                "knn_best_similarity": knn_result["best_similarity"],
                "knn_neighbors_used": True,
            }

        knn_neighbors_for_few_shot = (
            knn_result["neighbors"][:config.KNN_FEW_SHOT_TOP_N]
            if knn_result["best_similarity"] > config.KNN_FEW_SHOT_SIMILARITY_CUTOFF
            else []
        )

        fw_call1 = few_shots.build_few_shots("call1", knn_neighbors_for_few_shot, max_total=config.FEW_SHOT_MAX_TOTAL)
        fw_call1_text = few_shots.format_few_shots(fw_call1, "call1")

        try:
            call1_result = llm.call1_hidden(
                preproc["text_clean"], preproc["rating"], preproc["lang"], fw_call1_text
            )
        except Exception as e:
            self._step_log("llm_call1", f"ERROR: {e}")
            call1_result = {
                "hidden": False,
                "probability_hide": 0.5,
                "reasoning": str(e),
                "raw_response": str(e),
                "retry_used": False,
            }

        fw_call2 = few_shots.build_few_shots("call2", knn_neighbors_for_few_shot, max_total=config.FEW_SHOT_MAX_TOTAL)
        fw_call2_text = few_shots.format_few_shots(fw_call2, "call2")

        try:
            call2_result = llm.call2_informative_categories(
                preproc["text_clean"],
                preproc["rating"],
                preproc["lang"],
                call1_result["hidden"],
                fw_call2_text,
            )
        except Exception as e:
            self._step_log("llm_call2", f"ERROR: {e}")
            call2_result = {
                "categories": ["Other"],
                "is_informative": False,
                "probability_informative": 0.5,
                "confidence": 0.0,
                "reasoning": str(e),
                "raw_response": str(e),
                "retry_used": False,
            }

        result = router.route(call1_result, call2_result)
        result["knn_best_similarity"] = knn_result["best_similarity"]
        result["knn_neighbors_used"] = len(knn_neighbors_for_few_shot) > 0
        return result
