"""Compare matched original/paraphrased predictions without fitting a model."""

import pandas as pd

from spotbot.evaluation import evaluate_predictions


def compare_predictions(original: pd.DataFrame, paraphrased: pd.DataFrame) -> dict:
    """Join prediction exports by example_id and evaluate the same cohort twice.

    Both exports require example_id, label, source, prediction. Human controls
    must be included unchanged in both exports; only AI text is paraphrased.
    The caller must ensure IDs identify the same held-out answers, and that the
    same frozen model, vectorizer and decision threshold produced both files.
    """
    required = ["example_id", "label", "source", "prediction"]
    for name, frame in [("original", original), ("paraphrased", paraphrased)]:
        missing = set(required) - set(frame.columns)
        if missing:
            raise ValueError(f"{name}: missing columns {sorted(missing)}")
        if frame.empty or frame[list(required)].isna().any().any():
            raise ValueError(f"{name}: empty data or missing required values")
        if not frame["example_id"].map(lambda x: isinstance(x, str) and bool(x.strip())).all():
            raise ValueError(f"{name}: example_id must contain nonempty strings")
        if frame["example_id"].duplicated().any():
            raise ValueError(f"{name}: duplicate example IDs; use one paraphrase per AI answer")
        # Validate labels, predictions and domain names before comparing metadata.
        evaluate_predictions(frame["label"], frame["prediction"], frame["source"])
        if set(frame["label"]) != {0, 1}:
            raise ValueError(f"{name}: include both human controls and AI examples")
    if set(original["example_id"]) != set(paraphrased["example_id"]):
        raise ValueError("Original and paraphrased exports must have identical example IDs")
    paired = original[list(required)].merge(
        paraphrased[list(required)], on="example_id", suffixes=("_original", "_paraphrased"),
        validate="one_to_one", sort=False,
    )
    for column in ["label", "source"]:
        if (paired[f"{column}_original"] != paired[f"{column}_paraphrased"]).any():
            raise ValueError(f"{column} differs between matched examples")
    human = paired["label_original"].eq(0)
    if (paired.loc[human, "prediction_original"] != paired.loc[human, "prediction_paraphrased"]).any():
        raise ValueError("Human control predictions changed; check the frozen inference pipeline")
    scores = {
        version: evaluate_predictions(
            paired["label_original"], paired[f"prediction_{version}"], paired["source_original"]
        )
        for version in ["original", "paraphrased"]
    }
    rows = {}
    for version, result in scores.items():
        rows[version] = {"macro_f1": result["macro_f1"], "accuracy": result["accuracy"]}
        for label in ["human", "ai"]:
            for metric in ["precision", "recall", "f1"]:
                rows[version][f"{label}_{metric}"] = result["per_class"].loc[label, metric]
    summary = pd.DataFrame(rows)
    summary["change_pp"] = 100 * (summary["paraphrased"] - summary["original"])
    ai = paired.loc[~human]
    transitions = pd.crosstab(ai["prediction_original"], ai["prediction_paraphrased"]).reindex(
        index=[0, 1], columns=[0, 1], fill_value=0
    )
    return {"summary": summary, "scores": scores, "paired": paired, "ai_transitions": transitions}
