import pandas as pd
import pytest

from spotbot.robustness import compare_predictions


def exports():
    original = pd.DataFrame({
        "example_id": ["h1", "h2", "a1", "a2"], "label": [0, 0, 1, 1],
        "source": ["finance"] * 4, "prediction": [0, 0, 1, 1],
    })
    paraphrased = original.copy()
    paraphrased["prediction"] = [0, 0, 0, 1]
    return original, paraphrased


def test_matches_by_id_and_measures_known_drop():
    original, paraphrased = exports()
    result = compare_predictions(original, paraphrased.iloc[::-1])
    assert result["summary"].loc["accuracy", "change_pp"] == -25
    assert result["summary"].loc["ai_recall", "change_pp"] == -50
    assert result["summary"].loc["macro_f1", "paraphrased"] == pytest.approx(11 / 15)
    assert result["scores"]["paraphrased"]["confusion_matrix"].tolist() == [[2, 0], [1, 1]]
    assert result["ai_transitions"].loc[1, 0] == 1


def test_matching_labels_allow_different_numeric_dtypes():
    original, paraphrased = exports()
    paraphrased["label"] = paraphrased["label"].astype(float)
    assert compare_predictions(original, paraphrased)["summary"].loc["accuracy", "change_pp"] == -25


@pytest.mark.parametrize("problem", ["missing_id", "duplicate", "label", "source", "human", "invalid_prediction"])
def test_rejects_unfair_or_invalid_comparisons(problem):
    original, paraphrased = exports()
    if problem == "missing_id":
        paraphrased = paraphrased.iloc[:-1]
    elif problem == "duplicate":
        paraphrased.loc[3, "example_id"] = "a1"
    elif problem == "label":
        paraphrased.loc[2, "label"] = 0
    elif problem == "source":
        paraphrased.loc[2, "source"] = "medicine"
    elif problem == "human":
        paraphrased.loc[0, "prediction"] = 1
    else:
        paraphrased.loc[2, "prediction"] = 2
    with pytest.raises(ValueError):
        compare_predictions(original, paraphrased)
