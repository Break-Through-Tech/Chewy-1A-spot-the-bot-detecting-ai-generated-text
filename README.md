# Spot the Bot: Detecting AI-Generated Text

Our Break Through Tech AI Studio team used the HC3 Human ChatGPT Comparison Corpus to classify answers as human-written or AI-generated. We compared models using macro-F1 so that both classes count equally despite the dataset imbalance.

## Why this matters to Chewy

This is a Break Through Tech AI Studio challenge from Chewy.com, an online
pet-supplies retailer. Shoppers rely on what they read when choosing products for
their pets, so it helps to know where that text came from. A detector like this
could help flag vendor-submitted product descriptions, customer reviews, or
support content that appears AI-generated, so that a person can check it for
accuracy and authenticity.

Our models were trained only on HC3 question-and-answer text, not on vendor or
review content. They would need to be validated on that kind of text before use,
and a flag should prompt human review, not automatic rejection.

## Results at a glance

The fine-tuned transformer (listed as "Logistic - Transformer" in the
[comparison table](#final-test-comparison)) had the highest reported held-out test
macro-F1 (**0.9891**) and accuracy (**99.04%**). On the validation set, the TF-IDF
neural network scored **0.9819** macro-F1 and logistic regression **0.9761**;
those are not test scores, so compare them with care. All results describe HC3
only.

## What the data shows

These charts cover all 81,770 cleaned answers. To rebuild them, run
`python docs/figures/make_figures.py`.

![Histogram of answer length: human answers peak at 20 to 40 words, AI answers at 160 to 200 words](docs/figures/answer_length_by_label.png)

**Answer length by label.** The median AI answer is about twice as long as the
median human answer (174.5 vs. 84 words), while human answers have a much longer
tail. A model could partly rely on length instead of writing style, so we treat
it as a confound.

![Stacked bars of answers per domain: Reddit ELI5 has 64,457, far more than any other domain](docs/figures/domain_balance.png)

**Domain balance.** Reddit ELI5 supplies 79% of all answers, and the AI share
ranges from 25% there to 75% in open Q&A. Overall scores mostly reflect Reddit,
so per-domain results matter.

## Why these models, and why macro-F1

Logistic regression on TF-IDF features is our baseline: it is fast to train and
its word weights can be inspected. A linear SVM is a second linear model suited to
the same sparse, high-dimensional features. Decision tree and gradient boosting
test whether non-linear rules help. Neural networks (on TF-IDF features and on
learned word embeddings) cover the deep-learning milestone. A RoBERTa transformer
with a LoRA adapter tests whether pretrained language context adds anything while
training under 1% of its parameters.

Macro-F1 is our main metric because the data is about 68% human and 32% AI.
Always predicting "human" scores 67.9% accuracy on the test set but only 0.40
macro-F1, since macro-F1 weights the F1 of both classes equally. We report
accuracy and per-class precision and recall alongside it.

## Next steps

With more time, we would:

- Test on text from newer AI models and from sources outside HC3, whose ChatGPT
  answers date from early 2023.
- Complete the paraphrase-robustness evaluation and report how much each model's
  macro-F1 drops when AI text is reworded to evade detection.
- Validate on Chewy-style text (product descriptions, reviews, support messages)
  and set a decision threshold that rarely flags human writers by mistake.
- Measure how much the models depend on answer length and domain, for example by
  comparing results within length bands.

## Start here

1. Follow [Setup](#setup) to install the dependencies.
2. Inspect the [sample CSV](data/hc3_sample.csv) and [data schema](data/README.md), then [download HC3](#getting-hc3) for the full experiment.
3. Open the [data exploration notebook](notebooks/Chewy_1A.ipynb) for preparation and visualizations or the [TF-IDF logistic regression notebook](notebooks/02_tfidf_logistic_regression.ipynb) for a model example.
4. Use the [shared training and evaluation guide](#milestone-2-shared-setup) to reproduce the splits and calculate metrics.

See the [challenge overview](Challenge-Project-Overview.md) for the original scope and milestones.

## Team Members

| Name | GitHub Handle | Contribution |
|---|---|---|
| Ronald Wen | @ronaldw07 | Data exploration, visualization, overall project coordination |
| Melinda Tran | @MelindaTan | Data collection, exploratory data analysis (EDA), dataset documentation |
| Aryaman Mehra | @Aryaman0333 | Data preprocessing, feature engineering, data validation |
| Eliza Lamar | @elizalamarr | Model selection, hyperparameter tuning, model training and optimization |
| Khanh-Thu Ngo | @Clementine27 | Model evaluation, performance analysis, results interpretation |
| Tom Nguyen | @matchalatte2609 | Linear SVM model (TF-IDF), deployed live detector web app demo, final demo and documentation |
| Harsha Minakanti | @harzhaa | Data preprocessing, feature engineering, model development |
| Ziri Ekpe | @Ziri06 | Data preprocessing, model development, performance analysis  |

## Current September Status

Implemented September data-preparation pieces:

- Reusable `src/spotbot` package for HC3 loading, preprocessing, duplicate-question resolution, splitting, expansion, and leakage checks.
- Question-group split before answer expansion with `random_state=42`.
- Stratification by HC3 `source` domain.
- Stable `question_group_id` based on normalized question text.
- Conservative removal of clear HC3 collection/system artifacts such as rate-limit, auth, network, and ChatGPT UI page contamination.
- Exact shared-answer components used as atomic split units to prevent direct answer-text leakage across train/validation/test.
- Answer-level expansion with `label = 0` for human answers and `label = 1` for AI answers.
- Explicit handling for empty answer lists and blank individual answers.
- Duplicate normalized-question investigation before deterministic grouping.
- Tests for the core data-preparation invariants.
- Notebook narrative for September EDA and TF-IDF feature-preparation checks.

See the [modeling section](#milestone-2-shared-setup) for the work that followed this milestone.

## Repository Structure

```text
.
├── Challenge-Project-Overview.md    # Advisor-provided requirements and milestones
├── Getting-Started-for-Fellows.md   # Original program onboarding notes
├── README.md                        # Project setup and September status
├── data/
│   ├── README.md                    # Raw vs expanded data documentation
│   ├── download_hc3.py              # Downloads raw HC3 to data/hc3_all.csv
│   └── hc3_sample.csv               # Small committed expanded preview
├── docs/
│   └── figures/                     # README charts and the script that builds them
├── notebooks/
│   └── Chewy_1A.ipynb               # September EDA/data-prep narrative
├── src/
│   └── spotbot/                     # Reusable September pipeline code
├── tests/                           # Synthetic tests; no HC3 download required
├── pytest.ini
└── requirements.txt
```

## Setup

Use Python 3.10 or newer.

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

## Getting HC3

The full HC3 dataset is not committed to this repository. Download it from
Hugging Face:

```bash
python data/download_hc3.py
```

This writes `data/hc3_all.csv`, a raw question-level file ignored by Git. See
[`data/README.md`](data/README.md) for the raw and expanded schemas.

## Canonical Preprocessing

The September pipeline order is:

1. Load raw HC3.
2. Validate required schema.
3. Normalize question text and answer text.
4. Validate `human_answers` and `chatgpt_answers` as lists.
5. Remove question rows with empty human or AI answer lists.
6. Investigate duplicate normalized-question groups.
7. Resolve duplicate questions deterministically, preserving distinct answers and de-duplicating identical answers within each label class.
8. Remove only clear invalid collection/system answer artifacts with explicit deterministic rules.
9. Link question groups that share exact normalized answer text into answer components.
10. Split answer components into train/validation/test at approximately 80/10/10 using `random_state=42`, stratified by `source`.
11. Expand answers after splitting.
12. Remove blank individual answers during expansion.
13. Validate labels, preserved group/component IDs, zero question overlap, zero exact answer-text overlap, and zero component overlap across splits.
14. Calculate EDA statistics and train-only TF-IDF features where needed.

No normalized question group, exact answer text, or answer-linked component
should appear in more than one split. Learned preprocessing such as TF-IDF must
be fit only on training text.

## Label Convention

At the expanded answer level:

- `label = 0`: human-written answer
- `label = 1`: ChatGPT/AI-generated answer

The committed `data/hc3_sample.csv` also includes a string `label` column
(`human`/`ai`) and a numeric `target` column (`0`/`1`). Treat `target` as the
sample file's numeric label.

## Tests

Run the synthetic test suite:

```bash
pytest
```

The tests do not download HC3. They cover normalization, empty answer lists,
blank answers, invalid system artifacts, duplicate question handling,
answer-linked component construction, deterministic splitting, split isolation,
split-before-expand behavior, labels, group/component ID preservation, and
source consistency.

## Notebook

Open and run:

```text
notebooks/Chewy_1A.ipynb
```

The notebook is the September EDA narrative. It should use the reusable
`spotbot` pipeline rather than keeping a second copy of preprocessing logic in
notebook cells.

## Milestone 2: Shared Setup

1. Pull the latest main branch, then create your own feature branch:
   `git switch main`, `git pull --ff-only origin main`, then
   `git switch -c your-name/model-name`. Start with a clean working tree.
2. Create a **new** model notebook in `notebooks/`, for example `02_logistic_regression.ipynb`,
   `03_linear_svm.ipynb`, `04_decision_tree.ipynb`, or `05_neural_network.ipynb`.
   Keep `Chewy_1A.ipynb` for Milestone 1 data preparation.
3. Load the shared splits with `load_prepared_splits()` as shown below.
   **Do not call `train_test_split` or create another split.**
4. Fit your features and train your model using `train_df`.
5. Use `val_df` to tune settings and compare versions of your model.
6. Once you have chosen the final setup, make predictions on `test_df`.
   Use test only for final evaluation, not to choose settings.
7. Evaluate validation and final test predictions with `evaluate_predictions()`.
   Record the final test metrics in the comparison table below, then commit
   your work to your branch and open a PR.

From a notebook running in `notebooks/`:

```python
import sys
from pathlib import Path
sys.path.insert(0, str(Path.cwd().parent / "src"))

from spotbot.prepared import load_prepared_splits
from spotbot.evaluation import evaluate_predictions

train_df, val_df, test_df = load_prepared_splits()
# After your model produces val_predictions in val_df row order:
y_true = val_df["label"]
predictions = val_predictions
source = val_df["source"]
scores = evaluate_predictions(y_true, predictions, source)
print(scores["macro_f1"], scores["accuracy"])
display(scores["per_class"])
print(scores["confusion_matrix"])
print(scores["per_domain"])
```

The loader reads local `data/hc3_all.csv` (or downloads HC3 if absent), runs the
September cleaning steps, and applies the saved IDs in `data/splits/`.
Counts are train **65,401**, validation **8,218**, and test **8,151** answers.
The loader checks data content, membership, and leakage before returning them.

For final test evaluation, use `test_df["label"]`, your test predictions, and
`test_df["source"]` in the same call. Predictions must be labels (`0 = human`,
`1 = AI`) in the same row order as the DataFrame.

You do **not** need to run `tests/test_evaluation.py` to evaluate your model.
That file tests our shared evaluation code. Just import and call
`evaluate_predictions()` in your model notebook.

Our dataset is about **68% human and 32% AI**, so predicting human every time
would already give about 68% accuracy. Compare models using macro-F1 and
precision/recall for both classes, not accuracy alone. You may use class
weighting or another training-only technique where appropriate, choosing
settings with validation. **Do not delete human examples from validation/test**
or balance those sets.

Every model should report **macro-F1 (primary)**, accuracy, Human precision and
recall, AI precision and recall, a confusion matrix, and per-domain results.
The helper returns these metrics; confusion-matrix rows are true labels and
columns are predictions, ordered Human then AI. Undefined scores use zero.
ROC curves and AUC are optional; calculate them from probabilities or decision
scores, not predicted class labels.

### Final Test Comparison

Fill this table with final test results after choosing each model's settings
using validation. Leave AUC blank if it was not calculated.

| Model | Macro-F1 | Accuracy | Human Precision | Human Recall | AI Precision | AI Recall | AUC |
|-------|----------|----------|-----------------|--------------|--------------|-----------|-----|
| Logistic Regression | 0.9761 | 0.9793 | 0.9783 | 0.9916 | 0.9816 | 0.9532 | |
| Logistic - Transformer | 0.9891 | 0.9904 | 0.9987 | 0.9872 | 0.9734 | 0.9973 | |
| Linear SVM | | | | | | | |
| Decision Tree | 0.8918 | 0.9049 | 0.9362 | 0.9229 | 0.8415 | 0.8669 | |
| Neural Network TF-IDF| 0.9819 | 0.9842 | 0.9905 | 0.9862 | 0.9709 | 0.9799 | 0.9984 |
| Neural Network | 0.9791 | 0.9817 | 0.9888 | 0.9843 | 0.9670 | 0.9763 | |
| Gradient Boosting | 0.9662 | 0.9707 | 0.98 | 0.98 | 0.96 | 0.95 | |

**Reading this table:** the Logistic Regression, Neural Network TF-IDF, and
Gradient Boosting rows are currently validation-set scores, not test scores. The
Linear SVM row is blank because that run used a different split (see
[`notebooks/Chewy_1A_Tom.ipynb`](notebooks/Chewy_1A_Tom.ipynb)).

## Dataset Limitations

- HC3 answers come from early-2023 ChatGPT-era generations, so model drift is a risk.
- Human and AI answer lengths differ substantially; length is a known confound and should be measured, not silently removed.
- HC3 contains multiple domains with uneven representation, especially Reddit ELI5.
- Duplicate normalized questions exist and must be resolved at the group level before splitting.
- Some HC3 rows contain upstream collection artifacts or misaligned answer content; the September policy removes only clear system artifacts and documents suspicious data-quality cases rather than manually repairing them.
- Exact human answers can recur under near-duplicate questions, so the canonical split keeps answer-linked question components together.
- The held-out test split should not be used for model or hyperparameter selection.

## License

No license has been chosen yet. It is pending approval from our challenge advisor.
