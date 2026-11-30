# Aryaman 70/15/15 experimental results

Validation selected the fixed 64→32 configuration before this final run. Earlier five-seed validation F1: 0.9832 ± 0.0008; mean gap 0.0147. This is not the team canonical 80/10/10 evaluation.

## 70/15/15 Experimental Held-Out Test Results

Examples: 12255; macro-F1: 0.983545; accuracy: 0.985639; ROC-AUC: 0.998751.

| Class | Precision | Recall |
|---|---:|---:|
| human | 0.991681 | 0.987158 |
| ai | 0.972987 | 0.982411 |

Confusion matrix (true rows/predicted columns; Human, AI): [[8225, 107], [69, 3854]]

| Test domain | Macro-F1 | Accuracy |
|---|---:|---:|
| finance | 0.989654 | 0.989699 |
| medicine | 1.000000 | 1.000000 |
| open_qa | 0.890772 | 0.918079 |
| reddit_eli5 | 0.987034 | 0.990263 |
| wiki_csai | 0.956164 | 0.956175 |

## Paired robustness results

The new cohort is sampled only from the 70/15/15 test set, seed 42: 20 AI and 20 human answers per domain. The same human controls are used twice. Only AI text changes; no model, vectorizer, or threshold is fitted here.

| Condition | Macro-F1 | Accuracy | AI recall | Human recall |
|---|---:|---:|---:|---:|
| baseline | 0.964992 | 0.965000 | 0.980000 | 0.950000 |
| paraphrased | 0.889603 | 0.890000 | 0.830000 | 0.950000 |

Changes are paraphrased minus original (score units, not percentage points).

| Change | Value |
|---|---:|
| baseline_ai_recall | 0.98 |
| paraphrased_ai_recall | 0.83 |
| ai_recall_change | -0.15000000000000002 |
| ai_to_human_flip_rate | 0.15 |
| conditional_evasion_rate | 0.15306122448979592 |
| mean_probability_change | -0.17758838832378387 |
| median_probability_change | -0.011494427919387817 |
| n_ai | 100 |
| macro_f1_change | -0.07538955397842884 |
| accuracy_change | -0.07499999999999996 |

| Domain | Original AI recall | Paraphrased AI recall | Recall change | AI→Human rate | Mean probability change |
|---|---:|---:|---:|---:|---:|
| finance | 1.000000 | 0.950000 | -0.050000 | 0.050000 | -0.086870 |
| medicine | 1.000000 | 0.950000 | -0.050000 | 0.050000 | -0.079926 |
| open_qa | 0.900000 | 0.700000 | -0.200000 | 0.200000 | -0.204438 |
| reddit_eli5 | 1.000000 | 0.900000 | -0.100000 | 0.100000 | -0.124289 |
| wiki_csai | 1.000000 | 0.650000 | -0.350000 | 0.350000 | -0.392419 |

Strongest domains by paraphrased AI recall: finance, medicine
Weakest domains by paraphrased AI recall: wiki_csai

## Quality and handoff

Generated attempts: 100; structurally valid: 100; NEEDS_REVIEW: 100; human-approved: 0.

All structurally valid candidates are included, even if quality flags remain. There is no semantically approved subset. Lexical similarity, number checks and length checks cannot establish meaning preservation. AI→Human rate uses all eligible AI pairs; conditional evasion uses only originally detected pairs. One paraphrase configuration is not a strength curve or external generalization test.

Fresh reload verified: True; max probability difference: 0.0.

See README.md here for regeneration/inference commands, quality_review.csv for per-answer flags, and artifact_manifest.json for generated paths, sizes and checksums. Hand off the entire trusted bundle to the app owners; never refit at inference.
