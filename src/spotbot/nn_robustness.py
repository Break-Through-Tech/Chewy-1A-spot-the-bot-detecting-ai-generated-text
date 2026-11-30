"""Paired cohorts, conservative quality flags, and frozen-prediction comparisons."""
from __future__ import annotations

import re

import numpy as np
import pandas as pd

from .evaluation import evaluate_predictions
from .preprocessing import normalize_text

DOMAINS = ['finance', 'medicine', 'open_qa', 'reddit_eli5', 'wiki_csai']
KEY = ['question_group_id', 'label', 'answer_index']


def example_ids(frame):
    return frame.question_group_id.astype(str) + ':' + frame.label.astype(int).astype(str) + ':' + frame.answer_index.astype(int).astype(str)


def select_cohort(train, validation, test, seed=42, per_cell=20):
    for other in [train, validation]:
        for column in ['question_group_id', 'component_id', 'text']:
            if set(test[column]) & set(other[column]):
                raise ValueError(f'Test overlaps training/validation: {column}')
    if not test.split.eq('test').all():
        raise ValueError('Cohort must come from test only')
    rows = []
    for source in DOMAINS:
        for label in [0, 1]:
            pool = test.loc[test.source.eq(source) & test.label.eq(label)].sort_values(KEY)
            rows.append(pool.sample(n=per_cell, random_state=seed))
    cohort = pd.concat(rows, ignore_index=True)
    cohort['example_id'] = example_ids(cohort)
    if cohort.example_id.duplicated().any():
        raise ValueError('Duplicate stable answer IDs')
    return cohort


def quality_flags(original, paraphrased, error='', hit_limit=False):
    """Heuristics flag review needs; none establish semantic equivalence."""
    flags = []
    if error:
        flags.append('generation_error')
    if not isinstance(paraphrased, str) or not paraphrased.strip():
        flags.append('empty')
        return flags
    if normalize_text(paraphrased) == normalize_text(original):
        flags.append('unchanged')
    if hit_limit:
        flags.append('token_limit')
    ratio = len(paraphrased) / max(1, len(original))
    if ratio < 0.7 or ratio > 1.5:
        flags.append('length_ratio')
    numbers = lambda s: set(re.findall(r'\b\d+(?:[.,]\d+)*\b', s))
    if numbers(original) != numbers(paraphrased):
        flags.append('changed_numbers')
    if re.search(r'<(?:pad|unk)>|</s>', paraphrased):
        flags.append('special_token_artifact')
    return flags


def json_scores(truth, predictions, source):
    result = evaluate_predictions(truth, predictions, source)
    def convert(scores):
        return {'macro_f1': scores['macro_f1'], 'accuracy': scores['accuracy'],
                'per_class': scores['per_class'].to_dict('index'),
                'confusion_matrix': scores['confusion_matrix'].tolist()}
    return {**convert(result), 'per_domain': {domain: convert(s) for domain, s in result['per_domain'].items()}}


def compare_cohort(cohort, paraphrases, detector):
    """Only structurally valid AI pairs, with the same human controls twice."""
    if cohort.example_id.duplicated().any() or paraphrases.example_id.duplicated().any():
        raise ValueError('Duplicate IDs')
    ai = cohort.loc[cohort.label.eq(1)]
    if set(ai.example_id) != set(paraphrases.example_id):
        raise ValueError('Missing/extra AI pairs')
    pairs = ai.merge(paraphrases, on='example_id', suffixes=('', '_generated'), validate='one_to_one')
    for column in ['label', 'source', 'original_text']:
        expected = pairs['text'] if column == 'original_text' else pairs[column]
        actual = pairs[column] if column == 'original_text' else pairs[column + '_generated']
        if not expected.equals(actual):
            raise ValueError(f'Misaligned pair metadata: {column}')
    pairs = pairs.loc[pairs.structurally_valid].copy()
    if pairs.empty:
        raise ValueError('No structurally valid AI paraphrases')
    baseline = cohort.loc[cohort.label.eq(0) | cohort.example_id.isin(pairs.example_id)].copy()
    after = baseline.copy()
    replacements = pairs.set_index('example_id').paraphrased_text
    mask = after.label.eq(1)
    after.loc[mask, 'text'] = after.loc[mask, 'example_id'].map(replacements)
    for frame in [baseline, after]:
        frame['prob_ai'] = detector.predict_proba(frame.text)
        frame['prediction'] = (frame.prob_ai >= 0.5).astype(int)
    human = baseline.label.eq(0)
    np.testing.assert_allclose(baseline.loc[human, 'prob_ai'], after.loc[human, 'prob_ai'], atol=1e-7, rtol=0)
    np.testing.assert_array_equal(baseline.loc[human, 'prediction'], after.loc[human, 'prediction'])
    before_scores = json_scores(baseline.label, baseline.prediction, baseline.source)
    after_scores = json_scores(after.label, after.prediction, after.source)
    detail = baseline.loc[~human, ['example_id', 'source', 'prob_ai', 'prediction']].merge(
        after.loc[~human, ['example_id', 'prob_ai', 'prediction']], on='example_id', suffixes=('_original', '_paraphrased'), validate='one_to_one')
    detail['probability_delta'] = detail.prob_ai_paraphrased - detail.prob_ai_original
    detail['ai_to_human_flip'] = detail.prediction_original.eq(1) & detail.prediction_paraphrased.eq(0)
    def shifts(frame):
        caught = frame.prediction_original.eq(1).sum()
        return {'baseline_ai_recall': float(frame.prediction_original.mean()),
                'paraphrased_ai_recall': float(frame.prediction_paraphrased.mean()),
                'ai_recall_change': float(frame.prediction_paraphrased.mean() - frame.prediction_original.mean()),
                'ai_to_human_flip_rate': float(frame.ai_to_human_flip.mean()),
                'conditional_evasion_rate': float(frame.ai_to_human_flip.sum() / caught) if caught else None,
                'mean_probability_change': float(frame.probability_delta.mean()),
                'median_probability_change': float(frame.probability_delta.median()), 'n_ai': len(frame)}
    summary = {'baseline': before_scores, 'paraphrased': after_scores,
               'degradation': {**shifts(detail),
                   'macro_f1_change': after_scores['macro_f1'] - before_scores['macro_f1'],
                   'accuracy_change': after_scores['accuracy'] - before_scores['accuracy']},
               'per_domain': {d: shifts(f) for d, f in detail.groupby('source')},
               'semantically_approved_subset': None,
               'limitation': 'All candidates await human semantic review. Automated checks are not human approval.'}
    recalls = {d: values['paraphrased_ai_recall'] for d, values in summary['per_domain'].items()}
    summary['strongest_domains_by_paraphrased_ai_recall'] = [d for d, r in recalls.items() if r == max(recalls.values())]
    summary['weakest_domains_by_paraphrased_ai_recall'] = [d for d, r in recalls.items() if r == min(recalls.values())]
    detail = detail.rename(columns={'prob_ai_original': 'original_prob_ai', 'prob_ai_paraphrased': 'paraphrased_prob_ai',
                                    'prediction_original': 'original_prediction', 'prediction_paraphrased': 'paraphrased_prediction'})
    return summary, baseline, after, detail
