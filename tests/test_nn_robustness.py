import numpy as np
import pandas as pd
import pytest

from spotbot.nn_robustness import DOMAINS, compare_cohort, quality_flags, select_cohort


def fixture_frames():
    rows = []
    for domain in DOMAINS:
        for label in [0, 1]:
            for i in range(3):
                key = f'{domain}-{label}-{i}'
                rows.append({'question_group_id': key, 'component_id': 'c-' + key,
                             'source': domain, 'label': label, 'answer_index': 0,
                             'split': 'test', 'text': f'{label} original {key}'})
    test = pd.DataFrame(rows)
    train = test.iloc[:1].copy().assign(question_group_id='train', component_id='train', text='train')
    val = train.assign(question_group_id='val', component_id='val', text='val')
    return train, val, test


def test_cohort_is_deterministic_balanced_held_out_and_preserves_ids():
    train, val, test = fixture_frames()
    first = select_cohort(train, val, test, per_cell=2)
    second = select_cohort(train, val, test.iloc[::-1], per_cell=2)
    pd.testing.assert_frame_equal(first, second)
    assert len(first) == 20
    assert first.groupby(['source', 'label']).size().eq(2).all()
    assert first.example_id.is_unique
    assert first.split.eq('test').all()


@pytest.mark.parametrize('column', ['question_group_id', 'component_id', 'text'])
def test_cohort_rejects_leakage(column):
    train, val, test = fixture_frames()
    train.loc[train.index[0], column] = test.iloc[0][column]
    with pytest.raises(ValueError, match='overlaps'):
        select_cohort(train, val, test, per_cell=2)


@pytest.mark.parametrize('text,kwargs,flag', [
    ('', {}, 'empty'), ('original', {}, 'unchanged'),
    ('changed', {'error': 'failure'}, 'generation_error'),
    ('changed', {'hit_limit': True}, 'token_limit'),
    ('changed 999', {}, 'changed_numbers'),
])
def test_generation_flags_never_imply_semantic_approval(text, kwargs, flag):
    assert flag in quality_flags('original', text, **kwargs)


class Detector:
    def predict_proba(self, texts):
        return np.array([0.9 if text.startswith('1 original') else 0.1 for text in texts])


def paired_fixture():
    train, val, test = fixture_frames()
    cohort = select_cohort(train, val, test, per_cell=1)
    ai = cohort.loc[cohort.label.eq(1)]
    paraphrases = ai[['example_id', 'source', 'label']].copy()
    paraphrases['original_text'] = ai.text
    paraphrases['paraphrased_text'] = 'changed'
    paraphrases['structurally_valid'] = True
    return cohort, paraphrases


def test_paired_metrics_probability_degradation_and_unchanged_controls():
    cohort, paraphrases = paired_fixture()
    scores, before, after, detail = compare_cohort(cohort, paraphrases.iloc[::-1], Detector())
    assert scores['baseline']['macro_f1'] == 1
    assert scores['paraphrased']['macro_f1'] == pytest.approx(1 / 3)
    assert scores['degradation']['ai_recall_change'] == -1
    assert scores['degradation']['ai_to_human_flip_rate'] == 1
    assert scores['degradation']['mean_probability_change'] == pytest.approx(-0.8)
    assert set(scores['per_domain']) == set(DOMAINS)
    assert before.loc[before.label.eq(0), 'prob_ai'].equals(after.loc[after.label.eq(0), 'prob_ai'])
    assert len(detail) == 5
    assert scores['semantically_approved_subset'] is None


def test_invalid_generations_are_accounted_for_without_unmatched_baselines():
    cohort, paraphrases = paired_fixture()
    paraphrases.loc[paraphrases.index[0], 'structurally_valid'] = False
    scores, before, after, detail = compare_cohort(cohort, paraphrases, Detector())
    assert len(before) == len(after) == 9
    assert len(detail) == 4


@pytest.mark.parametrize('problem', ['missing', 'label', 'source', 'original_text'])
def test_pairing_rejects_misalignment(problem):
    cohort, paraphrases = paired_fixture()
    if problem == 'missing':
        paraphrases = paraphrases.iloc[:-1]
    elif problem == 'label':
        paraphrases.loc[paraphrases.index[0], 'label'] = 0
    else:
        paraphrases.loc[paraphrases.index[0], problem] = 'wrong'
    with pytest.raises(ValueError):
        compare_cohort(cohort, paraphrases, Detector())


def test_inference_contract_never_fits_and_defines_confidence():
    from spotbot.nn_inference import FrozenNN
    detector = FrozenNN.__new__(FrozenNN)
    detector.predict_proba = lambda texts: np.array([0.7])
    result = detector.predict('example')
    assert result['prediction'] == 'AI'
    assert result['prob_ai'] == pytest.approx(0.7)
    assert result['confidence'] == pytest.approx(0.7)
    detector.predict_proba = lambda texts: np.array([0.2])
    assert detector.predict('example')['confidence'] == pytest.approx(0.8)
    detector.predict_proba = lambda texts: np.array([0.5])
    assert detector.predict('example')['prediction'] == 'AI'


def test_bundle_tampering_is_rejected_before_deserialization(tmp_path):
    import json
    from spotbot.nn_inference import FrozenNN, file_record
    artifact = tmp_path / 'vectorizer.joblib'
    artifact.write_bytes(b'original')
    metadata = {'files': {'vectorizer.joblib': file_record(artifact)}, 'threshold': 0.5}
    (tmp_path / 'metadata.json').write_text(json.dumps(metadata))
    artifact.write_bytes(b'tampered')
    with pytest.raises(ValueError, match='checksum'):
        FrozenNN(tmp_path)


def test_human_predictions_cannot_flip_even_with_tiny_probability_drift():
    cohort, paraphrases = paired_fixture()
    class DriftingDetector:
        calls = 0
        def predict_proba(self, texts):
            self.calls += 1
            return np.full(len(texts), 0.5 + (1e-8 if self.calls == 2 else -1e-8))
    with pytest.raises(AssertionError):
        compare_cohort(cohort, paraphrases, DriftingDetector())


def test_inference_reuses_training_normalization_and_only_transforms(monkeypatch):
    import spotbot.nn_inference as inference
    class Vectorizer:
        seen = None
        def transform(self, texts):
            self.seen = texts
            return texts
        def fit(self, *args):
            pytest.fail('Inference must not fit')
    class Model:
        def predict(self, features, **kwargs):
            return np.array([[0.8]])
    detector = inference.FrozenNN.__new__(inference.FrozenNN)
    detector.vectorizer = Vectorizer()
    detector.model = Model()
    monkeypatch.setattr(inference, 'to_tf_sparse', lambda matrix: matrix)
    detector.predict_proba(['Ａ   test\ntext'])
    assert detector.vectorizer.seen == ['A test text']
