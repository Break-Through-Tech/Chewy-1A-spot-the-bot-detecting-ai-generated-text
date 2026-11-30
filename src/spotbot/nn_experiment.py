"""Aryaman's fixed 70/15/15 experiment; never the team's default evaluation."""
from __future__ import annotations

import argparse
import importlib.metadata
import json
import os
from pathlib import Path
import subprocess
import sys

import joblib
import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics import roc_auc_score
from sklearn.utils.class_weight import compute_class_weight

from .nn_inference import FrozenNN, file_record, to_tf_sparse
from .nn_robustness import DOMAINS, compare_cohort, json_scores, quality_flags, select_cohort
from .prepared import REPO_ROOT, load_prepared_splits

ROOT = REPO_ROOT / 'artifacts/nn_70_15_15'
REPORT = REPO_ROOT / 'reports/nn_70_15_15'
PARAPHRASER = 'humarin/chatgpt_paraphraser_on_T5_base'
REVISION = 'd3ab1136f6c3d3d2f8031d07551d2054a5372a50'
CONFIG = {
    'status': 'Aryaman 70/15/15 experimental pipeline', 'split_version': '70_15_15',
    'seed': 42, 'threshold': 0.5,
    'tfidf': {'max_features': 20000, 'ngram_range': [1, 2], 'min_df': 2,
              'max_df': 0.95, 'sublinear_tf': True},
    'hidden_units': [64, 32], 'dropout': [0.4, 0.3], 'hidden_activation': 'relu',
    'output_activation': 'sigmoid', 'optimizer': 'Adam', 'learning_rate': 0.001,
    'loss': 'binary_crossentropy', 'batch_size': 256, 'max_epochs': 20,
    'class_weight': 'balanced, calculated on training labels only',
    'early_stopping': {'monitor': 'val_loss', 'patience': 3, 'restore_best_weights': True},
    'selection_basis': 'Existing validation experiments in f599c13; five-seed mean F1 0.9832, std 0.0008, gap 0.0147. No test-based selection.',
}
GENERATION = {'model': PARAPHRASER, 'revision': REVISION, 'seed': 42, 'device': 'cpu',
              'do_sample': False, 'num_beams': 4, 'max_new_tokens': 192,
              'early_stopping': True, 'input_chunk_tokens': 120, 'prefix': 'paraphrase: '}


def write_json(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=2, allow_nan=False) + '\n')


def versions():
    names = ['numpy', 'pandas', 'scikit-learn', 'tensorflow', 'keras', 'torch',
             'transformers', 'sentencepiece', 'huggingface-hub', 'joblib']
    return {name: importlib.metadata.version(name) for name in names}


def local_paraphraser():
    import torch
    from transformers import AutoModelForSeq2SeqLM, AutoTokenizer
    torch.manual_seed(42)
    torch.set_num_threads(4)
    torch.use_deterministic_algorithms(True)
    kwargs = {'revision': REVISION, 'cache_dir': str(ROOT / 'hf-cache')}
    tokenizer = AutoTokenizer.from_pretrained(PARAPHRASER, **kwargs)
    model = AutoModelForSeq2SeqLM.from_pretrained(PARAPHRASER, use_safetensors=True, **kwargs).eval()
    return torch, tokenizer, model


def chunks(text, tokenizer):
    import re
    for sentence in re.split(r'(?<=[.!?])\s+|\n+', text.strip()):
        chunk = ''
        for word in sentence.split():
            candidate = (chunk + ' ' + word).strip()
            if len(tokenizer.encode(GENERATION['prefix'] + candidate)) > 120:
                if not chunk:
                    raise ValueError('Single word exceeds input budget')
                yield chunk
                chunk = word
            else:
                chunk = candidate
        if chunk:
            if len(tokenizer.encode(GENERATION['prefix'] + chunk)) > 120:
                raise ValueError('Chunk exceeds input budget')
            yield chunk


def train_and_test():
    import tensorflow as tf
    from tensorflow import keras
    from tensorflow.keras import layers
    ROOT.mkdir(parents=True, exist_ok=True)
    # Exclusive markers prevent accidentally repeating training or test selection.
    with (ROOT / 'training_started.json').open('x') as stream:
        json.dump(CONFIG, stream, indent=2)
    write_json(REPORT / 'selection.json', CONFIG)
    tf.config.threading.set_intra_op_parallelism_threads(4)
    tf.config.threading.set_inter_op_parallelism_threads(2)
    keras.utils.set_random_seed(42)
    tf.config.experimental.enable_op_determinism()
    train, val, test = load_prepared_splits(split_version='70_15_15')
    assert [len(f) for f in [train, val, test]] == [57246, 12269, 12255]
    cohort = select_cohort(train, val, test)
    cohort.to_csv(ROOT / 'original_cohort.csv', index=False)
    write_json(REPORT / 'cohort_manifest.json', {
        'seed': 42, 'origin': '70_15_15 test only', 'counts': {'human': 100, 'ai': 100},
        'per_domain_per_class': 20, 'unique_ids': cohort.example_id.nunique(),
        'cohort_file': file_record(ROOT / 'original_cohort.csv'),
        'question_answer_component_overlap_with_train_validation': 0,
    })
    args = dict(CONFIG['tfidf']); args['ngram_range'] = tuple(args['ngram_range'])
    vectorizer = TfidfVectorizer(**args)
    train_x = to_tf_sparse(vectorizer.fit_transform(train.text))
    val_x = to_tf_sparse(vectorizer.transform(val.text))
    weights = compute_class_weight(class_weight='balanced', classes=np.array([0, 1]), y=train.label)
    class_weights = {0: float(weights[0]), 1: float(weights[1])}
    model = keras.Sequential([
        layers.Input(shape=(20000,), sparse=True), layers.Dense(64, activation='relu'),
        layers.Dropout(0.4), layers.Dense(32, activation='relu'), layers.Dropout(0.3),
        layers.Dense(1, activation='sigmoid'),
    ])
    model.compile(optimizer=keras.optimizers.Adam(learning_rate=0.001),
                  loss='binary_crossentropy', metrics=['accuracy'])
    history = model.fit(train_x, train.label.to_numpy(), validation_data=(val_x, val.label.to_numpy()),
                        epochs=20, batch_size=256, class_weight=class_weights,
                        callbacks=[keras.callbacks.EarlyStopping(**CONFIG['early_stopping'])], verbose=2)
    bundle = ROOT / 'bundle'; bundle.mkdir()
    model.save(bundle / 'model.keras')
    joblib.dump(vectorizer, bundle / 'vectorizer.joblib')
    manifest = json.loads((REPO_ROOT / 'data/splits_70_15_15/manifest.json').read_text())
    metadata = {**CONFIG, 'labels': {'0': 'Human', '1': 'AI'}, 'class_weights': class_weights,
                'prepared_sha256': manifest['prepared_sha256'], 'versions': versions(),
                'python': sys.version.split()[0],
                'source_commit': subprocess.check_output(['git', 'rev-parse', 'HEAD'], cwd=REPO_ROOT, text=True).strip(),
                'files': {name: file_record(bundle / name) for name in ['model.keras', 'vectorizer.joblib']}}
    write_json(bundle / 'metadata.json', metadata)
    write_json(REPORT / 'training_history.json', history.history)
    with (ROOT / 'test_evaluation_started.json').open('x') as stream:
        json.dump({'configuration': CONFIG, 'note': 'Do not tune after this point'}, stream)
    probability = model.predict(to_tf_sparse(vectorizer.transform(test.text)), batch_size=256, verbose=0).ravel()
    metrics = json_scores(test.label, (probability >= 0.5).astype(int), test.source)
    metrics.update({'title': '70/15/15 Experimental Held-Out Test Results',
                    'examples': len(test), 'roc_auc': float(roc_auc_score(test.label, probability))})
    write_json(REPORT / 'final_test_metrics.json', metrics)
    sample = train.sort_values(['question_group_id', 'label', 'answer_index']).head(16).text.tolist()
    expected = model.predict(to_tf_sparse(vectorizer.transform(sample)), verbose=0).ravel()
    del model, vectorizer
    keras.backend.clear_session()
    reloaded = FrozenNN(bundle)
    actual = reloaded.predict_proba(sample)
    np.testing.assert_allclose(expected, actual, rtol=0, atol=1e-7)
    np.testing.assert_array_equal(expected >= 0.5, actual >= 0.5)
    write_json(REPORT / 'reload_verification.json', {'passed': True, 'sample': 'first 16 sorted training answers',
               'max_abs_probability_difference': float(np.max(np.abs(expected - actual))), 'threshold': 0.5})
    print(json.dumps(metrics), flush=True)


def generate():
    torch, tokenizer, model = local_paraphraser()
    cohort = pd.read_csv(ROOT / 'original_cohort.csv', keep_default_na=False)
    ai = cohort.loc[cohort.label.eq(1)]
    output = ROOT / 'paraphrased_cohort.csv'
    if output.exists():
        raise FileExistsError('Generation already started; inspect saved candidates rather than regenerate silently')
    rows = []
    for number, row in enumerate(ai.itertuples(index=False), 1):
        paraphrase, error, hit_limit = '', '', False
        try:
            generated = []
            for chunk in chunks(row.text, tokenizer):
                inputs = tokenizer('paraphrase: ' + chunk, return_tensors='pt', truncation=False)
                with torch.inference_mode():
                    tokens = model.generate(**inputs, do_sample=False, num_beams=4, max_new_tokens=192, early_stopping=True)
                if tokens[0, -1].item() != tokenizer.eos_token_id:
                    hit_limit = True
                generated.append(tokenizer.decode(tokens[0], skip_special_tokens=True).strip())
            paraphrase = ' '.join(generated)
        except Exception as exc:
            error = f'{type(exc).__name__}: {exc}'
        flags = quality_flags(row.text, paraphrase, error, hit_limit)
        rows.append({'example_id': row.example_id, 'question_group_id': row.question_group_id,
                     'component_id': row.component_id, 'answer_index': row.answer_index,
                     'source': row.source, 'label': 1, 'original_text': row.text,
                     'paraphrased_text': paraphrase, 'seed': 42,
                     'generation_configuration': json.dumps(GENERATION, sort_keys=True),
                     'original_chars': len(row.text), 'paraphrased_chars': len(paraphrase),
                     'original_words': len(row.text.split()), 'paraphrased_words': len(paraphrase.split()),
                     'length_ratio': len(paraphrase) / max(1, len(row.text)),
                     'review_status': 'NEEDS_REVIEW', 'quality_flags': ';'.join(flags),
                     'generation_error': error,
                     'structurally_valid': not any(f in flags for f in ['generation_error', 'empty', 'unchanged', 'token_limit'])})
        pd.DataFrame(rows).to_csv(output, index=False)
        print(f'Generated {number}/100; flags={flags}', flush=True)
    frame = pd.DataFrame(rows)
    duplicates = frame.paraphrased_text.str.strip().duplicated(keep=False) & frame.paraphrased_text.str.strip().ne('')
    frame.loc[duplicates, 'quality_flags'] += ';duplicate_paraphrase'
    detector = FrozenNN(ROOT / 'bundle')
    left = detector.vectorizer.transform(frame.original_text)
    right = detector.vectorizer.transform(frame.paraphrased_text)
    frame['frozen_tfidf_lexical_cosine'] = np.asarray(left.multiply(right).sum(axis=1)).ravel()
    low_cosine = frame.frozen_tfidf_lexical_cosine.lt(0.3)
    frame.loc[low_cosine, 'quality_flags'] += ';low_lexical_similarity'
    frame.to_csv(output, index=False)
    frame[['example_id', 'source', 'review_status', 'structurally_valid', 'quality_flags',
           'length_ratio', 'frozen_tfidf_lexical_cosine', 'generation_error']].to_csv(
               REPORT / 'quality_review.csv', index=False)
    report = {'rows': len(frame), 'structurally_valid': int(frame.structurally_valid.sum()),
              'needs_review': len(frame), 'human_approved': 0,
              'generation_errors': int(frame.generation_error.ne('').sum()),
              'duplicate_paraphrase_rows': int(duplicates.sum()),
              'flag_counts': frame.quality_flags.str.split(';').explode().loc[lambda s: s.ne('')].value_counts().to_dict(),
              'length_ratio': frame.length_ratio.describe().to_dict(),
              'limitation': 'Lexical cosine, numeric checks and length flags do not verify semantic equivalence. All candidates need human review.'}
    write_json(REPORT / 'quality_report.json', report)
    write_json(REPORT / 'generation_manifest.json', {**GENERATION, 'versions': versions(),
               'input': file_record(ROOT / 'original_cohort.csv'), 'output': file_record(output),
               'quality_review': 'No human approvals; all NEEDS_REVIEW'})


def evaluate():
    cohort = pd.read_csv(ROOT / 'original_cohort.csv', keep_default_na=False)
    paraphrases = pd.read_csv(ROOT / 'paraphrased_cohort.csv', keep_default_na=False)
    detector = FrozenNN(ROOT / 'bundle')
    summary, baseline, after, detail = compare_cohort(cohort, paraphrases, detector)
    full_baseline = baseline.copy()
    if len(baseline) != len(cohort):
        full_baseline = cohort.copy()
        full_baseline['prob_ai'] = detector.predict_proba(full_baseline.text)
        full_baseline['prediction'] = (full_baseline.prob_ai >= 0.5).astype(int)
    full_baseline.to_csv(ROOT / 'all_original_predictions.csv', index=False)
    summary['original_200_baseline'] = json_scores(full_baseline.label, full_baseline.prediction, full_baseline.source)
    summary['excluded_generation_ids'] = paraphrases.loc[~paraphrases.structurally_valid, 'example_id'].tolist()
    for name, frame in [('baseline_predictions', baseline), ('paraphrased_predictions', after), ('ai_pairs', detail)]:
        frame.to_csv(ROOT / f'{name}.csv', index=False)
    write_json(REPORT / 'robustness_metrics.json', summary)
    files = [p for p in ROOT.rglob('*') if p.is_file() and 'hf-cache' not in p.parts]
    write_json(REPORT / 'artifact_manifest.json', {str(p.relative_to(REPO_ROOT)): file_record(p) for p in files})
    print(json.dumps(summary), flush=True)
    write_results_document(summary)


def write_results_document(summary):
    test = json.loads((REPORT / 'final_test_metrics.json').read_text())
    quality = json.loads((REPORT / 'quality_report.json').read_text())
    reload = json.loads((REPORT / 'reload_verification.json').read_text())
    lines = ['# Aryaman 70/15/15 experimental results', '',
             'Validation selected the fixed 64→32 configuration before this final run. '
             'Earlier five-seed validation F1: 0.9832 ± 0.0008; mean gap 0.0147. '
             'This is not the team canonical 80/10/10 evaluation.', '',
             '## 70/15/15 Experimental Held-Out Test Results', '',
             f"Examples: {test['examples']}; macro-F1: {test['macro_f1']:.6f}; "
             f"accuracy: {test['accuracy']:.6f}; ROC-AUC: {test['roc_auc']:.6f}.", '',
             '| Class | Precision | Recall |', '|---|---:|---:|']
    for label, values in test['per_class'].items():
        lines.append(f"| {label} | {values['precision']:.6f} | {values['recall']:.6f} |")
    lines += ['', f"Confusion matrix (true rows/predicted columns; Human, AI): {test['confusion_matrix']}", '',
              '| Test domain | Macro-F1 | Accuracy |', '|---|---:|---:|']
    for domain, values in test['per_domain'].items():
        lines.append(f"| {domain} | {values['macro_f1']:.6f} | {values['accuracy']:.6f} |")
    lines += ['', '## Paired robustness results', '',
              'The new cohort is sampled only from the 70/15/15 test set, seed 42: '
              '20 AI and 20 human answers per domain. The same human controls are used twice. '
              'Only AI text changes; no model, vectorizer, or threshold is fitted here.', '',
              '| Condition | Macro-F1 | Accuracy | AI recall | Human recall |', '|---|---:|---:|---:|---:|']
    for name in ['baseline', 'paraphrased']:
        values = summary[name]
        lines.append(f"| {name} | {values['macro_f1']:.6f} | {values['accuracy']:.6f} | "
                     f"{values['per_class']['ai']['recall']:.6f} | {values['per_class']['human']['recall']:.6f} |")
    lines += ['', 'Changes are paraphrased minus original (score units, not percentage points).', '',
              '| Change | Value |', '|---|---:|']
    for key, value in summary['degradation'].items():
        lines.append(f'| {key} | {value} |')
    lines += ['', '| Domain | Original AI recall | Paraphrased AI recall | Recall change | AI→Human rate | Mean probability change |',
              '|---|---:|---:|---:|---:|---:|']
    for domain, values in summary['per_domain'].items():
        lines.append(f"| {domain} | {values['baseline_ai_recall']:.6f} | {values['paraphrased_ai_recall']:.6f} | "
                     f"{values['ai_recall_change']:.6f} | {values['ai_to_human_flip_rate']:.6f} | {values['mean_probability_change']:.6f} |")
    lines += ['', 'Strongest domains by paraphrased AI recall: ' + ', '.join(summary['strongest_domains_by_paraphrased_ai_recall']),
              'Weakest domains by paraphrased AI recall: ' + ', '.join(summary['weakest_domains_by_paraphrased_ai_recall']), '',
              '## Quality and handoff', '',
              f"Generated attempts: {quality['rows']}; structurally valid: {quality['structurally_valid']}; "
              f"NEEDS_REVIEW: {quality['needs_review']}; human-approved: 0.", '',
              'All structurally valid candidates are included, even if quality flags remain. '
              'There is no semantically approved subset. Lexical similarity, number checks and '
              'length checks cannot establish meaning preservation. AI→Human rate uses all '
              'eligible AI pairs; conditional evasion uses only originally detected pairs. '
              'One paraphrase configuration is not a strength curve or external generalization test.', '',
              f"Fresh reload verified: {reload['passed']}; max probability difference: {reload['max_abs_probability_difference']}.", '',
              'See README.md here for regeneration/inference commands, quality_review.csv for per-answer '
              'flags, and artifact_manifest.json for generated paths, sizes and checksums. '
              'Hand off the entire trusted bundle to the app owners; never refit at inference.']
    (REPORT / 'results.md').write_text('\n'.join(lines) + '\n')


def main():
    parser = argparse.ArgumentParser(__doc__)
    parser.add_argument('phase', choices=['preflight', 'train-test', 'generate', 'evaluate'])
    args = parser.parse_args()
    os.environ.setdefault('HF_HOME', str(ROOT / 'hf-cache'))
    os.environ.setdefault('HF_HUB_DISABLE_XET', '1')
    os.environ.setdefault('TOKENIZERS_PARALLELISM', 'false')
    if args.phase == 'preflight':
        local_paraphraser()
        print('Paraphraser loaded; dependencies:', versions(), flush=True)
    elif args.phase == 'train-test': train_and_test()
    elif args.phase == 'generate': generate()
    else: evaluate()


if __name__ == '__main__':
    main()
