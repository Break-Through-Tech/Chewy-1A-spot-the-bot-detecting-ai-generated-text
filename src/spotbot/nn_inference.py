"""Transform-only inference for Aryaman's frozen TF-IDF neural network."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

import joblib
import numpy as np

from .preprocessing import normalize_text


def file_record(path: Path) -> dict:
    digest = hashlib.sha256()
    with path.open('rb') as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b''):
            digest.update(chunk)
    return {'bytes': path.stat().st_size, 'sha256': digest.hexdigest()}


def to_tf_sparse(matrix):
    import tensorflow as tf
    matrix = matrix.tocoo()
    return tf.sparse.reorder(tf.SparseTensor(
        indices=np.column_stack((matrix.row, matrix.col)),
        values=matrix.data.astype(np.float32), dense_shape=matrix.shape,
    ))


class FrozenNN:
    """Load only trusted local bundles: joblib is not safe for untrusted files."""

    def __init__(self, bundle_dir):
        from tensorflow import keras
        folder = Path(bundle_dir)
        self.metadata = json.loads((folder / 'metadata.json').read_text())
        for name, expected in self.metadata['files'].items():
            if file_record(folder / name) != expected:
                raise ValueError(f'Artifact checksum/size mismatch: {name}')
        if self.metadata['threshold'] != 0.5:
            raise ValueError('This experiment requires threshold 0.5')
        self.vectorizer = joblib.load(folder / 'vectorizer.joblib')
        self.model = keras.models.load_model(folder / 'model.keras', compile=False)

    def predict_proba(self, texts) -> np.ndarray:
        texts = list(texts)
        if not texts or not all(isinstance(text, str) and text.strip() for text in texts):
            raise ValueError('Expected nonempty strings')
        features = self.vectorizer.transform([normalize_text(text) for text in texts])
        return self.model.predict(to_tf_sparse(features), batch_size=256, verbose=0).ravel()

    def predict(self, text: str) -> dict:
        probability = float(self.predict_proba([text])[0])
        is_ai = probability >= 0.5
        return {'prediction': 'AI' if is_ai else 'Human', 'prob_ai': probability,
                'confidence': probability if is_ai else 1 - probability,
                'confidence_definition': 'Probability assigned to the predicted class; not calibrated.'}
