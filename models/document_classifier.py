"""Document classifier using TF-IDF + CalibratedClassifierCV(LinearSVC)."""

import os
import logging
import numpy as np

logger = logging.getLogger(__name__)


class DocumentClassifier:
    """Classify documents into predefined categories."""

    CATEGORIES = ['General Document', 'Invoice', 'Letter', 'Receipt', 'Report']

    def __init__(self, model_path=None):
        from config import Config
        self.model_path = model_path or Config.MODEL_PATH
        self.vectorizer = None
        self.classifier = None
        self.model_loaded = False
        self._load_model()

    def _load_model(self):
        """Load saved vectorizer and classifier from disk."""
        try:
            import joblib
        except ImportError:
            logger.error("joblib not installed.")
            return

        vec_path = os.path.join(self.model_path, 'tfidf_vectorizer.joblib')
        clf_path = os.path.join(self.model_path, 'document_classifier.joblib')

        if os.path.exists(vec_path) and os.path.exists(clf_path):
            try:
                self.vectorizer = joblib.load(vec_path)
                self.classifier = joblib.load(clf_path)
                self.model_loaded = True
                logger.info("Document classifier loaded successfully.")
            except Exception as e:
                logger.error(f"Failed to load classifier: {e}")
                self.model_loaded = False
        else:
            logger.warning("Classifier model files not found. Run training/train_classifier.py first.")

    def classify(self, text):
        """Classify document text.

        Returns:
            dict with keys: category, confidence, all_scores, error
        """
        default = {
            'category': 'General Document',
            'confidence': 0.0,
            'all_scores': {c: 0.0 for c in self.CATEGORIES},
            'error': None
        }

        if not self.model_loaded:
            default['error'] = 'Classification model not loaded.'
            return default

        if not text or len(text.strip()) < 10:
            default['error'] = 'Text too short for classification.'
            return default

        try:
            X = self.vectorizer.transform([text])
            probas = self.classifier.predict_proba(X)[0]
            classes = list(self.classifier.classes_)
            all_scores = {cls: float(prob) for cls, prob in zip(classes, probas)}

            best_idx = int(np.argmax(probas))
            category = classes[best_idx]
            confidence = float(probas[best_idx])

            return {
                'category': category,
                'confidence': confidence,
                'all_scores': all_scores,
                'error': None
            }
        except Exception as e:
            logger.error(f"Classification failed: {e}")
            default['error'] = str(e)
            return default

    def is_loaded(self):
        """Return whether the model is loaded."""
        return self.model_loaded
