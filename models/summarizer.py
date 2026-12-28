"""Document summariser – HuggingFace abstractive + TF-IDF extractive fallback."""

import re
import logging
import math

logger = logging.getLogger(__name__)


class DocumentSummarizer:
    """Summarise documents with an abstractive model or an extractive fallback."""

    def __init__(self):
        self.summarizer_pipeline = None
        self.model_loaded = False
        self._is_text2text = False
        self._load_model()

    # ------------------------------------------------------------------
    # Model loading
    # ------------------------------------------------------------------

    def _load_model(self):
        """Attempt to load the HuggingFace summarisation pipeline."""
        try:
            from transformers import pipeline as hf_pipeline
            # Try summarization pipeline first (transformers < v5)
            try:
                self.summarizer_pipeline = hf_pipeline(
                    "summarization",
                    model="sshleifer/distilbart-cnn-12-6",
                    device=-1,  # CPU
                )
                self.model_loaded = True
                logger.info("Loaded distilbart-cnn-12-6 summarisation model.")
                return
            except Exception as e1:
                logger.info(f"Summarization pipeline not available: {e1}")

            # transformers v5+: try text2text-generation with the same model
            try:
                self.summarizer_pipeline = hf_pipeline(
                    "text2text-generation",
                    model="sshleifer/distilbart-cnn-12-6",
                    device=-1,
                )
                self.model_loaded = True
                self._is_text2text = True
                logger.info("Loaded distilbart-cnn-12-6 via text2text-generation pipeline.")
                return
            except Exception as e2:
                logger.info(f"text2text-generation pipeline failed: {e2}")

            logger.warning("HuggingFace model unavailable – using extractive fallback.")
            self.model_loaded = False
        except Exception as e:
            logger.warning(f"HuggingFace not installed – using extractive fallback. ({e})")
            self.model_loaded = False

    def is_model_loaded(self):
        return self.model_loaded

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def summarize(self, text, mode='short'):
        """Summarise *text* in 'short' or 'detailed' mode.

        Returns:
            dict: summary, key_points, keywords, method, error
        """
        if not text or len(text.strip()) < 50:
            return {
                'summary': text.strip() if text else 'No text to summarise.',
                'key_points': [],
                'keywords': [],
                'method': 'none',
                'error': 'Text too short for summarisation.'
            }

        try:
            if self.model_loaded:
                summary = self._abstractive(text, mode)
                method = 'abstractive'
            else:
                summary = self._extractive(text, mode)
                method = 'extractive'
        except Exception as e:
            logger.error(f"Summarisation error: {e}")
            summary = self._extractive(text, mode)
            method = 'extractive'

        key_points = self._key_points(text, 5 if mode == 'short' else 10)
        keywords = self._keywords(text, 10 if mode == 'short' else 15)

        return {
            'summary': summary,
            'key_points': key_points,
            'keywords': keywords,
            'method': method,
            'error': None,
        }

    # ------------------------------------------------------------------
    # Abstractive (HuggingFace)
    # ------------------------------------------------------------------

    def _abstractive(self, text, mode):
        if mode == 'short':
            max_len, min_len = 130, 30
        else:
            max_len, min_len = 300, 100

        chunks = self._chunk_text(text, max_words=800)
        summaries = []
        for chunk in chunks:
            if len(chunk.split()) < 20:
                summaries.append(chunk)
                continue
            try:
                if self._is_text2text:
                    out = self.summarizer_pipeline(
                        chunk,
                        max_new_tokens=max_len,
                        do_sample=False,
                        truncation=True,
                    )
                    summaries.append(out[0]['generated_text'])
                else:
                    out = self.summarizer_pipeline(
                        chunk,
                        max_length=max_len,
                        min_length=min(min_len, len(chunk.split())),
                        do_sample=False,
                        truncation=True,
                    )
                    summaries.append(out[0]['summary_text'])
            except Exception as e:
                logger.warning(f"Chunk summarisation failed: {e}")
                summaries.append(chunk[:500])

        combined = ' '.join(summaries)
        # If we had multiple chunks, do a second pass to unify
        if len(chunks) > 1 and len(combined.split()) > max_len:
            try:
                if self._is_text2text:
                    out = self.summarizer_pipeline(
                        combined[:3000],
                        max_new_tokens=max_len,
                        do_sample=False,
                        truncation=True,
                    )
                    combined = out[0]['generated_text']
                else:
                    out = self.summarizer_pipeline(
                        combined[:3000],
                        max_length=max_len,
                        min_length=min_len,
                        do_sample=False,
                        truncation=True,
                    )
                    combined = out[0]['summary_text']
            except Exception:
                pass
        return combined.strip()

    # ------------------------------------------------------------------
    # Extractive fallback (TF-IDF sentence scoring)
    # ------------------------------------------------------------------

    def _extractive(self, text, mode):
        n = 3 if mode == 'short' else 7
        return self._top_sentences(text, n)

    @staticmethod
    def _split_sentences(text):
        """Split text into sentences with a simple regex."""
        parts = re.split(r'(?<=[.!?])\s+', text.strip())
        return [s.strip() for s in parts if len(s.strip()) > 10]

    def _top_sentences(self, text, n):
        """Return the top-n sentences by TF-IDF score, in original order."""
        sentences = self._split_sentences(text)
        if not sentences:
            return text[:500]
        if len(sentences) <= n:
            return ' '.join(sentences)

        try:
            from sklearn.feature_extraction.text import TfidfVectorizer
            vec = TfidfVectorizer(stop_words='english')
            tfidf = vec.fit_transform(sentences)
            scores = tfidf.sum(axis=1).A1  # sum of TF-IDF per sentence
            ranked = sorted(range(len(scores)), key=lambda i: scores[i], reverse=True)
            top_indices = sorted(ranked[:n])  # preserve original order
            return ' '.join(sentences[i] for i in top_indices)
        except Exception as e:
            logger.warning(f"TF-IDF extraction failed: {e}")
            return ' '.join(sentences[:n])

    # ------------------------------------------------------------------
    # Keywords & key-points
    # ------------------------------------------------------------------

    def _keywords(self, text, top_n=10):
        """Extract keywords via TF-IDF term scores."""
        try:
            from sklearn.feature_extraction.text import TfidfVectorizer
            vec = TfidfVectorizer(
                stop_words='english',
                max_features=200,
                ngram_range=(1, 2),
            )
            tfidf = vec.fit_transform([text])
            names = vec.get_feature_names_out()
            scores = tfidf.toarray()[0]
            indices = scores.argsort()[::-1]
            kws = []
            for idx in indices:
                word = names[idx]
                if len(word) > 2 and word not in kws:
                    kws.append(word)
                if len(kws) >= top_n:
                    break
            return kws
        except Exception as e:
            logger.warning(f"Keyword extraction failed: {e}")
            return []

    def _key_points(self, text, num):
        """Return key sentences as bullet points."""
        sentences = self._split_sentences(text)
        if not sentences:
            return []
        if len(sentences) <= num:
            return sentences

        try:
            from sklearn.feature_extraction.text import TfidfVectorizer
            vec = TfidfVectorizer(stop_words='english')
            tfidf = vec.fit_transform(sentences)
            scores = tfidf.sum(axis=1).A1
            ranked = sorted(range(len(scores)), key=lambda i: scores[i], reverse=True)
            top_indices = sorted(ranked[:num])
            return [sentences[i] for i in top_indices]
        except Exception:
            return sentences[:num]

    # ------------------------------------------------------------------
    # Utilities
    # ------------------------------------------------------------------

    @staticmethod
    def _chunk_text(text, max_words=800):
        """Split text into chunks of roughly *max_words* words."""
        words = text.split()
        if len(words) <= max_words:
            return [text]
        chunks = []
        for i in range(0, len(words), max_words):
            chunks.append(' '.join(words[i:i + max_words]))
        return chunks
