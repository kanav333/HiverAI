"""TF-IDF retrieval over the training split of past (email, reply) pairs.

No embedding API or extra key needed - this runs entirely locally via scikit-learn,
and is what grounds the generator's few-shot prompt in real past tickets.
"""
from __future__ import annotations

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

from src.schema import EmailExample


class TfidfRetriever:
    def __init__(self, corpus: list[EmailExample]):
        self.corpus = corpus
        texts = [ex.full_incoming_text() for ex in corpus]
        self.vectorizer = TfidfVectorizer(stop_words="english", max_features=5000)
        self.matrix = self.vectorizer.fit_transform(texts)

    def top_k(self, query_text: str, k: int = 3) -> list[EmailExample]:
        query_vec = self.vectorizer.transform([query_text])
        sims = cosine_similarity(query_vec, self.matrix)[0]
        top_idx = sims.argsort()[::-1][:k]
        return [self.corpus[i] for i in top_idx]

    def similarity(self, text_a: str, text_b: str) -> float:
        """Cosine similarity between two arbitrary texts, using this corpus's vocabulary.

        Used as a weak baseline metric in the evaluator, not for retrieval.
        """
        vecs = self.vectorizer.transform([text_a, text_b])
        return float(cosine_similarity(vecs[0], vecs[1])[0][0])
