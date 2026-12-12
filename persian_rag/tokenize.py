"""Tokenizers: raw whitespace baseline vs Rishe normalization/tokenization/lemmatization."""
from __future__ import annotations
import re

_PUNCT = re.compile(r"[^\w\u200c]+", re.UNICODE)

def raw_tokenize(text: str) -> list[str]:
    return [t for t in _PUNCT.sub(" ", text.lower()).split() if t]

class RisheTokenizer:
    """Rishe Normalizer + WordTokenizer, optionally lemmatized.

    Falls back to raw_tokenize if rishe is not installed; `available`
    records which path was taken so results are never mislabelled.
    """
    def __init__(self, lemmatize: bool = False):
        self.lemmatize = lemmatize
        try:
            import rishe
            self._norm = rishe.Normalizer()
            self._tok = rishe.WordTokenizer()
            self._lem = rishe.Lemmatizer() if lemmatize else None
            self.available = True
            self.version = getattr(rishe, "__version__", "unknown")
        except Exception:
            self.available = False
            self.version = None

    def __call__(self, text: str) -> list[str]:
        if not self.available:
            return raw_tokenize(text)
        tokens = self._tok.tokenize(self._norm.normalize(text))
        tokens = [t.strip() for t in tokens if t and any(c.isalnum() for c in t)]
        if self._lem is not None:
            tokens = [self._lem.lemmatize(t) for t in tokens]
        return tokens
