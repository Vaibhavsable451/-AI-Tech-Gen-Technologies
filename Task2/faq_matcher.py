from dataclasses import dataclass
from typing import Any

from nltk.stem import SnowballStemmer
from nltk.tokenize import TreebankWordTokenizer
from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS, TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity


_TOKENIZER = TreebankWordTokenizer()
_STEMMER = SnowballStemmer("english")


def preprocess_text(text: str) -> str:
    tokens = (
        token
        for token in _TOKENIZER.tokenize(text.lower())
        if token.isalpha() and token not in ENGLISH_STOP_WORDS
    )
    return " ".join(_STEMMER.stem(token) for token in tokens)


@dataclass(frozen=True)
class FAQMatch:
    question: str
    answer: str
    similarity: float


class FAQMatcher:
    def __init__(self, faqs: list[dict[str, Any]], threshold: float = 0.14) -> None:
        if not faqs:
            raise ValueError("At least one FAQ is required.")

        self._faqs = faqs
        self.threshold = threshold
        documents = [
            " ".join([faq["question"], *faq.get("phrases", [])])
            for faq in faqs
        ]
        self._vectorizer = TfidfVectorizer(
            preprocessor=preprocess_text,
            tokenizer=str.split,
            token_pattern=None,
            lowercase=False,
            ngram_range=(1, 2),
            sublinear_tf=True,
        )
        self._faq_vectors = self._vectorizer.fit_transform(documents)

    def find_match(self, question: str) -> FAQMatch | None:
        query_vector = self._vectorizer.transform([question])
        similarities = cosine_similarity(query_vector, self._faq_vectors).ravel()
        best_index = int(similarities.argmax())
        best_similarity = float(similarities[best_index])

        if best_similarity < self.threshold:
            return None

        faq = self._faqs[best_index]
        return FAQMatch(
            question=faq["question"],
            answer=faq["answer"],
            similarity=best_similarity,
        )
