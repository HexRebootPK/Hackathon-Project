import csv
import hashlib
import logging
import os
from dataclasses import dataclass
from pathlib import Path
from urllib.parse import urlparse

import numpy as np
from sentence_transformers import SentenceTransformer
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
from sklearn.pipeline import FeatureUnion

from safety import mask_private, normalize_text

logger = logging.getLogger(__name__)
MODEL_NAME = "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2"
REQUIRED_COLUMNS = (
    "id",
    "title",
    "text",
    "source_url",
    "last_updated",
    "language",
)


@dataclass(frozen=True)
class SearchResult:
    row: dict[str, str]
    score: float


def resolve_kb_path(path: str) -> Path:
    candidate = Path(path).expanduser()
    if not candidate.is_absolute():
        candidate = Path(__file__).resolve().parent / candidate
    return candidate.resolve()


def valid_source_url(url: str) -> bool:
    parsed = urlparse(url.strip())
    return parsed.scheme in {"http", "https"} and bool(parsed.netloc)


class Retriever:
    def __init__(self, kb_path: str | Path):
        self.kb_path = Path(kb_path)
        with self.kb_path.open("r", encoding="utf-8-sig", newline="") as file:
            reader = csv.DictReader(file)
            columns = set(reader.fieldnames or ())
            missing = set(REQUIRED_COLUMNS) - columns
            if missing:
                raise ValueError(
                    "Knowledge base is missing columns: "
                    + ", ".join(sorted(missing))
                )
            self.rows = [
                {column: (row.get(column) or "").strip() for column in REQUIRED_COLUMNS}
                for row in reader
            ]

        self.rows = [
            row
            for row in self.rows
            if row["id"]
            and row["title"]
            and row["text"]
            and row["last_updated"]
            and valid_source_url(row["source_url"])
        ]
        if not self.rows:
            raise ValueError(
                "Knowledge base has no records with text and complete source details."
            )

        corpus = [
            normalize_text(f"{row['title']} {row['text']}") for row in self.rows
        ]
        self.lexical_vectorizer = FeatureUnion(
            [
                (
                    "char",
                    TfidfVectorizer(
                        analyzer="char",
                        ngram_range=(2, 5),
                        lowercase=False,
                    ),
                ),
                (
                    "word",
                    TfidfVectorizer(
                        analyzer="word",
                        ngram_range=(1, 2),
                        token_pattern=r"(?u)\b\w+\b",
                        lowercase=False,
                    ),
                ),
            ],
            transformer_weights={"char": 0.65, "word": 0.35},
        )
        self.lexical_matrix = self.lexical_vectorizer.fit_transform(corpus)
        self.model = SentenceTransformer(MODEL_NAME, device="cpu")
        self.embedding_matrix = self._load_or_create_embeddings(corpus)

    def _load_or_create_embeddings(self, corpus: list[str]) -> np.ndarray:
        cache_root_value = os.getenv("LICENSE_EMBEDDING_CACHE_DIR")
        cache_root = (
            Path(cache_root_value).expanduser()
            if cache_root_value
            else Path(__file__).resolve().parent / ".cache" / "embeddings"
        )
        if not cache_root.is_absolute():
            cache_root = Path(__file__).resolve().parent / cache_root

        digest = hashlib.sha256(MODEL_NAME.encode("utf-8"))
        for text in corpus:
            digest.update(b"\0")
            digest.update(text.encode("utf-8"))
        cache_path = cache_root / f"{digest.hexdigest()}.npy"
        dimension = self.model.get_embedding_dimension()
        if dimension is None:
            raise RuntimeError("The embedding model did not report its vector size.")
        expected_shape = (len(corpus), dimension)

        if cache_path.exists():
            try:
                cached = np.load(cache_path, allow_pickle=False)
            except (OSError, ValueError) as exc:
                logger.warning(
                    "Embedding cache unreadable; rebuilding it: %s",
                    mask_private(str(exc)),
                )
            else:
                if cached.shape == expected_shape and np.isfinite(cached).all():
                    return cached.astype(np.float32, copy=False)
                logger.warning("Embedding cache has an invalid shape; rebuilding it.")

        cache_root.mkdir(parents=True, exist_ok=True)
        embeddings = self.model.encode(
            corpus,
            batch_size=32,
            convert_to_numpy=True,
            normalize_embeddings=True,
            show_progress_bar=False,
        )
        embeddings = np.asarray(embeddings, dtype=np.float32)
        if embeddings.shape != expected_shape or not np.isfinite(embeddings).all():
            raise RuntimeError("The embedding model returned invalid vectors.")

        temporary_path = cache_path.with_suffix(".tmp")
        with temporary_path.open("wb") as file:
            np.save(file, embeddings, allow_pickle=False)
        temporary_path.replace(cache_path)
        return embeddings

    def search(self, query: str, top_k: int = 3) -> list[SearchResult]:
        if top_k < 1:
            raise ValueError("top_k must be at least 1.")
        normalized_query = normalize_text(query)
        if not normalized_query:
            return []

        lexical_query = self.lexical_vectorizer.transform([normalized_query])
        if lexical_query.nnz == 0:
            lexical_scores = np.zeros(len(self.rows), dtype=np.float32)
        else:
            lexical_scores = cosine_similarity(
                lexical_query, self.lexical_matrix
            ).ravel()

        query_embedding = self.model.encode(
            normalized_query,
            convert_to_numpy=True,
            normalize_embeddings=True,
            show_progress_bar=False,
        )
        semantic_scores = self.embedding_matrix @ np.asarray(
            query_embedding, dtype=np.float32
        )
        scores = 0.5 * semantic_scores + 0.5 * lexical_scores
        ranked = sorted(range(len(scores)), key=lambda index: (-scores[index], index))
        return [
            SearchResult(self.rows[index], float(scores[index]))
            for index in ranked[:top_k]
            if scores[index] > 0
        ]
