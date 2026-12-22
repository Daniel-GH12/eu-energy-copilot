"""Dense multilingual embeddings (LSA/SVD, FastEmbed, Ollama, OpenAI) and BM25 sparse encoder."""

from __future__ import annotations

import hashlib
import json
import math
import re
import unicodedata
from collections import Counter
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Protocol, runtime_checkable

import httpx
import numpy as np
from numpy.typing import NDArray

from eu_energy_copilot.config import Settings
from eu_energy_copilot.domain.exceptions import ConfigurationError, ProviderError

# Bilingual Spanish + English stopwords (kept minimal so regulatory terms remain intact)
STOPWORDS_ES_EN: frozenset[str] = frozenset(
    {
        "a",
        "al",
        "algo",
        "and",
        "ante",
        "are",
        "as",
        "at",
        "be",
        "by",
        "como",
        "con",
        "contra",
        "cual",
        "cuando",
        "de",
        "del",
        "desde",
        "donde",
        "el",
        "ella",
        "ellas",
        "ellos",
        "en",
        "entre",
        "era",
        "es",
        "esa",
        "ese",
        "eso",
        "esta",
        "estas",
        "este",
        "estos",
        "for",
        "from",
        "fue",
        "ha",
        "han",
        "has",
        "have",
        "in",
        "is",
        "it",
        "la",
        "las",
        "le",
        "les",
        "lo",
        "los",
        "mas",
        "me",
        "mi",
        "no",
        "o",
        "of",
        "on",
        "or",
        "para",
        "pero",
        "por",
        "que",
        "se",
        "sea",
        "segun",
        "ser",
        "si",
        "sin",
        "sobre",
        "son",
        "su",
        "sus",
        "that",
        "the",
        "their",
        "this",
        "to",
        "un",
        "una",
        "unas",
        "uno",
        "unos",
        "was",
        "were",
        "what",
        "which",
        "with",
        "y",
        "ya",
    }
)

# Matches alphanumeric tokens including regulatory codes like 2.0td, 446/2023, 2024/1747, 20:15
_TOKEN_RE = re.compile(r"[a-z0-9]+(?:[./:-][a-z0-9]+)*")
_REG_CODE_RE = re.compile(
    r"\b(?:rd\s*\d+/\d+|circular\s*\d+/\d+|2\.0td|\d{3,4}/\d{4}|p[123]|1001|esios|omie|pvpc|cnmc|ree|mibel|sdac|omip|cfd|ppa|euphemia)\b"
)


def normalize_text(text: str) -> str:
    """Fold Unicode accents and lowercase text while preserving numbers and regulatory symbols."""
    decomposed = unicodedata.normalize("NFKD", text)
    ascii_folded = "".join(ch for ch in decomposed if not unicodedata.combining(ch))
    return ascii_folded.lower()


def tokenize_regulatory_text(text: str, *, remove_stopwords: bool = True) -> list[str]:
    """Tokenize ES/EN regulatory text, keeping both composite codes (446/2023) and sub-parts."""
    norm = normalize_text(text)
    raw_tokens = _TOKEN_RE.findall(norm)
    tokens: list[str] = []
    for tok in raw_tokens:
        if remove_stopwords and tok in STOPWORDS_ES_EN:
            continue
        if len(tok) == 1 and not tok.isdigit():
            continue
        tokens.append(tok)
        # Also emit sub-parts of slash/dot codes (e.g. '446/2023' -> '446', '2023')
        if "/" in tok or "." in tok or "-" in tok:
            for part in re.split(r"[./-]", tok):
                if len(part) >= 2 and (not remove_stopwords or part not in STOPWORDS_ES_EN):
                    tokens.append(part)
    return tokens


def extract_regulatory_codes(text: str) -> set[str]:
    """Extract normalized regulatory identifiers and domain acronyms from query/document text."""
    norm = normalize_text(text)
    return {re.sub(r"\s+", " ", match.group(0)).strip() for match in _REG_CODE_RE.finditer(norm)}


@dataclass(frozen=True, slots=True)
class SparseVectorData:
    """Qdrant-compatible sparse vector representation."""

    indices: list[int]
    values: list[float]


class BM25SparseEncoder:
    """Deterministic BM25 term-frequency sparse encoder paired with Qdrant server-side Modifier.IDF."""

    def __init__(self, *, k1: float = 1.5, b: float = 0.75, avg_doc_len: float = 110.0) -> None:
        self.k1 = k1
        self.b = b
        self.avg_doc_len = avg_doc_len

    @staticmethod
    def _token_to_index(token: str) -> int:
        digest = hashlib.blake2b(token.encode("utf-8"), digest_size=4).digest()
        # Keep positive 31-bit integer index for Qdrant sparse indices
        return int.from_bytes(digest, "big") & 0x7FFFFFFF

    def encode_document(self, text: str) -> SparseVectorData:
        """Encode document chunk with BM25 length-normalized TF saturation (IDF computed by Qdrant)."""
        tokens = tokenize_regulatory_text(text, remove_stopwords=True)
        if not tokens:
            return SparseVectorData(indices=[], values=[])

        counts = Counter(tokens)
        doc_len = float(len(tokens))
        norm_denom = self.k1 * (1.0 - self.b + self.b * (doc_len / self.avg_doc_len))

        index_weights: dict[int, float] = {}
        for tok, tf in counts.items():
            idx = self._token_to_index(tok)
            weight = (tf * (self.k1 + 1.0)) / (tf + norm_denom)
            # Small boost for exact regulatory codes in lexical channel
            if "/" in tok or tok in {"pvpc", "2.0td", "omie", "cnmc", "esios", "mibel", "sdac"}:
                weight *= 1.35
            index_weights[idx] = index_weights.get(idx, 0.0) + weight

        sorted_items = sorted(index_weights.items())
        return SparseVectorData(
            indices=[i for i, _ in sorted_items],
            values=[round(v, 6) for _, v in sorted_items],
        )

    def encode_query(self, query: str) -> SparseVectorData:
        """Encode query into sparse BM25 weights (matching document token index space)."""
        tokens = tokenize_regulatory_text(query, remove_stopwords=True)
        if not tokens:
            return SparseVectorData(indices=[], values=[])

        counts = Counter(tokens)
        index_weights: dict[int, float] = {}
        for tok, tf in counts.items():
            idx = self._token_to_index(tok)
            weight = 1.0 + math.log(1.0 + tf)
            if "/" in tok or tok in {"pvpc", "2.0td", "omie", "cnmc", "esios", "mibel", "sdac"}:
                weight *= 1.35
            index_weights[idx] = index_weights.get(idx, 0.0) + weight

        sorted_items = sorted(index_weights.items())
        return SparseVectorData(
            indices=[i for i, _ in sorted_items],
            values=[round(v, 6) for _, v in sorted_items],
        )


@runtime_checkable
class DenseEmbeddingProvider(Protocol):
    """Protocol for dense embedding models (local LSA/SVD, FastEmbed ONNX, Ollama, OpenAI)."""

    @property
    def dimension(self) -> int: ...

    @property
    def provider_name(self) -> str: ...

    def fit(self, texts: Sequence[str]) -> None: ...

    def embed_documents(self, texts: Sequence[str]) -> list[list[float]]: ...

    def embed_query(self, text: str) -> list[float]: ...

    def save_state(self, directory: Path) -> None: ...

    def load_state(self, directory: Path) -> bool: ...


class LexicalSVDEmbeddingProvider:
    """Real TF-IDF + Truncated SVD (LSA) dense embedder on ES/EN word + char n-grams.

    Provides zero-download, deterministic, multilingual semantic-morphological dense vectors
    using exact numpy SVD linear algebra (with seamless swap to Ollama/FastEmbed/OpenAI via .env).
    """

    def __init__(self, *, dimension: int = 128, max_features: int = 4096) -> None:
        self._dimension = dimension
        self._max_features = max_features
        self._vocab: dict[str, int] = {}
        self._idf: NDArray[np.float32] | None = None
        self._projection: NDArray[np.float32] | None = None

    @property
    def dimension(self) -> int:
        return self._dimension

    @property
    def provider_name(self) -> str:
        return "lexical_svd"

    @staticmethod
    def _extract_features(text: str) -> list[str]:
        tokens = tokenize_regulatory_text(text, remove_stopwords=True)
        features: list[str] = []
        for tok in tokens:
            features.append(f"w:{tok}")
            if len(tok) >= 4:
                # Word-internal char 4-grams capture Spanish/English stems & morphology
                padded = f"^{tok}$"
                for i in range(len(padded) - 3):
                    features.append(f"c:{padded[i : i + 4]}")
        # Add word bigrams for domain phrases ("cesta futuros", "precio marginal", "bono social")
        for i in range(len(tokens) - 1):
            features.append(f"b:{tokens[i]}_{tokens[i + 1]}")
        return features

    def fit(self, texts: Sequence[str]) -> None:
        """Fit TF-IDF vocabulary and Truncated SVD projection basis on the corpus."""
        if not texts:
            raise ValueError("Cannot fit LexicalSVDEmbeddingProvider on empty corpus.")

        doc_feats = [self._extract_features(t) for t in texts]
        df_counter: Counter[str] = Counter()
        for feats in doc_feats:
            df_counter.update(set(feats))

        # Keep top max_features ordered deterministically by (-df, term)
        sorted_terms = sorted(df_counter.items(), key=lambda kv: (-kv[1], kv[0]))[
            : self._max_features
        ]
        self._vocab = {term: idx for idx, (term, _) in enumerate(sorted_terms)}
        n_docs = len(texts)
        n_feats = len(self._vocab)

        idf = np.zeros(n_feats, dtype=np.float32)
        for term, idx in self._vocab.items():
            df = df_counter[term]
            idf[idx] = math.log((1.0 + n_docs) / (1.0 + df)) + 1.0
        self._idf = idf

        tfidf_matrix = self._build_tfidf_matrix(doc_feats)
        # Compute exact thin SVD: X = U * S * Vt -> project onto right singular vectors V_k
        _, _, vt = np.linalg.svd(tfidf_matrix, full_matrices=False)
        k = min(self._dimension, vt.shape[0])
        basis = np.zeros((n_feats, self._dimension), dtype=np.float32)
        basis[:, :k] = vt[:k, :].T.astype(np.float32)
        self._projection = basis

    def _build_tfidf_matrix(self, doc_feats: Sequence[list[str]]) -> NDArray[np.float32]:
        assert self._idf is not None
        matrix = np.zeros((len(doc_feats), len(self._vocab)), dtype=np.float32)
        for row_idx, feats in enumerate(doc_feats):
            counts = Counter(feats)
            for feat, cnt in counts.items():
                col_idx = self._vocab.get(feat)
                if col_idx is not None:
                    matrix[row_idx, col_idx] = (1.0 + math.log(cnt)) * float(self._idf[col_idx])
        # L2-normalize each TF-IDF row prior to SVD projection
        norms = np.linalg.norm(matrix, axis=1, keepdims=True)
        norms = np.where(norms > 1e-12, norms, 1.0)
        normalized: NDArray[np.float32] = (matrix / norms).astype(np.float32)
        return normalized

    def _project_texts(self, texts: Sequence[str]) -> list[list[float]]:
        if self._projection is None or self._idf is None:
            # Deterministic fallback projection if embed_query called before fit
            return [self._fallback_hash_vector(t) for t in texts]

        doc_feats = [self._extract_features(t) for t in texts]
        tfidf = self._build_tfidf_matrix(doc_feats)
        projected = tfidf @ self._projection
        norms = np.linalg.norm(projected, axis=1, keepdims=True)
        norms = np.where(norms > 1e-12, norms, 1.0)
        unit = projected / norms
        return [[round(float(x), 6) for x in row] for row in unit]

    def _fallback_hash_vector(self, text: str) -> list[float]:
        vec = np.zeros(self._dimension, dtype=np.float32)
        for feat in self._extract_features(text):
            digest = hashlib.blake2b(feat.encode("utf-8"), digest_size=4).digest()
            val = int.from_bytes(digest, "big")
            idx = val % self._dimension
            sign = 1.0 if (val & 1) == 0 else -1.0
            vec[idx] += sign
        norm = float(np.linalg.norm(vec))
        if norm > 1e-12:
            vec /= norm
        return [round(float(x), 6) for x in vec]

    def embed_documents(self, texts: Sequence[str]) -> list[list[float]]:
        return self._project_texts(texts)

    def embed_query(self, text: str) -> list[float]:
        return self._project_texts([text])[0]

    def save_state(self, directory: Path) -> None:
        if self._idf is None or self._projection is None:
            return
        directory.mkdir(parents=True, exist_ok=True)
        (directory / "lsa_vocab.json").write_text(
            json.dumps({"dimension": self._dimension, "vocab": self._vocab}, ensure_ascii=False),
            encoding="utf-8",
        )
        np.savez_compressed(
            directory / "lsa_model.npz",
            idf=self._idf,
            projection=self._projection,
        )

    def load_state(self, directory: Path) -> bool:
        vocab_file = directory / "lsa_vocab.json"
        model_file = directory / "lsa_model.npz"
        if not vocab_file.exists() or not model_file.exists():
            return False
        meta: dict[str, Any] = json.loads(vocab_file.read_text(encoding="utf-8"))
        self._dimension = int(meta["dimension"])
        self._vocab = {str(k): int(v) for k, v in meta["vocab"].items()}
        loaded = np.load(model_file)
        self._idf = loaded["idf"].astype(np.float32)
        self._projection = loaded["projection"].astype(np.float32)
        return True


class OllamaEmbeddingProvider:
    """Local Ollama dense embeddings via /api/embed (0 EUR)."""

    def __init__(
        self,
        *,
        model: str = "nomic-embed-text",
        base_url: str = "http://localhost:11434",
        dimension: int = 768,
        timeout_seconds: float = 30.0,
    ) -> None:
        self._model = model
        self._base_url = base_url.rstrip("/")
        self._dimension = dimension
        self._timeout = timeout_seconds

    @property
    def dimension(self) -> int:
        return self._dimension

    @property
    def provider_name(self) -> str:
        return "ollama"

    def fit(self, texts: Sequence[str]) -> None:
        del texts

    def _embed_batch(self, texts: Sequence[str]) -> list[list[float]]:
        try:
            with httpx.Client(timeout=self._timeout) as client:
                resp = client.post(
                    f"{self._base_url}/api/embed",
                    json={"model": self._model, "input": list(texts)},
                )
            if resp.status_code >= 400:
                raise ProviderError(
                    f"Ollama embed error ({resp.status_code}): {resp.text[:200]}"
                )
            data: dict[str, Any] = resp.json()
            embeddings: list[list[float]] = data["embeddings"]
            if embeddings:
                self._dimension = len(embeddings[0])
            return embeddings
        except httpx.HTTPError as exc:
            raise ProviderError(f"Ollama embedding connection failed: {exc}") from exc

    def embed_documents(self, texts: Sequence[str]) -> list[list[float]]:
        return self._embed_batch(texts)

    def embed_query(self, text: str) -> list[float]:
        return self._embed_batch([text])[0]

    def save_state(self, directory: Path) -> None:
        del directory

    def load_state(self, directory: Path) -> bool:
        del directory
        return True


class OpenAIEmbeddingProvider:
    """OpenAI dense embeddings via /v1/embeddings."""

    def __init__(
        self,
        *,
        api_key: str,
        model: str = "text-embedding-3-small",
        base_url: str = "https://api.openai.com/v1",
        dimension: int = 1536,
        timeout_seconds: float = 30.0,
    ) -> None:
        self._api_key = api_key
        self._model = model
        self._base_url = base_url.rstrip("/")
        self._dimension = dimension
        self._timeout = timeout_seconds

    @property
    def dimension(self) -> int:
        return self._dimension

    @property
    def provider_name(self) -> str:
        return "openai"

    def fit(self, texts: Sequence[str]) -> None:
        del texts

    def _embed_batch(self, texts: Sequence[str]) -> list[list[float]]:
        try:
            with httpx.Client(timeout=self._timeout) as client:
                resp = client.post(
                    f"{self._base_url}/embeddings",
                    headers={"Authorization": f"Bearer {self._api_key}"},
                    json={"model": self._model, "input": list(texts)},
                )
            if resp.status_code >= 400:
                raise ProviderError(
                    f"OpenAI embed error ({resp.status_code}): {resp.text[:200]}"
                )
            items = sorted(resp.json()["data"], key=lambda item: int(item["index"]))
            vectors = [[float(x) for x in item["embedding"]] for item in items]
            if vectors:
                self._dimension = len(vectors[0])
            return vectors
        except httpx.HTTPError as exc:
            raise ProviderError(f"OpenAI embedding request failed: {exc}") from exc

    def embed_documents(self, texts: Sequence[str]) -> list[list[float]]:
        return self._embed_batch(texts)

    def embed_query(self, text: str) -> list[float]:
        return self._embed_batch([text])[0]

    def save_state(self, directory: Path) -> None:
        del directory

    def load_state(self, directory: Path) -> bool:
        del directory
        return True


class FastEmbedProvider:
    """Optional local ONNX dense embeddings via fastembed (`pip install -e '.[ml]'`)."""

    def __init__(self, *, model_name: str = "intfloat/multilingual-e5-small") -> None:
        try:
            from fastembed import TextEmbedding
        except ImportError as exc:
            raise ConfigurationError(
                "fastembed is not installed. Install optional ML extras with `pip install -e '.[ml]'` "
                "or set EMBEDDING_PROVIDER=lexical_svd or ollama."
            ) from exc
        self._model_name = model_name
        self._encoder = TextEmbedding(model_name=model_name)
        sample = next(iter(self._encoder.embed(["warmup"])))
        self._dimension = len(sample)

    @property
    def dimension(self) -> int:
        return self._dimension

    @property
    def provider_name(self) -> str:
        return "fastembed"

    def fit(self, texts: Sequence[str]) -> None:
        del texts

    def embed_documents(self, texts: Sequence[str]) -> list[list[float]]:
        prefixed = [f"passage: {t}" for t in texts]
        return [[float(x) for x in vec] for vec in self._encoder.embed(prefixed)]

    def embed_query(self, text: str) -> list[float]:
        vec = next(iter(self._encoder.embed([f"query: {text}"])))
        return [float(x) for x in vec]

    def save_state(self, directory: Path) -> None:
        del directory

    def load_state(self, directory: Path) -> bool:
        del directory
        return True


def create_embedding_provider(settings: Settings) -> DenseEmbeddingProvider:
    """Instantiate configured dense embedding provider."""
    if settings.embedding_provider == "lexical_svd":
        return LexicalSVDEmbeddingProvider(dimension=128)
    if settings.embedding_provider == "ollama":
        return OllamaEmbeddingProvider(
            model=settings.ollama_embed_model,
            base_url=settings.ollama_base_url,
        )
    if settings.embedding_provider == "openai":
        if settings.openai_api_key is None:
            raise ConfigurationError("OPENAI_API_KEY is required when EMBEDDING_PROVIDER=openai.")
        return OpenAIEmbeddingProvider(
            api_key=settings.openai_api_key.get_secret_value(),
            base_url=settings.openai_base_url,
        )
    if settings.embedding_provider == "fastembed":
        return FastEmbedProvider(model_name=settings.embedding_model)
    raise ConfigurationError(f"Unsupported EMBEDDING_PROVIDER: {settings.embedding_provider}")
