import hashlib
import math
import re
import threading
import unicodedata
from collections import Counter
from pathlib import Path

import chromadb

from app.config import settings
from app.ingestion.chunking import TextChunk

_STOPWORDS = frozenset(
    'a al algo ante con cual cuales cuando cuanto cuanta cuantos cuantas como de del desde donde el ella '
    'ellos en entre es esta este esto hay la las lo los mas me mi no o para pero por que quien se si sin '
    'sobre su sus te tiene un una uno unos unas y ya ser son puede pueden'.split()
)


def tokenize(text: str) -> list[str]:
    """Minúsculas, sin tildes y sin palabras vacías. Conserva números y códigos (429, aes, 256, orb)."""
    text = unicodedata.normalize('NFD', text.lower())
    text = ''.join(char for char in text if unicodedata.category(char) != 'Mn')
    return [token for token in re.findall(r'[a-z0-9]+', text) if token not in _STOPWORDS]


class BM25:
    """BM25 Okapi en memoria. Suficiente para corpus locales de miles de fragmentos."""

    def __init__(self, documents: list[str], k1: float = 1.5, b: float = 0.75) -> None:
        self.k1, self.b = k1, b
        self.docs = [Counter(tokenize(text)) for text in documents]
        self.lengths = [sum(doc.values()) for doc in self.docs]
        self.avg_length = (sum(self.lengths) / len(self.lengths)) if self.lengths else 0.0
        frequency = Counter(term for doc in self.docs for term in doc)
        total = len(self.docs)
        self.idf = {term: math.log(1 + (total - count + 0.5) / (count + 0.5)) for term, count in frequency.items()}

    def coverage(self, query: str) -> list[float]:
        """Fracción del peso IDF de la pregunta presente en cada fragmento (0..1).

        A diferencia de la puntuación BM25 normalizada por el máximo, no vale 1 por defecto
        para el mejor fragmento: si la pregunta habla de algo ausente del corpus, queda baja.
        """
        terms = set(tokenize(query))
        if not terms:
            return [0.0] * len(self.docs)
        unseen = math.log(1 + (len(self.docs) + 0.5) / 0.5)
        weights = {term: self.idf.get(term, unseen) for term in terms}
        total = sum(weights.values())
        return [sum(weight for term, weight in weights.items() if term in doc) / total for doc in self.docs]

    def scores(self, query: str) -> list[float]:
        terms = [term for term in tokenize(query) if term in self.idf]
        result = []
        for doc, length in zip(self.docs, self.lengths):
            score = 0.0
            for term in terms:
                tf = doc.get(term, 0)
                if tf:
                    norm = self.k1 * (1 - self.b + self.b * length / (self.avg_length or 1))
                    score += self.idf[term] * tf * (self.k1 + 1) / (tf + norm)
            result.append(score)
        return result


def collection_name(model: str) -> str:
    slug = re.sub(r'[^a-zA-Z0-9]+', '-', model.split('/')[-1]).strip('-').lower()
    return f'documents-{slug}'[:60]


def _embedding_function():
    from chromadb.utils.embedding_functions import SentenceTransformerEmbeddingFunction

    return SentenceTransformerEmbeddingFunction(model_name=settings.embedding_model)


class DocumentStore:
    """Índice vectorial (Chroma) + léxico (BM25) fusionados con Reciprocal Rank Fusion."""

    RRF_K = 60

    def __init__(self, path: str | None = None, embedding_function=None) -> None:
        path = path or settings.chroma_dir
        Path(path).mkdir(parents=True, exist_ok=True)
        self.client = chromadb.PersistentClient(path=path)
        # Una colección por modelo: los vectores de modelos distintos no son comparables entre sí.
        # Los vectores se calculan aquí (no en Chroma) para poder añadir prefijos distintos a pregunta y
        # fragmento, que modelos como E5 necesitan ("query: " / "passage: ").
        self.embed = embedding_function or _embedding_function()
        self.collection = self.client.get_or_create_collection(
            name=collection_name(settings.embedding_model),
            embedding_function=None,
            metadata={'hnsw:space': 'cosine'},
        )
        self._lock = threading.RLock()
        self._bm25: BM25 | None = None
        self._corpus: list[dict] = []

    # --- escritura -------------------------------------------------------
    def add(self, chunks: list[TextChunk]) -> int:
        if not chunks:
            return 0
        ids = [hashlib.sha256(f'{item.source}:{item.page}:{item.index}:{item.text}'.encode()).hexdigest() for item in chunks]
        with self._lock:
            self.collection.upsert(
                ids=ids,
                documents=[item.text for item in chunks],
                embeddings=self.embed([settings.embedding_passage_prefix + item.text for item in chunks]),
                metadatas=[{'source': item.source, 'page': item.page, 'index': item.index, 'section': item.section} for item in chunks],
            )
            self._bm25 = None
        return len(chunks)

    def replace_source(self, source: str, chunks: list[TextChunk]) -> tuple[int, int]:
        """Sustituye todos los fragmentos de un documento. Devuelve (borrados, añadidos)."""
        with self._lock:
            removed = self.delete_source(source)
            return removed, self.add(chunks)

    def delete_source(self, source: str) -> int:
        with self._lock:
            existing = self.collection.get(where={'source': source}, include=[])['ids']
            if existing:
                self.collection.delete(ids=existing)
                self._bm25 = None
            return len(existing)

    # --- lectura ---------------------------------------------------------
    def list_sources(self) -> list[dict]:
        with self._lock:
            metadatas = self.collection.get(include=['metadatas'])['metadatas'] or []
        counts = Counter(meta['source'] for meta in metadatas)
        return [{'source': source, 'chunks': count} for source, count in sorted(counts.items())]

    def count(self) -> int:
        return self.collection.count()

    def _lexical_index(self) -> tuple[BM25, list[dict]]:
        with self._lock:
            if self._bm25 is None:
                data = self.collection.get(include=['documents', 'metadatas'])
                self._corpus = [
                    {'chroma_id': chunk_id, 'text': text, **meta}
                    for chunk_id, text, meta in zip(data['ids'], data['documents'], data['metadatas'])
                ]
                self._bm25 = BM25([item['text'] for item in self._corpus])
            return self._bm25, self._corpus

    def search(self, question: str, limit: int) -> list[dict]:
        total = self.count()
        if total == 0 or limit < 1:
            return []
        pool = min(total, max(limit * 4, 20))

        query_vector = self.embed([settings.embedding_query_prefix + question])
        dense = self.collection.query(query_embeddings=query_vector, n_results=pool, include=['distances'])
        dense_rank = {chunk_id: rank for rank, chunk_id in enumerate(dense['ids'][0])}
        dense_distance = dict(zip(dense['ids'][0], dense['distances'][0]))

        bm25, corpus = self._lexical_index()
        lexical_scores = bm25.scores(question)
        lexical_coverage = bm25.coverage(question)
        ordered = sorted(range(len(corpus)), key=lambda i: lexical_scores[i], reverse=True)[:pool]
        lexical_rank = {corpus[i]['chroma_id']: rank for rank, i in enumerate(ordered) if lexical_scores[i] > 0}
        lexical_norm = {corpus[i]['chroma_id']: lexical_coverage[i] for i in ordered}

        fused: dict[str, float] = {}
        for ranks in (dense_rank, lexical_rank):
            for chunk_id, rank in ranks.items():
                fused[chunk_id] = fused.get(chunk_id, 0.0) + 1.0 / (self.RRF_K + rank + 1)

        by_id = {item['chroma_id']: item for item in corpus}
        results = []
        for chunk_id in sorted(fused, key=fused.get, reverse=True):
            distance = dense_distance.get(chunk_id)
            lexical = lexical_norm.get(chunk_id, 0.0)
            # Puerta de relevancia: semánticamente cerca, o coincidencia léxica fuerte (códigos, cifras, nombres).
            if not ((distance is not None and distance <= settings.max_distance) or lexical >= settings.min_lexical_score):
                continue
            item = by_id[chunk_id]
            results.append({
                'id': f'S{len(results) + 1}',
                'text': item['text'],
                'source': item['source'],
                'page': item['page'],
                'section': item.get('section', ''),
                'distance': round(distance, 4) if distance is not None else None,
                'lexical': round(lexical, 4),
                'score': round(fused[chunk_id], 5),
            })
            if len(results) == limit:
                break
        return results


_store: DocumentStore | None = None
_store_lock = threading.Lock()


def get_store() -> DocumentStore:
    global _store
    with _store_lock:
        if _store is None:
            _store = DocumentStore()
        return _store
