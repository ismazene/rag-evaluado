import hashlib
import math
import re
import unicodedata

import pytest
from chromadb.api.types import Documents, EmbeddingFunction, Embeddings

DIMENSIONS = 256


class HashingEmbedding(EmbeddingFunction):
    """Embedding determinista y offline: bolsa de palabras con hashing, normalizada (L2).

    Sustituye al modelo real en las pruebas para que sean rápidas y no descarguen nada.
    Textos con palabras en común quedan cerca en distancia coseno, que es lo que se necesita.
    """

    def __init__(self) -> None:
        pass

    @staticmethod
    def name() -> str:
        return 'hashing-test'

    def get_config(self) -> dict:
        return {}

    @staticmethod
    def build_from_config(config: dict) -> 'HashingEmbedding':
        return HashingEmbedding()

    def __call__(self, input: Documents) -> Embeddings:
        vectors = []
        for text in input:
            folded = ''.join(c for c in unicodedata.normalize('NFD', text.lower()) if unicodedata.category(c) != 'Mn')
            vector = [0.0] * DIMENSIONS
            for token in re.findall(r'[a-z0-9]+', folded):
                vector[int(hashlib.md5(token.encode()).hexdigest(), 16) % DIMENSIONS] += 1.0
            norm = math.sqrt(sum(v * v for v in vector)) or 1.0
            vectors.append([v / norm for v in vector])
        return vectors


@pytest.fixture
def store(tmp_path):
    from app.retrieval.store import DocumentStore

    return DocumentStore(path=str(tmp_path / 'chroma'), embedding_function=HashingEmbedding())
