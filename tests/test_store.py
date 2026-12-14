import pytest

from app.config import settings
from app.ingestion.chunking import TextChunk
from app.retrieval.store import BM25, tokenize


def chunks(source, *texts):
    return [TextChunk(text=t, source=source, page=1, index=i) for i, t in enumerate(texts)]


class TestLexical:
    def test_tokenize_folds_accents_and_drops_stopwords(self):
        assert tokenize('¿Cuál es el CÓDIGO HTTP 429?') == ['codigo', 'http', '429']

    def test_bm25_prefers_rare_matching_terms(self):
        bm25 = BM25(['la api devuelve http 429', 'la api usa la ruta v1', 'soporte de lunes a viernes'])
        scores = bm25.scores('que devuelve http')
        assert scores.index(max(scores)) == 0 and scores[2] == 0

    def test_coverage_is_low_for_unknown_topics(self):
        bm25 = BM25(['orbe api ruta v1', 'orbe soporte lunes', 'orbe copias 02:00'])
        assert max(bm25.coverage('orbe tiene aplicacion movil iphone')) < 0.5
        assert max(bm25.coverage('ruta api')) == 1.0

    def test_empty_corpus_and_query(self):
        assert BM25([]).scores('x') == []
        assert BM25(['a b']).coverage('de la') == [0.0]


class TestDocumentStore:
    def test_empty_store_returns_nothing(self, store):
        assert store.search('cualquier cosa', 5) == []
        assert store.list_sources() == []

    def test_add_search_and_metadata(self, store):
        store.add(chunks('orbe.md', 'La API usa la ruta base /v1.', 'El soporte atiende de lunes a viernes.',
                         'Las copias se hacen a las 02:00.'))
        results = store.search('¿Cuál es la ruta base de la API?', 3)
        assert results and '/v1' in results[0]['text']
        assert results[0]['id'] == 'S1' and results[0]['source'] == 'orbe.md'
        assert [r['id'] for r in results] == [f'S{i + 1}' for i in range(len(results))]

    def test_limit_is_respected(self, store):
        store.add(chunks('a.md', *[f'registro numero {i} del sistema' for i in range(12)]))
        assert len(store.search('registro del sistema', 4)) == 4
        assert store.search('registro', 0) == []

    def test_lexical_rescues_exact_codes(self, store, monkeypatch):
        monkeypatch.setattr(settings, 'max_distance', 0.0001)  # la vía semántica no deja pasar nada
        store.add(chunks('a.md', 'Los identificadores empiezan por ORB-.', 'Texto sin relación alguna.'))
        results = store.search('identificadores ORB', 5)
        assert len(results) == 1 and 'ORB-' in results[0]['text']

    def test_irrelevant_question_is_filtered(self, store, monkeypatch):
        monkeypatch.setattr(settings, 'max_distance', 0.2)
        store.add(chunks('a.md', 'La API usa la ruta base /v1.', 'El soporte atiende de lunes a viernes.'))
        assert store.search('receta de paella valenciana', 5) == []

    def test_replace_source_removes_stale_chunks(self, store):
        store.add(chunks('a.md', 'versión antigua con dato 111', 'otro fragmento antiguo'))
        removed, added = store.replace_source('a.md', chunks('a.md', 'versión nueva con dato 222'))
        assert (removed, added) == (2, 1)
        assert store.list_sources() == [{'source': 'a.md', 'chunks': 1}]
        assert all('111' not in r['text'] for r in store.search('dato 111 versión antigua', 5))

    def test_delete_source_only_touches_that_source(self, store):
        store.add(chunks('a.md', 'alfa uno'))
        store.add(chunks('b.md', 'beta dos', 'beta tres'))
        assert store.delete_source('b.md') == 2
        assert store.delete_source('no-existe.md') == 0
        assert store.list_sources() == [{'source': 'a.md', 'chunks': 1}]

    def test_bm25_index_invalidated_after_writes(self, store):
        store.add(chunks('a.md', 'manzana roja'))
        assert store.search('manzana', 5)
        store.add(chunks('b.md', 'pera verde'))
        assert any(r['source'] == 'b.md' for r in store.search('pera verde', 5))

    def test_upsert_is_idempotent(self, store):
        data = chunks('a.md', 'mismo texto')
        store.add(data)
        store.add(data)
        assert store.count() == 1

    @pytest.mark.parametrize('question', ['', '???', 'de la el'])
    def test_degenerate_questions_do_not_crash(self, store, question):
        store.add(chunks('a.md', 'contenido'))
        assert isinstance(store.search(question, 3), list)


def test_collection_name_is_per_model():
    from app.retrieval.store import collection_name

    assert collection_name('sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2') == \
        'documents-paraphrase-multilingual-minilm-l12-v2'
    assert collection_name('intfloat/multilingual-e5-small') != collection_name('a/otro')


def test_embedding_prefixes_are_applied(tmp_path, monkeypatch):
    from app.retrieval.store import DocumentStore

    seen = []

    def embed(texts):
        seen.extend(texts)
        return [[1.0, 0.0, 0.0] for _ in texts]

    monkeypatch.setattr(settings, 'embedding_query_prefix', 'query: ')
    monkeypatch.setattr(settings, 'embedding_passage_prefix', 'passage: ')
    local = DocumentStore(path=str(tmp_path / 'c'), embedding_function=embed)
    local.add(chunks('a.md', 'texto'))
    local.search('pregunta', 1)
    assert seen == ['passage: texto', 'query: pregunta']
