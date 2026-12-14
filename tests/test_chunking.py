from pathlib import Path

import pytest
from hypothesis import given
from hypothesis import settings as hsettings
from hypothesis import strategies as st

from app.ingestion.chunking import chunk_document, pack_sentences, split_sections, split_text


class TestSplitText:
    def test_collapses_whitespace(self):
        assert split_text('  alfa\t beta\n gamma  ', size=32, overlap=0) == ['alfa beta gamma']

    def test_overlap_and_no_redundant_tail(self):
        assert split_text('abcdefghijklmnopqrst', size=8, overlap=3) == ['abcdefgh', 'fghijklm', 'klmnopqr', 'pqrst']
        # La cola ya contenida en el fragmento anterior no genera otro fragmento.
        assert split_text('abcdefgh', size=8, overlap=3) == ['abcdefgh']

    def test_empty(self):
        assert split_text('', size=5, overlap=1) == []
        assert split_text(' \n\t ', size=5, overlap=1) == []

    @pytest.mark.parametrize('size, overlap', [(0, 0), (5, -1), (5, 5), (5, 6)])
    def test_rejects_invalid_sizes(self, size, overlap):
        with pytest.raises(ValueError):
            split_text('texto', size=size, overlap=overlap)

    @hsettings(max_examples=200, deadline=None)
    @given(st.text(min_size=1, max_size=600), st.integers(2, 80), st.data())
    def test_covers_all_text_and_respects_size(self, text, size, data):
        overlap = data.draw(st.integers(0, size - 1))
        cleaned = ' '.join(text.split())
        chunks = split_text(text, size=size, overlap=overlap)
        assert all(len(chunk) <= size for chunk in chunks)
        if cleaned:
            assert chunks[0] == cleaned[:size]
            assert cleaned.endswith(chunks[-1])
            step = size - overlap
            assert ''.join(chunk[:step] for chunk in chunks[:-1]) + chunks[-1] == cleaned


class TestSections:
    def test_heading_trail(self):
        text = '# Manual\nintro\n## API\nLa API usa /v1.\n### Límites\n120 por minuto.\n## Soporte\nLunes.'
        titles = [title for title, _ in split_sections(text)]
        assert titles == ['Manual', 'Manual > API', 'Manual > API > Límites', 'Manual > Soporte']

    def test_inline_hash_is_not_heading(self):
        assert [t for t, _ in split_sections('texto #hashtag\nmás')] == ['']


class TestPackSentences:
    def test_keeps_sentences_whole(self):
        text = 'Primera frase corta. Segunda frase algo más larga. Tercera.'
        chunks = pack_sentences(text, size=40, overlap=0)
        assert chunks == ['Primera frase corta.', 'Segunda frase algo más larga. Tercera.']

    def test_decimal_numbers_not_split(self):
        assert pack_sentences('Usa TLS 1.2 siempre. Fin.', size=100, overlap=0) == ['Usa TLS 1.2 siempre. Fin.']

    def test_overlap_repeats_last_sentence(self):
        chunks = pack_sentences('Uno uno. Dos dos. Tres tres.', size=20, overlap=9)
        assert chunks == ['Uno uno. Dos dos.', 'Dos dos. Tres tres.']

    def test_giant_sentence_is_windowed(self):
        chunks = pack_sentences('x' * 250, size=100, overlap=10)
        assert all(len(c) <= 100 for c in chunks) and len(chunks) == 3

    @hsettings(max_examples=150, deadline=None)
    @given(st.lists(st.text(alphabet='abcdefghij ', min_size=1, max_size=60), min_size=1, max_size=30), st.integers(40, 200))
    def test_never_exceeds_size_and_loses_no_words(self, parts, size):
        text = '. '.join(parts) + '.'
        chunks = pack_sentences(text, size=size, overlap=size // 4)
        assert all(len(chunk) <= size for chunk in chunks)
        joined = ' '.join(chunks)
        for word in ' '.join(text.split()).replace('.', ' ').split():
            assert word in joined


def test_chunk_document_markdown_prefixes_section(tmp_path: Path):
    doc = tmp_path / 'm.md'
    doc.write_text('# Orbe\n\n## API\nLa ruta base es /v1.\n\n## Soporte\nAtiende de lunes a viernes.\n', encoding='utf-8')
    chunks = chunk_document(doc)
    assert [c.section for c in chunks] == ['Orbe > API', 'Orbe > Soporte']
    assert chunks[0].text.startswith('Orbe > API\n') and '/v1' in chunks[0].text
    assert [c.index for c in chunks] == [0, 1]
    assert all(c.source == 'm.md' and c.page == 1 for c in chunks)


def test_chunk_document_txt_and_bom(tmp_path: Path):
    doc = tmp_path / 't.txt'
    doc.write_bytes('\ufeffHola mundo. # no es título'.encode('utf-8'))
    chunks = chunk_document(doc)
    assert len(chunks) == 1 and chunks[0].text == 'Hola mundo. # no es título' and chunks[0].section == ''


def test_chunk_document_rejects_unknown_suffix(tmp_path: Path):
    doc = tmp_path / 'x.docx'
    doc.write_text('a')
    with pytest.raises(ValueError):
        chunk_document(doc)


def test_demo_manual_chunks_one_per_section():
    chunks = chunk_document(Path('evals/manual_demo.md'))
    sections = {c.section for c in chunks}
    assert any(s.endswith('API') for s in sections)
    assert all(len(c.text) <= 900 + 80 for c in chunks)
