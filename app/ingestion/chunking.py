import re
from dataclasses import dataclass
from pathlib import Path

from pypdf import PdfReader

from app.config import settings

SUPPORTED_SUFFIXES = {'.pdf', '.txt', '.md'}
_HEADING = re.compile(r'^\s{0,3}#{1,6}\s+(.+?)\s*#*\s*$')
# Corta tras . ! ? seguidos de espacio; no corta en "1.2" ni en "v1.0" porque exige espacio después.
_SENTENCE_END = re.compile(r'(?<=[.!?])\s+')


@dataclass(frozen=True)
class TextChunk:
    text: str
    source: str
    page: int
    index: int
    section: str = ''


def read_document(path: Path) -> list[tuple[int, str]]:
    suffix = path.suffix.lower()
    if suffix == '.pdf':
        return [(number, page.extract_text() or '') for number, page in enumerate(PdfReader(path).pages, start=1)]
    if suffix in {'.txt', '.md'}:
        raw = path.read_bytes()
        try:
            return [(1, raw.decode('utf-8-sig'))]
        except UnicodeDecodeError:
            return [(1, raw.decode('cp1252', errors='replace'))]  # textos antiguos de Windows
    raise ValueError('Formato no admitido. Sube un archivo PDF, TXT o MD.')


def _check_sizes(size: int, overlap: int) -> None:
    if size < 1 or overlap < 0 or overlap >= size:
        raise ValueError('El tamaño del fragmento debe ser positivo y el solapamiento menor que el tamaño.')


def split_text(text: str, size: int | None = None, overlap: int | None = None) -> list[str]:
    """Ventana deslizante por caracteres. Se usa solo para frases más largas que un fragmento."""
    size = size if size is not None else settings.chunk_size
    overlap = overlap if overlap is not None else settings.chunk_overlap
    _check_sizes(size, overlap)
    cleaned = ' '.join(text.split())
    if not cleaned:
        return []
    step = size - overlap
    chunks = []
    for start in range(0, len(cleaned), step):
        chunks.append(cleaned[start:start + size])
        if start + size >= len(cleaned):
            break  # sin esto, la cola ya incluida en el solape generaba un fragmento redundante
    return chunks


def split_sections(text: str) -> list[tuple[str, str]]:
    """Divide Markdown por encabezados. Devuelve (ruta de encabezados, cuerpo)."""
    sections: list[tuple[str, list[str]]] = [('', [])]
    trail: list[tuple[int, str]] = []
    for line in text.splitlines():
        match = _HEADING.match(line)
        if match:
            level = len(line.lstrip()) - len(line.lstrip().lstrip('#'))
            trail = [item for item in trail if item[0] < level] + [(level, match.group(1).strip('` '))]
            sections.append((' > '.join(title for _, title in trail), []))
        else:
            sections[-1][1].append(line)
    return [(title, '\n'.join(body)) for title, body in sections if ' '.join(body).strip() or title]


def pack_sentences(text: str, size: int, overlap: int) -> list[str]:
    """Agrupa frases completas hasta `size` caracteres; el solape se hace con frases enteras."""
    _check_sizes(size, overlap)
    sentences: list[str] = []
    for paragraph in re.split(r'\n\s*\n', text):
        for sentence in _SENTENCE_END.split(' '.join(paragraph.split())):
            if sentence:
                sentences.extend(split_text(sentence, size, overlap) if len(sentence) > size else [sentence])
    chunks: list[str] = []
    current: list[str] = []
    for sentence in sentences:
        if current and len(' '.join(current + [sentence])) > size:
            chunks.append(' '.join(current))
            tail: list[str] = []
            for previous in reversed(current):
                if len(' '.join([previous] + tail)) > overlap:
                    break
                tail.insert(0, previous)
            current = tail if len(' '.join(tail + [sentence])) <= size else []
        current.append(sentence)
    if current:
        chunks.append(' '.join(current))
    return chunks


def chunk_document(path: Path, size: int | None = None, overlap: int | None = None) -> list[TextChunk]:
    size = size if size is not None else settings.chunk_size
    overlap = overlap if overlap is not None else settings.chunk_overlap
    chunks: list[TextChunk] = []
    is_markdown = path.suffix.lower() == '.md'
    for page_number, text in read_document(path):
        sections = split_sections(text) if is_markdown else [('', text)]
        for title, body in sections:
            for part in pack_sentences(body, size, overlap):
                # El título viaja dentro del texto: aporta contexto a embeddings y BM25.
                content = f'{title}\n{part}' if title else part
                chunks.append(TextChunk(text=content, source=path.name, page=page_number, index=len(chunks), section=title))
    return chunks
