import json
import logging
import re
import unicodedata

import ollama

from app.config import settings

logger = logging.getLogger(__name__)

UNKNOWN_ANSWER = 'No lo sé con los documentos disponibles.'
_CITATION = re.compile(r'\bS(\d{1,3})\b')

# Prompt original (medido en E0-E2). Una versión con prompt de sistema y respuestas "breves" (E3)
# subió el F1 pero inventó una respuesta en 1 de 6 preguntas sin evidencia: se descartó.
INSTRUCTIONS = (
    'Responde en español usando exclusivamente el CONTEXTO. No completes huecos con conocimiento externo. '
    f'Si no hay evidencia suficiente, responde exactamente: {UNKNOWN_ANSWER} '
    'Toda afirmación debe llevar una cita como [S1]. Devuelve JSON con las claves answer y citations; '
    'citations debe ser una lista de identificadores usados (por ejemplo ["S1"]).'
)


def _fold(text: str) -> str:
    text = unicodedata.normalize('NFD', text.lower())
    return ''.join(char for char in text if unicodedata.category(char) != 'Mn')


def is_abstention(answer: str) -> bool:
    # El modelo a veces añade cita o puntuación a la frase de abstención; se compara normalizada.
    folded = _fold(answer)
    return not folded.strip() or folded.lstrip(' "\'').startswith('no lo se')


def build_context(passages: list[dict]) -> str:
    return '\n\n'.join(f"[{item['id']}] ({item['source']}, página {item['page']}): {item['text']}" for item in passages)


def parse_model_output(content: str) -> dict:
    """Tolera las variantes que produce un modelo pequeño: claves en español, texto alrededor del JSON."""
    try:
        payload = json.loads(content)
    except json.JSONDecodeError:
        match = re.search(r'\{.*\}', content, re.DOTALL)
        if not match:
            return {}
        try:
            payload = json.loads(match.group(0))
        except json.JSONDecodeError:
            return {}
    return payload if isinstance(payload, dict) else {}


def extract_citations(payload: dict, answer: str, valid_ids: set[str]) -> list[str]:
    raw = payload.get('citations')
    if raw is None:
        raw = payload.get('citaciones', payload.get('citas', []))
    if isinstance(raw, str):
        raw = [raw]
    found = [f'S{number}' for item in (raw if isinstance(raw, list) else []) for number in _CITATION.findall(str(item))]
    found += [f'S{number}' for number in _CITATION.findall(answer)]
    return list(dict.fromkeys(item for item in found if item in valid_ids))


def _abstain(reason: str) -> dict:
    return {'answer': UNKNOWN_ANSWER, 'citations': [], 'abstained': True, 'reason': reason}


async def answer_question(question: str, passages: list[dict]) -> dict:
    if not passages:
        return _abstain('no_relevant_passages')

    client = ollama.AsyncClient(host=settings.ollama_base_url, timeout=settings.ollama_timeout)
    response = await client.chat(
        model=settings.ollama_model,
        messages=[{'role': 'user', 'content': f'{INSTRUCTIONS}\n\nCONTEXTO:\n{build_context(passages)}\n\nPREGUNTA: {question}'}],
        format='json',
        options={'temperature': 0, 'seed': 7, 'num_ctx': settings.ollama_num_ctx},
    )
    payload = parse_model_output(response['message']['content'])
    answer = str(payload.get('answer') or payload.get('respuesta') or '').strip()
    if not payload:
        logger.warning('Salida del modelo no es JSON válido; se abstiene.')
        return _abstain('invalid_model_output')
    if is_abstention(answer):
        return _abstain('model_abstained')
    cited_ids = extract_citations(payload, answer, {item['id'] for item in passages})
    if not cited_ids:
        return _abstain('no_valid_citations')
    citations = [
        {key: item.get(key) for key in ('id', 'source', 'page', 'section', 'text', 'score')}
        for item in passages if item['id'] in cited_ids
    ]
    return {'answer': answer, 'citations': citations, 'abstained': False, 'reason': 'answered'}
