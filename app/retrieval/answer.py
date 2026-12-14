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


# Formas en que un modelo pequeño dice "no lo sé" sin usar la frase pedida.
_REFUSAL = re.compile(
    r'\bno (?:lo se|se (?:menciona|indica|especifica|dispone|proporciona|encuentra)|'
    r'(?:esta|aparece|figura|viene) (?:mencionad[oa]|indicad[oa]|especificad[oa]|en (?:el contexto|los documentos))|'
    r'hay (?:informacion|datos|evidencia)|(?:tengo|dispongo de|se tiene) (?:informacion|datos))\b'
)


def is_abstention(answer: str) -> bool:
    # Se compara sin tildes ni mayúsculas; el modelo a veces añade cita o puntuación a la abstención.
    folded = _fold(answer)
    return not folded.strip() or bool(_REFUSAL.search(folded))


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


VERIFY_INSTRUCTIONS = (
    'Lee la PREGUNTA y la EVIDENCIA. ¿Aparece en la EVIDENCIA el dato concreto que pide la PREGUNTA? '
    'Responde true si aparece, aunque la evidencia tenga además otra información. '
    'Responde false si lo que aparece es un dato distinto aunque se parezca (por ejemplo, se pregunta por un precio anual '
    'y la evidencia solo da uno mensual, o se pregunta por una vacuna y solo aparece el precio del microchip). '
    'Devuelve solo JSON: {"supported": true} o {"supported": false}.'
)


async def verify_answer(client, question: str, answer: str, citations: list[dict]) -> bool:
    evidence = '\n\n'.join(f"[{item['id']}] {item['text']}" for item in citations)
    response = await client.chat(
        model=settings.ollama_model,
        messages=[{'role': 'user', 'content': (
            f'{VERIFY_INSTRUCTIONS}\n\nPREGUNTA: {question}\n\nEVIDENCIA:\n{evidence}\n\nRESPUESTA PROPUESTA: {answer}'
        )}],
        format='json',
        options={'temperature': 0, 'seed': 7, 'num_ctx': settings.ollama_num_ctx},
    )
    verdict = parse_model_output(response['message']['content']).get('supported')
    # Solo un sí explícito pasa: ante una salida ambigua, se prefiere abstenerse.
    return verdict is True or str(verdict).strip().lower() in {'true', 'si', 'sí', 'yes'}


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
    if settings.verify_answers and not await verify_answer(client, question, answer, citations):
        return _abstain('failed_verification')
    return {'answer': answer, 'citations': citations, 'abstained': False, 'reason': 'answered'}
