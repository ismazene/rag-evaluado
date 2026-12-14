import json
from types import SimpleNamespace
from unittest.mock import AsyncMock, patch

import pytest

from app.retrieval import answer as answer_module
from app.retrieval.answer import UNKNOWN_ANSWER, answer_question, extract_citations, is_abstention, parse_model_output

PASSAGES = [
    {'id': 'S1', 'text': 'La prueba gratuita dura 14 días.', 'source': 'orbe.md', 'page': 1, 'section': 'Prueba', 'score': 0.03},
    {'id': 'S2', 'text': 'La API usa la ruta /v1.', 'source': 'orbe.md', 'page': 1, 'section': 'API', 'score': 0.02},
]


@pytest.fixture(autouse=True)
def no_verification_by_default(monkeypatch):
    # La verificación se prueba aparte; aquí cada prueba simula una sola llamada al modelo.
    monkeypatch.setattr(answer_module.settings, 'verify_answers', False)


def fake_client(*contents: str):
    replies = [{'message': {'content': c}} for c in contents]
    client = SimpleNamespace(chat=AsyncMock(side_effect=replies if len(replies) > 1 else None,
                                            return_value=replies[0]))
    return patch.object(answer_module.ollama, 'AsyncClient', return_value=client), client


async def ask(content: str, passages=PASSAGES):
    patcher, client = fake_client(content)
    with patcher:
        return await answer_question('¿Cuánto dura la prueba?', passages), client


@pytest.mark.parametrize('text, expected', [
    (UNKNOWN_ANSWER, True), ('no lo sé con los documentos disponibles [S1]', True), ('"No lo se."', True),
    ('', True), ('  ', True), ('La prueba dura 14 días.', False), ('No, no distingue mayúsculas.', False),
    ('El teléfono no está mencionado en el contexto proporcionado.', True), ('No hay información sobre eso.', True),
    ('No se especifica el precio [S2].', True), ('El dato no aparece en los documentos.', True),
    ('No se admiten gatos [S1].', False), ('La sala no está disponible los domingos.', False),
    ('Las bicicletas no plegables no pueden subir.', False),
])
def test_is_abstention(text, expected):
    assert is_abstention(text) is expected


@pytest.mark.parametrize('content, expected', [
    ('{"answer": "x"}', {'answer': 'x'}),
    ('Claro: {"answer": "x", "citations": ["S1"]} fin', {'answer': 'x', 'citations': ['S1']}),
    ('no es json', {}), ('[1, 2]', {}), ('{roto', {}),
])
def test_parse_model_output(content, expected):
    assert parse_model_output(content) == expected


def test_extract_citations_variants():
    valid = {'S1', 'S2'}
    assert extract_citations({'citations': ['S1']}, '', valid) == ['S1']
    assert extract_citations({'citaciones': ['[S2]']}, '', valid) == ['S2']
    assert extract_citations({'citations': 'S1, S2'}, '', valid) == ['S1', 'S2']
    assert extract_citations({}, 'Dura 14 días [S1] y usa /v1 [S2] [S1].', valid) == ['S1', 'S2']
    assert extract_citations({'citations': ['S9']}, 'ver S7', valid) == []
    # "S1" dentro de otra palabra o número no es una cita.
    assert extract_citations({}, 'el modelo PS10 y XS1', valid) == []


async def test_no_passages_abstains_without_calling_model():
    patcher, client = fake_client('{}')
    with patcher:
        result = await answer_question('x?', [])
    client.chat.assert_not_called()
    assert result['abstained'] and result['reason'] == 'no_relevant_passages'


async def test_answer_with_valid_citation():
    result, client = await ask(json.dumps({'answer': 'Dura 14 días [S1].', 'citations': ['S1']}))
    assert not result['abstained'] and result['reason'] == 'answered'
    assert [c['id'] for c in result['citations']] == ['S1']
    assert result['citations'][0]['text'] == PASSAGES[0]['text']
    call = client.chat.await_args.kwargs
    assert call['options']['temperature'] == 0 and call['format'] == 'json'
    prompt = call['messages'][-1]['content']
    assert '[S1]' in prompt and '[S2]' in prompt and UNKNOWN_ANSWER in prompt
    assert prompt.rstrip().endswith('PREGUNTA: ¿Cuánto dura la prueba?')


@pytest.mark.parametrize('content, reason', [
    ('esto no es json', 'invalid_model_output'),
    (json.dumps({'answer': UNKNOWN_ANSWER, 'citations': ['S1']}), 'model_abstained'),
    (json.dumps({'answer': 'Dura 14 días.', 'citations': []}), 'no_valid_citations'),
    (json.dumps({'answer': 'Dura 14 días.', 'citations': ['S5']}), 'no_valid_citations'),
    (json.dumps({'answer': '', 'citations': ['S1']}), 'model_abstained'),
])
async def test_unsafe_outputs_become_abstentions(content, reason):
    result, _ = await ask(content)
    assert result['abstained'] and result['answer'] == UNKNOWN_ANSWER
    assert result['citations'] == [] and result['reason'] == reason


async def test_spanish_keys_are_accepted():
    result, _ = await ask(json.dumps({'respuesta': 'Usa /v1.', 'citaciones': ['S2']}))
    assert not result['abstained'] and result['citations'][0]['id'] == 'S2'


async def test_verification_rejects_near_miss(monkeypatch):
    monkeypatch.setattr(answer_module.settings, 'verify_answers', True)
    patcher, client = fake_client(json.dumps({'answer': 'El abono anual cuesta 32 euros [S1].', 'citations': ['S1']}),
                                  json.dumps({'supported': False}))
    with patcher:
        result = await answer_question('¿Cuánto cuesta el abono anual?', PASSAGES)
    assert result['abstained'] and result['reason'] == 'failed_verification'
    assert client.chat.await_count == 2
    verify_prompt = client.chat.await_args_list[1].kwargs['messages'][0]['content']
    assert '¿Cuánto cuesta el abono anual?' in verify_prompt and PASSAGES[0]['text'] in verify_prompt


@pytest.mark.parametrize('verdict, abstains', [
    ({'supported': True}, False), ({'supported': 'sí'}, False), ({'supported': 'true'}, False),
    ({'supported': False}, True), ({'supported': 'quizá'}, True), ({}, True), ('no es json', True),
])
async def test_verification_only_accepts_explicit_yes(monkeypatch, verdict, abstains):
    monkeypatch.setattr(answer_module.settings, 'verify_answers', True)
    second = verdict if isinstance(verdict, str) else json.dumps(verdict)
    patcher, _ = fake_client(json.dumps({'answer': 'Dura 14 días [S1].', 'citations': ['S1']}), second)
    with patcher:
        result = await answer_question('¿Cuánto dura la prueba?', PASSAGES)
    assert result['abstained'] is abstains


async def test_verification_not_called_when_model_already_abstains(monkeypatch):
    monkeypatch.setattr(answer_module.settings, 'verify_answers', True)
    patcher, client = fake_client(json.dumps({'answer': UNKNOWN_ANSWER, 'citations': []}))
    with patcher:
        await answer_question('x?', PASSAGES)
    assert client.chat.await_count == 1
