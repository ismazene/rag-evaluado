"""Pruebas contra la pila real (API + ChromaDB + modelo de embeddings + Ollama).

Ejecutar con la pila levantada:  pytest -m e2e   (variable RAG_API_URL, por defecto http://127.0.0.1:8000)
Suben un documento propio con nombre único y lo borran al terminar, así no contaminan el corpus de evaluación.
"""
import os
import uuid

import httpx
import pytest

pytestmark = pytest.mark.e2e
BASE = os.environ.get('RAG_API_URL', 'http://127.0.0.1:8000')
HEADERS = {'X-API-Key': os.environ['API_KEY']} if os.environ.get('API_KEY') else {}
DOC = """# Faro Norte

## Horario
El faro abre al público los sábados de 10:00 a 14:00.

## Datos técnicos
La linterna tiene un alcance de 22 millas náuticas. El código del faro es FN-7731.
"""


@pytest.fixture(scope='module')
def api():
    with httpx.Client(base_url=BASE, headers=HEADERS, timeout=180) as client:
        try:
            client.get('/health').raise_for_status()
        except httpx.HTTPError:
            pytest.skip(f'La API no responde en {BASE}')
        if not client.get('/api/status').json()['runtime']['model_installed']:
            pytest.skip('Ollama no tiene el modelo configurado')
        name = f'e2e-{uuid.uuid4().hex[:8]}.md'
        client.post('/api/documents', files={'file': (name, DOC.encode(), 'text/markdown')}).raise_for_status()
        yield client
        client.delete(f'/api/documents/{name}')


def ask(api, question):
    response = api.post('/api/ask', json={'question': question})
    response.raise_for_status()
    return response.json()


def test_answers_with_citation_to_the_right_fragment(api):
    body = ask(api, '¿Qué alcance tiene la linterna del Faro Norte?')
    assert not body['abstained'], body
    assert '22' in body['answer']
    assert any('22 millas' in c['text'] for c in body['citations'])


def test_exact_code_is_retrieved(api):
    body = ask(api, '¿Cuál es el código del Faro Norte?')
    assert not body['abstained'] and 'FN-7731' in body['answer'], body


def test_abstains_on_missing_information(api):
    body = ask(api, '¿Cuánto cuesta la entrada al Faro Norte?')
    assert body['abstained'] and body['citations'] == [], body


def test_abstains_on_unrelated_question(api):
    assert ask(api, '¿Quién ganó el mundial de fútbol de 1998?')['abstained']
