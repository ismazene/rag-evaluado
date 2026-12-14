import asyncio
from unittest.mock import AsyncMock

import httpx
import pytest
from fastapi.testclient import TestClient

from app.api import routes
from app.config import settings
from app.main import app


@pytest.fixture
def client(store, tmp_path, monkeypatch):
    monkeypatch.setattr(settings, 'documents_dir', str(tmp_path / 'docs'))
    monkeypatch.setattr(settings, 'api_key', '')
    monkeypatch.setattr(routes, 'get_store', lambda: store)
    with TestClient(app) as test_client:
        yield test_client


def upload(client, name, content, **kwargs):
    return client.post('/api/documents', files={'file': (name, content, 'application/octet-stream')}, **kwargs)


def test_health_and_security_headers(client):
    response = client.get('/health')
    assert response.json() == {'status': 'ok'}
    assert response.headers['x-content-type-options'] == 'nosniff'


def test_status_survives_ollama_down(client, monkeypatch):
    monkeypatch.setattr(settings, 'ollama_base_url', 'http://127.0.0.1:1')
    runtime = client.get('/api/status').json()['runtime']
    assert runtime['api'] is True and runtime['ollama'] is False and runtime['evaluation_running'] is False


class TestUpload:
    def test_upload_list_replace_delete(self, client, tmp_path):
        first = upload(client, 'manual.md', '# A\nLa ruta es /v1.\n## B\nSoporte lunes.'.encode())
        assert first.status_code == 200 and first.json() == {'filename': 'manual.md', 'chunks_indexed': 2, 'replaced': False}
        second = upload(client, 'manual.md', b'Solo una frase.')
        assert second.json()['replaced'] is True
        assert client.get('/api/documents').json() == {'documents': [{'source': 'manual.md', 'chunks': 1}]}
        deleted = client.delete('/api/documents/manual.md')
        assert deleted.json() == {'source': 'manual.md', 'chunks_deleted': 1}
        assert not (tmp_path / 'docs' / 'manual.md').exists()
        assert client.delete('/api/documents/manual.md').status_code == 404

    @pytest.mark.parametrize('name', ['x.exe', 'x.docx', 'sin_extension', '.md', '', 'x.md.exe'])
    def test_rejects_unsupported_formats(self, client, name):
        assert upload(client, name or 'x', b'hola').status_code in (415, 422)

    def test_rejects_empty(self, client):
        assert upload(client, 'vacio.txt', b'').status_code == 400

    def test_rejects_whitespace_only_text(self, client):
        assert upload(client, 'blanco.txt', b'   \n\t ').status_code == 422

    def test_size_limit_is_enforced_while_streaming(self, client, monkeypatch, tmp_path):
        monkeypatch.setattr(settings, 'max_upload_mb', 1)
        response = upload(client, 'grande.txt', b'a' * (1024 * 1024 + 1))
        assert response.status_code == 413
        assert list((tmp_path / 'docs').iterdir()) == []  # no quedan temporales

    @pytest.mark.parametrize('evil, expected', [
        ('../../etc/passwd.md', 'passwd.md'), ('..\\..\\win.md', 'win.md'), ('a<b>|c.md', 'a_b_c.md'),
    ])
    def test_path_traversal_and_unsafe_names(self, client, tmp_path, evil, expected):
        response = upload(client, evil, b'contenido valido.')
        assert response.status_code == 200 and response.json()['filename'] == expected
        assert (tmp_path / 'docs' / expected).exists()

    def test_corrupt_pdf_is_rejected_and_removed(self, client, tmp_path):
        response = upload(client, 'roto.pdf', b'%PDF-1.4 esto no es un pdf')
        assert response.status_code == 422
        assert not (tmp_path / 'docs' / 'roto.pdf').exists()

    def test_legacy_windows_encoding_is_accepted(self, client, store):
        assert upload(client, 'latin1.txt', 'El año fiscal.'.encode('cp1252')).status_code == 200
        assert 'año' in store.search('año fiscal', 1)[0]['text']


class TestAsk:
    @pytest.mark.parametrize('payload', [
        {}, {'question': ''}, {'question': ' '}, {'question': '   a   '}, {'question': 'x' * 2001}, {'question': 3},
    ])
    def test_validation(self, client, payload):
        assert client.post('/api/ask', json=payload).status_code == 422

    def test_ask_returns_answer_latency_and_retrieval(self, client, monkeypatch):
        upload(client, 'orbe.md', '# Orbe\n## API\nLa API usa la ruta base /v1.'.encode())
        fake = AsyncMock(return_value={'answer': 'Usa /v1 [S1].', 'citations': [], 'abstained': False, 'reason': 'answered'})
        monkeypatch.setattr(routes, 'answer_question', fake)
        body = client.post('/api/ask', json={'question': '  ¿Cuál es la ruta base de la API?  '}).json()
        assert body['answer'] == 'Usa /v1 [S1].' and isinstance(body['latency_ms'], int)
        assert body['retrieval'] and body['retrieval'][0]['id'] == 'S1' and 'text' not in body['retrieval'][0]
        assert fake.await_args.args[0] == '¿Cuál es la ruta base de la API?'

    def test_model_down_returns_503_without_leaking(self, client, monkeypatch):
        monkeypatch.setattr(routes, 'answer_question', AsyncMock(side_effect=httpx.ConnectError('boom 10.0.0.1')))
        response = client.post('/api/ask', json={'question': '¿algo?'})
        assert response.status_code == 503 and '10.0.0.1' not in response.text


class TestAuth:
    def test_api_key_required_when_configured(self, client, monkeypatch):
        monkeypatch.setattr(settings, 'api_key', 's3creto')
        assert client.get('/api/documents').status_code == 401
        assert client.get('/api/documents', headers={'X-API-Key': 'otra'}).status_code == 401
        assert client.get('/api/documents', headers={'X-API-Key': 's3creto'}).status_code == 200
        assert client.get('/api/status').status_code == 200  # el estado sigue siendo público
        assert client.get('/health').status_code == 200


class TestEvaluation:
    def test_concurrent_run_is_rejected(self, client, monkeypatch):
        # Se ocupa el candado desde fuera y se comprueba que una segunda ejecución recibe 409.
        loop = asyncio.new_event_loop()
        try:
            loop.run_until_complete(routes._evaluation_lock.acquire())
            response = client.post('/api/evaluation/run', json={'use_judge': False})
        finally:
            routes._evaluation_lock.release()
            loop.close()
        assert response.status_code == 409

    def test_run_delegates_to_runner(self, client, monkeypatch):
        monkeypatch.setattr(routes, 'run_evaluation', AsyncMock(return_value={'total_cases': 1}))
        assert client.post('/api/evaluation/run', json={'use_judge': False}).json() == {'total_cases': 1}

    def test_cors_only_for_dashboard_origin(self, client):
        ok = client.options('/api/ask', headers={'Origin': 'http://localhost:8001', 'Access-Control-Request-Method': 'POST'})
        bad = client.options('/api/ask', headers={'Origin': 'http://evil.example', 'Access-Control-Request-Method': 'POST'})
        assert ok.headers.get('access-control-allow-origin') == 'http://localhost:8001'
        assert 'access-control-allow-origin' not in bad.headers
