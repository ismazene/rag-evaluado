import asyncio
import json
import logging
import re
import secrets
import time
from pathlib import Path

import httpx
import ollama
from fastapi import APIRouter, Depends, File, Header, HTTPException, UploadFile
from fastapi.concurrency import run_in_threadpool
from fastapi.responses import FileResponse
from pydantic import BaseModel, Field, field_validator

from app.config import settings
from app.evaluation.runner import run_evaluation
from app.ingestion.chunking import SUPPORTED_SUFFIXES, chunk_document
from app.retrieval.answer import answer_question
from app.retrieval.store import get_store

logger = logging.getLogger(__name__)
STATUS_FILE = Path(__file__).resolve().parents[1] / 'static' / 'project-status.json'
_READ_BLOCK = 1024 * 1024
_UNSAFE_NAME = re.compile(r'[^\w.\- ()]+', re.UNICODE)
_evaluation_lock = asyncio.Lock()
# Errores de infraestructura del modelo: el cliente puede reintentar cuando Ollama esté disponible.
_MODEL_ERRORS = (ollama.ResponseError, httpx.HTTPError, ConnectionError, TimeoutError)


def require_api_key(x_api_key: str | None = Header(default=None)) -> None:
    if settings.api_key and not secrets.compare_digest(x_api_key or '', settings.api_key):
        raise HTTPException(status_code=401, detail='Falta la cabecera X-API-Key o no es válida.')


public = APIRouter()
router = APIRouter(dependencies=[Depends(require_api_key)])


class AskRequest(BaseModel):
    question: str = Field(min_length=2, max_length=2000)

    @field_validator('question')
    @classmethod
    def not_blank(cls, value: str) -> str:
        value = ' '.join(value.split())
        if len(value) < 2:
            raise ValueError('La pregunta está vacía.')
        return value


class EvaluationRequest(BaseModel):
    use_judge: bool = True


def safe_filename(raw: str | None) -> str:
    name = Path((raw or '').replace('\\', '/')).name.strip()
    name = _UNSAFE_NAME.sub('_', name).strip('. ')
    if not name or Path(name).suffix.lower() not in SUPPORTED_SUFFIXES:
        raise HTTPException(status_code=415, detail='Formato no admitido. Usa PDF, TXT o MD.')
    return name[:150]


@public.get('/status', tags=['estado'])
async def project_status() -> dict:
    try:
        status = json.loads(STATUS_FILE.read_text(encoding='utf-8-sig'))
    except (OSError, json.JSONDecodeError):
        status = {}
    status['runtime'] = {'api': True, 'ollama': False, 'model_installed': False, 'models': [],
                         'evaluation_running': _evaluation_lock.locked()}
    try:
        available = await ollama.AsyncClient(host=settings.ollama_base_url, timeout=5).list()
        names = [model.model for model in available.models]
        status['runtime'].update(ollama=True, model_installed=settings.ollama_model in names, models=names)
    except Exception as exc:  # el estado nunca debe fallar por Ollama caído
        logger.debug('Ollama no disponible: %r', exc)
    return status


@public.get('/demo-document', tags=['demo'])
def demo_document() -> FileResponse:
    path = Path('evals/manual_demo.md')
    if not path.exists():
        raise HTTPException(status_code=404, detail='Aún no hay documento de demostración.')
    return FileResponse(path, filename='manual_demo.md', media_type='text/markdown')


@router.get('/documents', tags=['documentos'])
async def list_documents() -> dict:
    return {'documents': await run_in_threadpool(get_store().list_sources)}


@router.post('/documents', tags=['documentos'])
async def upload_document(file: UploadFile = File(...)) -> dict:
    filename = safe_filename(file.filename)
    limit = settings.max_upload_mb * 1024 * 1024
    destination = Path(settings.documents_dir)
    destination.mkdir(parents=True, exist_ok=True)
    temporary = destination / f'.{secrets.token_hex(8)}.upload'
    size = 0
    try:
        with temporary.open('wb') as handle:
            # Se lee por bloques: un archivo enorme se corta al pasar el límite, sin cargarlo entero en memoria.
            while block := await file.read(_READ_BLOCK):
                size += len(block)
                if size > limit:
                    raise HTTPException(status_code=413, detail=f'El límite por archivo es {settings.max_upload_mb} MB.')
                handle.write(block)
        if size == 0:
            raise HTTPException(status_code=400, detail='El archivo está vacío.')
        path = destination / filename
        temporary.replace(path)
    finally:
        temporary.unlink(missing_ok=True)

    try:
        chunks = await run_in_threadpool(chunk_document, path)
    except Exception as exc:
        path.unlink(missing_ok=True)
        logger.info('Documento rechazado %s: %s', filename, exc)
        raise HTTPException(status_code=422, detail=f'No se pudo leer el documento: {type(exc).__name__}.') from exc
    if not chunks:
        path.unlink(missing_ok=True)
        raise HTTPException(status_code=422, detail='El documento no contiene texto extraíble (¿PDF escaneado?).')
    removed, added = await run_in_threadpool(get_store().replace_source, filename, chunks)
    return {'filename': filename, 'chunks_indexed': added, 'replaced': removed > 0}


@router.delete('/documents/{source}', tags=['documentos'])
async def delete_document(source: str) -> dict:
    name = Path(source).name
    removed = await run_in_threadpool(get_store().delete_source, name)
    file_path = Path(settings.documents_dir) / name
    if not removed and not file_path.exists():
        raise HTTPException(status_code=404, detail='Ese documento no está indexado.')
    file_path.unlink(missing_ok=True)
    return {'source': name, 'chunks_deleted': removed}


@router.post('/ask', tags=['preguntas'])
async def ask(request: AskRequest) -> dict:
    started = time.perf_counter()
    passages = await run_in_threadpool(get_store().search, request.question, settings.top_k)
    try:
        result = await answer_question(request.question, passages)
    except _MODEL_ERRORS as exc:
        logger.warning('Fallo del modelo: %r', exc)
        raise HTTPException(
            status_code=503,
            detail='El modelo no está disponible. Comprueba que Ollama esté activo y tenga el modelo configurado.',
        ) from exc
    result['latency_ms'] = round((time.perf_counter() - started) * 1000)
    result['retrieval'] = [
        {key: item.get(key) for key in ('id', 'source', 'page', 'section', 'distance', 'lexical', 'score')}
        for item in passages
    ]
    return result


@router.post('/evaluation/run', tags=['evaluación'])
async def evaluate(request: EvaluationRequest) -> dict:
    if _evaluation_lock.locked():
        raise HTTPException(status_code=409, detail='Ya hay una evaluación en curso. Espera a que termine.')
    async with _evaluation_lock:
        try:
            return await run_evaluation(use_judge=request.use_judge)
        except _MODEL_ERRORS as exc:
            raise HTTPException(status_code=503, detail='No se pudo ejecutar la evaluación: el modelo no responde.') from exc


@public.get('/evaluation/latest', tags=['evaluación'])
def latest_evaluation() -> dict:
    path = Path('reports/latest.json')
    if not path.exists():
        raise HTTPException(status_code=404, detail='Aún no hay una evaluación guardada.')
    return json.loads(path.read_text(encoding='utf-8-sig'))
