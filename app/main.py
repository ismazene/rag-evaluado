import logging

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles

from app.api.routes import public, router
from app.config import settings

logging.basicConfig(level=logging.INFO, format='%(asctime)s %(levelname)s %(name)s: %(message)s')

app = FastAPI(
    title='RAG Evaluado',
    description='Asistente de documentos con respuestas citadas y evaluación de calidad.',
    version='1.0.0',
)
app.include_router(public, prefix='/api')
app.include_router(router, prefix='/api')

app.add_middleware(
    CORSMiddleware,
    allow_origins=settings.cors_origins,
    allow_methods=['GET', 'POST', 'DELETE'],
    allow_headers=['Content-Type', 'X-API-Key'],
)


@app.middleware('http')
async def security_headers(request, call_next):
    response = await call_next(request)
    response.headers.setdefault('X-Content-Type-Options', 'nosniff')
    response.headers.setdefault('Referrer-Policy', 'no-referrer')
    return response


@app.get('/health', tags=['estado'])
def health() -> dict[str, str]:
    return {'status': 'ok'}


app.mount('/', StaticFiles(directory='app/static', html=True), name='dashboard')
