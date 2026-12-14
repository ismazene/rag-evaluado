from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file='.env', env_file_encoding='utf-8', extra='ignore')

    documents_dir: str = 'data/documents'
    chroma_dir: str = 'data/chroma'
    embedding_model: str = 'sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2'
    # Prefijos que algunos modelos esperan (E5: 'query: ' y 'passage: '). Vacíos para MiniLM.
    embedding_query_prefix: str = ''
    embedding_passage_prefix: str = ''
    ollama_base_url: str = 'http://ollama:11434'
    ollama_model: str = 'qwen2.5:3b'
    ollama_timeout: float = Field(default=120.0, gt=0)
    ollama_num_ctx: int = Field(default=4096, ge=1024)
    # Modo estricto: segunda consulta al modelo que comprueba que la evidencia contiene exactamente el dato pedido.
    # Con qwen2.5:3b elimina las respuestas a preguntas "casi respondibles" pero rechaza ~25-35 % de respuestas
    # correctas (informes E8/V5), por eso no está activo por defecto.
    verify_answers: bool = False
    top_k: int = Field(default=5, ge=1, le=20)
    max_distance: float = Field(default=0.75, gt=0, le=2)
    # Cobertura mínima (0..1) del peso IDF de la pregunta para aceptar un fragmento solo por coincidencia léxica.
    min_lexical_score: float = Field(default=0.6, ge=0, le=1)
    chunk_size: int = Field(default=900, ge=100)
    chunk_overlap: int = Field(default=150, ge=0)
    max_upload_mb: int = Field(default=20, ge=1, le=200)
    cors_origins: list[str] = ['http://localhost:8001', 'http://127.0.0.1:8001']
    # Vacío = sin autenticación (uso local). Si se define, las rutas de escritura exigen la cabecera X-API-Key.
    api_key: str = ''


settings = Settings()
