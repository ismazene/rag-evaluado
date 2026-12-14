# RAG Evaluado

[![CI](https://github.com/ismazene/rag-evaluado/actions/workflows/ci.yml/badge.svg)](https://github.com/ismazene/rag-evaluado/actions/workflows/ci.yml)

Asistente local de preguntas sobre documentos (RAG: Retrieval-Augmented Generation) que **cita sus fuentes y se abstiene cuando no tiene evidencia**, con un arnés de evaluación reproducible que mide cuándo acierta, cuándo se abstiene y cuándo inventa. Todo corre en local: ningún documento sale de la máquina.

> Principio de diseño: medir la calidad antes de presentar una respuesta como fiable, y validar cada mejora con documentos que el sistema no ha visto.

## Resultados (v1.0)

| | Desarrollo (Orbe, 35 casos) | Validación (3 documentos, 25 casos no vistos) |
| --- | ---: | ---: |
| **Acierto (contenido)** | **94,3 %** (33/35) | **100 %** (25/25) |
| Falsas abstenciones | 3,4 % (1/29) | 0 % (0/18) |
| Abstención correcta sin fuente | 100 % (6/6) | 100 % (7/7) |
| **Respuestas inventadas sin fuente** | **0 %** | **0 %** |
| Evidencia de referencia en las citas | 96,6 % | 100 % |

Línea base (código anterior a v1.0, mismo modelo): 74,3 % en desarrollo y 92 % en validación, con **1 respuesta inventada de 7** en validación.

## Vista previa

| Chat con citas y abstención | Panel de evaluación |
| --- | --- |
| ![Chat](docs/chat.jpg) | ![Panel](docs/dashboard.jpg) |

## 1. Qué problema resuelve

Un LLM responde con aplomo aunque no sepa. En consulta documental eso es peor que no responder. Este proyecto:

1. Recupera solo fragmentos relevantes de los documentos del usuario (búsqueda híbrida semántica + léxica).
2. Obliga al modelo a responder únicamente con ese contexto y a citar los fragmentos usados.
3. Se abstiene ("No lo sé con los documentos disponibles") si no hay evidencia, si el modelo no cita un fragmento válido o si su salida no es JSON válido.
4. Mide todo ello sobre conjuntos fijos de preguntas, para que cada cambio se compare con datos y no con impresiones.

## 2. Arquitectura

```mermaid
flowchart LR
    D[PDF / TXT / MD] --> I[Secciones Markdown + frases completas]
    I --> E[Embeddings multilingües]
    I --> B[Índice BM25]
    E --> V[(ChromaDB)]
    Q[Pregunta] --> V
    Q --> B
    V --> F[Fusión RRF + puerta de relevancia]
    B --> F
    F -->|top 5| O[Ollama · qwen2.5:3b]
    O --> A[Respuesta con citas o abstención]
    A --> R[Runner de evaluación]
    R --> J[reports/*.json]
```

| Servicio | Tecnología | Puerto (solo localhost) |
| --- | --- | ---: |
| `dashboard` | Nginx sirviendo el panel y el chat | 8001 |
| `api` | FastAPI + Uvicorn (usuario no root, healthcheck) | 8000 |
| `ollama` | Generación con `qwen2.5:3b` | 11434 |

Decisiones técnicas y su motivo:

- **Fragmentación por estructura**: cada sección Markdown se trocea por frases completas (máx. 900 caracteres, solape por frases) y el título de la sección viaja dentro del fragmento. Antes se cortaba cada 900 caracteres a mitad de frase.
- **Búsqueda híbrida**: embeddings `paraphrase-multilingual-MiniLM-L12-v2` (significado) + BM25 propio (cifras, códigos como `ORB-`, nombres), fusionados con Reciprocal Rank Fusion.
- **Puerta de relevancia en dos vías**: un fragmento pasa si está semánticamente cerca (distancia coseno ≤ 0,75) o si cubre al menos el 60 % del peso IDF de la pregunta. La cobertura no se normaliza por el mejor resultado, así que una pregunta sobre algo ausente del corpus no deja pasar nada.
- **Abstención en tres capas**: sin fragmentos relevantes, salida del modelo no válida, o respuesta sin cita a un fragmento recuperado.
- **`temperature=0`, semilla fija y salida JSON**: respuestas deterministas; las evaluaciones se reproducen exactamente.

## 3. Estructura del repositorio

```text
app/api/           rutas FastAPI (documentos, preguntas, estado, evaluación) y autenticación opcional
app/ingestion/     lectura de PDF/TXT/MD y fragmentación por secciones y frases
app/retrieval/     búsqueda híbrida (store.py) y generación con citas (answer.py)
app/evaluation/    métricas y runner reproducible
app/static/        panel y chat web (HTML/JS sin dependencias)
evals/             corpus de desarrollo (Orbe) y conjunto de validación (holdout/)
tests/             111 pruebas: unitarias, de propiedades, de API y extremo a extremo
reports/           informes medidos en JSON; reports/experimentos guarda cada paso
.github/workflows/ CI: lint, pruebas con cobertura y construcción de la imagen
```

## 4. Cómo ejecutarlo

Requisitos: Docker Desktop con Compose y conexión a Internet en la primera descarga (imágenes y modelos).

```powershell
docker compose up -d --build
docker compose exec ollama ollama pull qwen2.5:3b
```

- Panel: <http://localhost:8001/>
- Chat: <http://localhost:8001/chat.html>
- API interactiva: <http://localhost:8000/docs>

API:

| Método | Ruta | Descripción |
| --- | --- | --- |
| `POST` | `/api/documents` | Sube PDF/TXT/MD; si ya existe un documento con ese nombre, lo sustituye |
| `GET` | `/api/documents` | Lista documentos indexados y su número de fragmentos |
| `DELETE` | `/api/documents/{nombre}` | Elimina un documento y sus fragmentos |
| `POST` | `/api/ask` | `{"question": "..."}` → respuesta, citas, motivo de abstención, latencia y fragmentos recuperados |
| `POST` | `/api/evaluation/run` | Lanza la evaluación (409 si ya hay una en curso) |
| `GET` | `/api/evaluation/latest` · `/api/status` | Último informe · estado de servicios |

```powershell
curl.exe -X POST http://localhost:8000/api/documents -F "file=@evals/manual_demo.md"
curl.exe -X POST http://localhost:8000/api/ask -H "Content-Type: application/json" -d "{\"question\":\"¿Cuánto dura la prueba gratuita?\"}"
```

Configuración por variables de entorno o `.env` (ver `app/config.py`): `TOP_K`, `MAX_DISTANCE`, `MIN_LEXICAL_SCORE`, `CHUNK_SIZE`, `MAX_UPLOAD_MB`, `OLLAMA_MODEL`, `API_KEY`…

**Actualizar desde una versión anterior a v1.0**: el contenedor ya no corre como root y la fragmentación cambió. Borra `data/chroma` (se regenera) y vuelve a subir los documentos.

## 5. Evaluación

Dos conjuntos:

- **Desarrollo** (`evals/dataset.jsonl`): 35 preguntas sobre el manual ficticio de Orbe (29 respondibles, 6 sin respuesta). Es el que se usó para decidir los cambios.
- **Validación** (`evals/holdout.jsonl`): 25 preguntas nuevas (18 respondibles, 7 sin respuesta) sobre dos documentos ficticios que no existían al diseñar los cambios: una guía de biblioteca en Markdown y unas normas de gimnasio en texto plano sin títulos. Se evalúa con los **tres documentos indexados a la vez**, así que el sistema tiene que elegir el documento correcto. Incluye una trampa: una pregunta sobre "multas" en Orbe que no existen.

```powershell
docker compose exec -T api python -m app.evaluation.runner --no-judge --label "mi prueba"
docker compose exec -T api python -m app.evaluation.runner --no-judge --dataset evals/holdout.jsonl   # con los 3 documentos indexados
```

Dos reglas de acierto, ambas en cada informe:

- **Acierto (contenido)**, `accuracy_rate_recall`: la respuesta contiene todas las palabras con contenido de la referencia y no pasa de 300 caracteres (para no premiar volcar el contexto). Si no hay respuesta en la fuente, es correcto abstenerse.
- **Acierto estricto**, `accuracy_rate`: F1 por tokens ≥ 0,45, la regla original. Se mantiene para comparar con el histórico, pero penaliza respuestas correctas redactadas en frase completa: "La prueba admite hasta 5 miembros" frente a "5 miembros" da F1 = 0,44 y cuenta como fallo.

Pasos medidos, cambiando una sola cosa cada vez (informes en `reports/experimentos/`):

| Paso | Cambio | Acierto (contenido) | Acierto estricto | Falsas abstenciones | Inventa |
| --- | --- | ---: | ---: | ---: | ---: |
| E0 | Línea base (reproduce exactamente el informe de octubre) | 74,3 % | 45,7 % | 24,1 % | 0 % |
| E1 | Fragmentos por sección y frase | 85,7 % | 48,6 % | 13,8 % | 0 % |
| E2 | + búsqueda híbrida BM25 | **94,3 %** | 57,1 % | **3,4 %** | **0 %** |
| E3 | + prompt de sistema "respuestas breves" | 85,7 % | 71,4 % | 3,4 % | **16,7 %** |
| E3b | E2 + análisis robusto de la salida | 94,3 % | 57,1 % | 3,4 % | 0 % |
| E4 | E3b con embeddings `paraphrase-multilingual-mpnet-base-v2` | 88,6 % | 62,9 % | 3,4 % | 0 % |
| E6 | E3b con embeddings `multilingual-e5-small` (umbral 0,21) | 97,1 % | 60,0 % | 0 % | 0 % |

**E3 se descartó**: subió el F1 porque las respuestas eran más cortas, pero inventó una respuesta en 1 de las 6 preguntas sin fuente. En este proyecto una respuesta inventada pesa más que una abstención de más.

**E4 y E6 se descartaron** (intentos de resolver `orbe-09` con un modelo de embeddings más potente, sin tocar umbrales a mano):

- mpnet empeoró en desarrollo (88,6 %).
- E5 parecía la mejor versión en desarrollo (97,1 %, `orbe-09` resuelta, 0 falsas abstenciones). Pero en el **conjunto de validación bajó al 92 % e inventó 1 respuesta de 7**: a "¿cuánto cuesta la cuota anual del gimnasio?" contestó con la cuota mensual. Era sobreajuste al conjunto de desarrollo, y el conjunto de validación existe precisamente para detectarlo.

El código admite cualquiera de esos modelos (`EMBEDDING_MODEL`, `EMBEDDING_QUERY_PREFIX`, `EMBEDDING_PASSAGE_PREFIX`; cada modelo usa su propia colección), pero el valor por defecto sigue siendo MiniLM.

Lectura honesta:

- Los dos fallos que quedan en desarrollo son reales: `orbe-09` se abstiene porque la pregunta dice "permite como máximo" y el texto "admite hasta" (ni la vía semántica ni la léxica llegan al umbral); `orbe-29` responde "máximo de 7 días" donde la referencia dice "hasta 7 días" (respuesta correcta, pero la métrica no lo reconoce).
- `orbe-09` se puede "arreglar" bajando un umbral o cambiando de modelo, pero las dos vías se probaron o se descartaron por ajustarse a una pregunta concreta o por empeorar la seguridad en validación. Se prefiere una abstención de más a una respuesta inventada.
- Los corpus son sintéticos y pequeños; los porcentajes tienen un margen de error amplio. El 100 % de validación son 25 casos, no una garantía.
- El juez de fidelidad (el mismo modelo evaluándose a sí mismo) no se usó en estas cifras.

## 6. Pruebas

```powershell
pip install torch --index-url https://download.pytorch.org/whl/cpu
pip install -r requirements-dev.txt
ruff check app tests
pytest --cov                 # 107 pruebas offline, cobertura 94 % en CI
pytest -m e2e                # 4 pruebas contra la pila real (API + Ollama levantados)
```

- **Fragmentación**: incluye pruebas por propiedades con Hypothesis (cientos de textos aleatorios): ningún fragmento supera el tamaño, no se pierde texto y el solape es exacto.
- **Búsqueda**: ChromaDB real con un embedding determinista de prueba; rescate léxico de códigos exactos, filtrado de preguntas sin relación, sustitución y borrado de documentos.
- **Generación**: todas las salidas peligrosas del modelo (JSON roto, citas inventadas, citas fuera de rango, "S1" dentro de otra palabra) terminan en abstención.
- **API**: validación de entrada, límite de tamaño leyendo por bloques, recorrido de rutas (`../../etc/passwd.md`), nombres con caracteres peligrosos, PDF corrupto, codificación antigua de Windows, autenticación por clave, CORS, 409 por evaluación concurrente y 503 sin filtrar detalles internos.
- **Extremo a extremo**: sube un documento con nombre único, comprueba respuesta citada, recuperación de un código exacto y dos abstenciones, y lo borra al terminar.

## 7. Seguridad y privacidad

- Todo se ejecuta en local; los puertos se publican solo en `127.0.0.1`.
- La API corre con un usuario sin privilegios dentro del contenedor.
- `API_KEY` opcional: si se define, las rutas de documentos, preguntas y evaluación exigen la cabecera `X-API-Key` (comparación en tiempo constante).
- Subidas: extensión permitida, nombre saneado, límite de tamaño aplicado mientras se lee (sin cargar el archivo entero en memoria), escritura atómica y borrado si no se puede procesar.
- Los errores del modelo devuelven un mensaje genérico; los detalles quedan en los logs.
- CORS restringido al panel; cabeceras `X-Content-Type-Options` y `Referrer-Policy`.
- El chat inserta todo el texto que llega de la API como texto, nunca como HTML (probado con nombres de archivo maliciosos).
- `data/`, `.env*` y claves están en `.gitignore`.

## 8. Pendiente

1. Ampliar el conjunto de validación: con 25 casos, un solo fallo mueve el resultado 4 puntos.
2. Un corpus público real con licencia clara y preguntas revisadas por una persona.
3. Juez de fidelidad con un modelo distinto del que responde.
4. Con un modelo de embeddings más fuerte (E5), añadir una comprobación de que la respuesta contesta a lo que se pregunta (cuota anual frente a mensual) antes de adoptarlo.

## 9. Licencia

MIT. Ver [LICENSE](LICENSE).

## 10. Autoría y asistencia

Proyecto de portfolio dirigido por Ismael: él define el objetivo, las prioridades y acepta los resultados. La implementación y revisión se hicieron con asistencia de IA (Codex y Claude Code). Las cifras proceden de ejecuciones guardadas en `reports/`; los corpus son sintéticos y no contienen datos reales. El diseño visual del panel y el chat está inspirado en la estética de plataformas de inteligencia (fondo oscuro, acento dorado), sin usar marcas ni recursos de terceros.
