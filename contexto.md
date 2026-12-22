# Contexto del proyecto: Sentinel 2.0

Archivo vivo con el contexto del proyecto para quien retome el trabajo (Amo o un asistente).
Actualizar al cerrar cada fase o cuando cambie una decisión.

## Objetivo
Reconstruir Sentinel-X (detector de fraude de 2025/2026) como un proyecto de portafolio de
"data scientist agéntico" para 2027: detección tabular rigurosa, luego grafos y streaming, luego
agentes LLM que investigan casos. Todo lo visible para el público va en inglés.

## Decisiones vigentes
- Se reescribe este mismo repo. La rama `v1-legacy` ya no se usa (Amo pidió borrarla el 22 dic 2026; el borrado se hace en GitHub); el commit
  `a1f6f4d` de la v1 sigue en el historial de `main`.
- Demo pública: https://sentinel-aml-agents.streamlit.app/ (Streamlit Cloud, Python 3.13, rama `main`).
  Los hilos de OpenMP van limitados a 2; sin ese tope el entrenamiento no terminaba.
- Presupuesto $0: solo herramientas gratuitas o locales (Kaggle GPU, Ollama en local, Groq free
  tier para la demo, Streamlit Community Cloud). Nada que pida tarjeta.
- Trabajo por ramas y PR. Nunca se agrega a Claude como colaborador ni co-autor en commits.
- Datasets: IEEE-CIS (modelo principal), BAF (fairness y drift); fases siguientes: IBM AMLworld
  (grafos), PaySim (stream).
- Plan completo e investigación: documento "Sentinel 2.0: investigación de stack" en Claude.

## Estado por fase
| Fase | Contenido | Estado |
| --- | --- | --- |
| 1. Núcleo tabular | Features de velocidad sin fuga, split temporal, LightGBM vs baseline, umbral por costo, SHAP, fairness/drift con BAF, API FastAPI, tests y CI | Mergeado (PR #5, 11 dic 2026) |
| 2. Grafos y streaming | AMLworld, features de grafo sin fuga, LightGBM con/sin grafo, GNN PNA (PyG), minero de motivos + HTML, Neo4j, Redpanda + Redis, docker-compose | Mergeado (PR #6, 11 dic 2026); números reales en el README |
| 3. Agentes | LangGraph (triage, investigador, redactor) en zona gris, aprobación humana con interrupt, servidor sentinel-mcp, LLM local/gratuito con respaldo, Langfuse, evaluación agente vs modelo | Mergeado (PR #8, 12 dic 2026); falta corrida con LLM real |
| 4. Demo y MLOps | Consola Streamlit con modo replay (Community Cloud), Prometheus + Grafana, LLM-as-judge, gate de evaluación en CI, guion de video | En PR (12 dic 2026) |

## Bugs de la v1 corregidos en la fase 1
- El `StandardScaler` se ajustaba con todo el dataset antes del split (fuga de información).
- La app ponía en cero 25 de las 28 variables, así que las predicciones no reflejaban el modelo.
- Split aleatorio (sobreestima el rendimiento en fraude), SMOTE, umbral fijo de 0.5, sin tests.

## Fase 4: qué se hizo y decisiones (en PR, 12 dic 2026)
- `streamlit_app.py` (raíz, lo pide Community Cloud): pestañas Live stream (StreamScorer real con
  feature store en memoria, calentado con el 70% inicial), Case queue (agentes, grafo del
  remitente, aprobar/rechazar, auditoría, verdad oculta al final), Results (números reales de
  `docs/results.json`, copiados del README) y How it works. Sin llaves ni descargas: al arrancar
  genera datos sintéticos y entrena (`sentinel/demo.py`). Modelos: reglas, replay
  (`demo/answers.jsonl`) o Groq/Gemini si hay llave en Secrets. `requirements.txt` = `.[agents,demo]`.
- Monitoreo (`sentinel/monitoring.py`): métricas Prometheus en scorer, API (`/metrics`) y agentes;
  `--metrics-port` en `stream-score` y `mcp-serve`. `docker compose --profile monitoring` levanta
  Prometheus y Grafana con dashboard provisionado (`monitoring/`), acceso anónimo de solo
  lectura en local. Probado con contenedores reales en la nube (captura en `docs/`).
- LLM-as-judge (`agents/judge.py`): califica cada SAR (grounded, complete, actionable 1-5), va a
  la evaluación y a Langfuse como score de la sesión. `agent-eval` tiene gates
  (`--min-agent-f1`, `--max-hallucination`, `--min-judge`) y CI los corre con el modelo fake.
- Guion del video de 3 min: `docs/demo-video-script.md`.
- Versión 2.0.0b1.

### Pendientes de la fase 4 (los hace Amo)
- Publicar la demo: share.streamlit.io > New app > repo, rama `main`, archivo `streamlit_app.py`.
- Correr `agent-eval` con Ollama/Groq y grabar `demo/answers.jsonl` (ver `demo/README.md`) con los
  mismos datos de `artifacts/demo/` que usa la app; subirlo para el modo replay.
- Grabar el video con el guion y poner los links (demo y video) en el README.

## Fase 3: qué se hizo y decisiones (PR #8, 12 dic 2026)
- Paquete `src/sentinel/agents/`: grafo LangGraph (`graph.py`) con `gate` (código, no LLM) ->
  `triage` -> `collect` -> bucle `investigator` <-> `run_tool` (tope de pasos) -> `summarize`
  -> `write_report` -> `human_review` (`interrupt()`) -> `finalize`. Solo los casos en la zona
  gris del modelo llegan al LLM; por defecto la zona es [umbral/2, max(0.5, 2*umbral)).
- Herramientas (`tools.py`): perfil de cuenta, minero de motivos (`explain_account`), vecinos,
  camino de dinero, casos similares (kNN numpy sobre features de grafo; sustituto de pgvector)
  y score con reason codes. Opción `--neo4j` para usar `GraphQueries`.
- Anti-fuga: las herramientas nunca devuelven etiquetas ni tipologías, solo ven transferencias
  hasta la hora de la alerta + horizonte (24 h por defecto, `--horizon-hours 0` para tiempo
  real estricto) y los casos similares solo usan casos confirmados 7 días antes de la alerta.
- Citas verificadas: el reporte SAR solo puede citar `edge_id` que devolvió alguna herramienta;
  los inventados se quitan y se cuentan (tasa de citas alucinadas en la evaluación).
- Humano en el ciclo: bloquear cuenta siempre pide aprobación. Checkpoints en SQLite por caso
  (`artifacts/agents/checkpoints.db`) y casos + auditoría en `artifacts/agents/cases.db`, así se
  puede aprobar horas después desde otro proceso, el CLI o el servidor MCP.
- LLM agnóstico (`llm.py`): un cliente `httpx` para la API compatible con OpenAI (Ollama, Groq,
  Gemini, OpenRouter), salida con JSON schema, respaldo a JSON mode, quita `<think>`, un turno de
  reparación, cadena de respaldo si un free tier da 429, y modo grabar/reproducir para la demo
  sin llaves. `fake` = política de reglas determinista para tests/CI (sus números NO son de un
  LLM). Modelos por defecto (dic 2026): `qwen3:8b`, `openai/gpt-oss-120b` (Groq),
  `gemini-3.8-flash`, `openai/gpt-oss-120b:free` (OpenRouter).
- Servidor `sentinel-mcp` (`mcp_server.py`, SDK `mcp` 2.x, donde FastMCP ahora se llama
  `MCPServer`): 12 herramientas + un prompt; stdio o streamable-http.
- Langfuse opcional (`tracing.py`, SDK v5 basado en OpenTelemetry): una traza por caso con nodos,
  generaciones (tokens, latencia) y herramientas. Verificado capturando el export OTLP.
- Evaluación (`evaluate.py`, `sentinel agent-eval`): set dorado de la zona gris del periodo de
  test (hasta 50% lavado), agente vs umbral del modelo, casos que el agente arregló y rompió,
  tasa de escalamiento, exactitud de tipología, citas alucinadas, tokens y latencia por caso.
- No se pudo probar con un LLM real desde la nube (la red no permite bajar modelos); todo lo
  real queda para la PC de Amo con Ollama o con la llave de Groq.

### Probarlo en Windows (PowerShell, en `PROYECTO_sentinel` con el .venv activo)
```powershell
pip install -e ".[agents,tracing]"
sentinel aml-synth --out data/aml-synthetic --n-accounts 1500 --days 10 --n-attempts 48
sentinel aml-train --data data/aml-synthetic/SYNTH_Trans.csv --out artifacts/aml-synthetic --dataset-name synthetic
sentinel agent-investigate                      # LLM fake, pregunta si apruebas el bloqueo
ollama pull qwen3:8b                            # con Ollama instalado
sentinel agent-investigate --llm ollama
$env:GROQ_API_KEY = "..."                       # llave gratis de console.groq.com
sentinel agent-eval --llm groq,ollama --n-cases 200 --record artifacts/agent-eval/answers.jsonl
sentinel mcp-serve --llm ollama                 # servidor MCP por stdio
```

### Pendientes de la fase 3
- Correr `agent-eval` con Ollama y con Groq sobre AMLworld HI-Small (o una muestra con
  `--nrows`) y pegar la tabla agente vs modelo en el README.
- Grabar respuestas reales (`--record`) para el modo replay de la demo pública (fase 4).
- Opcional: agente "data scientist" estilo SAGE y LLM-as-judge en Langfuse (fase 4).

## Fase 2: qué se hizo y decisiones
- Dataset: IBM AMLworld HI-Small (Kaggle `ealtman2019/ibm-transactions-for-anti-money-laundering-aml`).
  Se leen `*_Trans.csv` y `*_Patterns.txt`; cada transferencia de lavado queda etiquetada con su
  tipología, y se reporta recall por tipología.
- Split 60/20/20 por tiempo (igual que el paper de AMLworld); métrica principal: F1 de la clase
  minoritaria con umbral elegido en validación.
- Features de grafo (34) calculadas solo con transferencias anteriores; el mismo cálculo existe en
  batch, en memoria y en Redis, y un test verifica que dan lo mismo.
- GNN: PNA con reverse message passing y edge updates. Se escribió un muestreador de vecinos
  propio en torch para no depender de `pyg-lib`/`torch-sparse` (las ruedas compiladas fallan
  seguido en Kaggle y Windows). Se entrena en Kaggle GPU (notebook 04).
- Neo4j: carga por Bolt, CSV para `neo4j-admin` y muestra para AuraDB Free; consultas de ciclos,
  fan-in/out y caminos de dinero que serán herramientas del agente en la fase 3.
- Streaming: Redpanda (cliente `confluent-kafka`) + Redis; `stream-demo` corre todo en memoria
  sin Docker. Latencia actual ~20 ms por transferencia (casi todo es pandas por fila; optimizable).
- Probado en la nube con contenedores reales de Neo4j y Redpanda y un Redis local. CI nuevo:
  job `gnn` (torch CPU) y job `services` (Redis, Neo4j y Redpanda reales).

## Resultados reales en Kaggle (11 dic 2026, ya en el README)
- IEEE-CIS (test fuera de tiempo, gap 7 días, 88,581 filas, 3.48% fraude): LightGBM PR-AUC 0.560
  vs 0.160 logística; ROC-AUC 0.907; recall@1%FPR 0.485, @5%FPR 0.664; el umbral por costo
  atrapa 77.7% del fraude (81.4% del dinero) y baja el costo del fraude 67.7%.
- AMLworld HI-Small (5.08M transferencias): LightGBM F1 0.27 -> 0.71, PR-AUC 0.18 -> 0.70,
  precisión 0.30 -> 0.92 con features de grafo; recall sube en las 8 tipologías.
- GNN PNA: PR-AUC 0.726, recall@1%FPR 0.879, F1 0.697 (LightGBM+grafo: 0.701 / 0.814 / 0.709);
  más recall en las 8 tipologías, CYCLE 0.62 -> 0.87.
- BAF: Base PR-AUC 0.193, recall@5%FPR 0.550, igualdad predictiva por edad 0.33; sin edad
  0.189 / 0.549 / 0.43; Variant II PR-AUC 0.214, igualdad 0.15. Mayor drift: PSI velocity_4w 3.74,
  velocity_24h 1.89.
- TabPFN (notebook 02): pendiente. La primera corrida se quedó 31 min atorada. Causa probable:
  los pesos de TabPFN 2.5+ (default 3.5) piden aceptar la licencia en Prior Labs y en un entorno
  sin navegador la descarga espera. No es un token de Hugging Face sino `TABPFN_TOKEN`
  (ux.priorlabs.ai > License). El notebook ahora: silencia los PerformanceWarning, nunca abre
  navegador, lee el secreto `TABPFN_TOKEN` de Kaggle, hace una prueba de carga con timeout de
  5 min antes del feature engineering y, si no hay token, usa los pesos TabPFN-2 (licencia
  abierta).

## Cómo correrlo
- Rápido sin descargas: `sentinel synth` y `sentinel train --data-dir data/synthetic ...`.
- Fase 2 sin descargas: `sentinel aml-synth`, `sentinel aml-train`, `sentinel aml-explain`,
  `sentinel stream-demo` (comandos completos en el README).
- Stack en tiempo real: `docker compose up -d` (Neo4j, Redpanda, Redis) y luego
  `sentinel stream-produce`, `sentinel stream-score`, `sentinel neo4j-load`.
- Datos reales: notebooks de Kaggle en `notebooks/` (no hace falta GPU local). Kaggle cambió la
  ruta donde monta los datos, así que los notebooks buscan los archivos con `rglob` bajo
  `/kaggle/input` en vez de usar una ruta fija. BAF tiene su propio notebook (05).
- Los datos y artefactos nunca se suben al repo (`data/`, `artifacts/` en `.gitignore`).

## Pendientes
- Volver a correr el notebook 02 (TabPFN) con el secreto `TABPFN_TOKEN` en Kaggle y pegar la
  tabla LightGBM vs TabPFN en el README.
- Regenerar `docs/laundering-ring-synthetic.png` con un anillo real de AMLworld.
- Elegir licencia (MIT es lo usual en portafolio).
- Al terminar el proyecto: agregarlo a la página web personal de Amo.
