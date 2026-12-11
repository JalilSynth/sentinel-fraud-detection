# Contexto del proyecto: Sentinel 2.0

Archivo vivo con el contexto del proyecto para quien retome el trabajo (Amo o un asistente).
Actualizar al cerrar cada fase o cuando cambie una decisión.

## Objetivo
Reconstruir Sentinel-X (detector de fraude de 2025/2026) como un proyecto de portafolio de
"data scientist agéntico" para 2027: detección tabular rigurosa, luego grafos y streaming, luego
agentes LLM que investigan casos. Todo lo visible para el público va en inglés.

## Decisiones vigentes
- Se reescribe este mismo repo. La v1 queda en la rama `v1-legacy` (commit `a1f6f4d`).
  Falta crear el tag `v1.0` desde GitHub (ver "Pendientes").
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
| 2. Grafos y streaming | AMLworld, features de grafo sin fuga, LightGBM con/sin grafo, GNN PNA (PyG), minero de motivos + HTML, Neo4j, Redpanda + Redis, docker-compose | En PR (dic 2026) |
| 3. Agentes | LangGraph investigador, servidor MCP, LLM local/gratuito | Pendiente |
| 4. Demo y MLOps | Dashboard público, monitoreo, evaluación de agentes | Pendiente |

## Bugs de la v1 corregidos en la fase 1
- El `StandardScaler` se ajustaba con todo el dataset antes del split (fuga de información).
- La app ponía en cero 25 de las 28 variables, así que las predicciones no reflejaban el modelo.
- Split aleatorio (sobreestima el rendimiento en fraude), SMOTE, umbral fijo de 0.5, sin tests.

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
- Crear el tag `v1.0` sobre `a1f6f4d` (GitHub > Releases > Draft a new release) y, si se
  quiere, borrar la rama `v1-legacy` después.
- Primera corrida completa en Kaggle con IEEE-CIS y BAF; pegar los números reales en el README.
- Correr los notebooks 03 (CPU) y 04 (GPU) con AMLworld HI-Small y pegar la tabla
  LightGBM vs GNN en el README; regenerar `docs/laundering-ring-synthetic.png` con un anillo real.
- Fase 3 (agentes): usar `GraphQueries` y `explain_account` como herramientas del investigador.
- Elegir licencia (MIT es lo usual en portafolio).
- Al terminar el proyecto: agregarlo a la página web personal de Amo.
