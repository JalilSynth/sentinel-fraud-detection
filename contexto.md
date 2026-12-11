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
| 2. Grafos y streaming | AMLworld, features de grafo sin fuga, LightGBM con/sin grafo, GNN PNA (PyG), minero de motivos + HTML, Neo4j, Redpanda + Redis, docker-compose | Mergeado (PR #6, 11 dic 2026); números reales en el README |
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
- Crear el tag `v1.0` sobre `a1f6f4d` (GitHub > Releases > Draft a new release) y, si se
  quiere, borrar la rama `v1-legacy` después.
- Volver a correr el notebook 02 (TabPFN) con el secreto `TABPFN_TOKEN` en Kaggle y pegar la
  tabla LightGBM vs TabPFN en el README.
- Regenerar `docs/laundering-ring-synthetic.png` con un anillo real de AMLworld.
- Fase 3 (agentes): usar `GraphQueries` y `explain_account` como herramientas del investigador.
- Elegir licencia (MIT es lo usual en portafolio).
- Al terminar el proyecto: agregarlo a la página web personal de Amo.
