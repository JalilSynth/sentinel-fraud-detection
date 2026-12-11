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
| 1. Núcleo tabular | Features de velocidad sin fuga, split temporal, LightGBM vs baseline, umbral por costo, SHAP, fairness/drift con BAF, API FastAPI, tests y CI | En PR (dic 2026) |
| 2. Grafos y streaming | AMLworld + GNN (PyG), Redpanda + Redis | Pendiente |
| 3. Agentes | LangGraph investigador, servidor MCP, LLM local/gratuito | Pendiente |
| 4. Demo y MLOps | Dashboard público, monitoreo, evaluación de agentes | Pendiente |

## Bugs de la v1 corregidos en la fase 1
- El `StandardScaler` se ajustaba con todo el dataset antes del split (fuga de información).
- La app ponía en cero 25 de las 28 variables, así que las predicciones no reflejaban el modelo.
- Split aleatorio (sobreestima el rendimiento en fraude), SMOTE, umbral fijo de 0.5, sin tests.

## Cómo correrlo
- Rápido sin descargas: `sentinel synth` y `sentinel train --data-dir data/synthetic ...`.
- Datos reales: notebooks de Kaggle en `notebooks/` (no hace falta GPU local).
- Los datos y artefactos nunca se suben al repo (`data/`, `artifacts/` en `.gitignore`).

## Pendientes
- Crear el tag `v1.0` sobre `a1f6f4d` (GitHub > Releases > Draft a new release) y, si se
  quiere, borrar la rama `v1-legacy` después.
- Primera corrida completa en Kaggle con IEEE-CIS y BAF; pegar los números reales en el README.
- Elegir licencia (MIT es lo usual en portafolio).
- Al terminar el proyecto: agregarlo a la página web personal de Amo.
