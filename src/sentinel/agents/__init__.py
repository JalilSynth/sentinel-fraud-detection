"""Phase 3: LLM agents that investigate gray-zone alerts.

The fast models (LightGBM with graph features, the PNA GNN) score every transfer. Only the
alerts the model is unsure about reach this package, where a small LangGraph team takes over:

* **triage** decides whether a gray-zone alert deserves an investigation,
* the **investigator** calls tools (account profile, motif miner, graph neighbours, money paths,
  similar past cases) in a loop and builds a case file,
* the **report writer** drafts a SAR-style report whose every claim cites transfer ids,
* a **human analyst** approves any account block (LangGraph ``interrupt()``).

The same tools are published to any MCP client by :mod:`sentinel.agents.mcp_server`. LLMs are
provider-agnostic (Ollama, Groq, Gemini, OpenRouter, or a deterministic fake for tests), see
:mod:`sentinel.agents.llm`. Traces go to Langfuse when it is configured.
"""
