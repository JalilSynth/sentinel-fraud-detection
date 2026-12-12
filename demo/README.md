# Replay answers for the public demo

Put `answers.jsonl` here to let the Streamlit demo show real LLM answers without any API key
("Replay recorded LLM answers" in the sidebar). Record it with a free model:

```bash
sentinel agent-eval --data artifacts/demo/data/DEMO_Trans.csv --artifacts artifacts/demo/model \
    --llm groq,gemini --n-cases 60 --record demo/answers.jsonl
```

Use the same data and model the app uses (`artifacts/demo/`, created on first start of
`streamlit run streamlit_app.py`) so the prompts match. Prompts that were not recorded fall
back to the offline rules model.
