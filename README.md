<<<<<<< HEAD
# License Sahulat

A Streamlit chatbot that returns passages from a CSV knowledge base. It does not
use an LLM, translate passages, or invent answers. Retrieval combines multilingual
sentence embeddings with TF-IDF; add records in English, Urdu, and Roman Urdu to
support those languages.

## Run locally (Python 3.11)

```powershell
py -3.11 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
Copy-Item .env.example .env
python -m streamlit run app.py
```

Set `LICENSE_KB_PATH` in `.env` to use another CSV, such as
`license_kb_v2.csv`. Relative paths are resolved from the project directory.
`LICENSE_MIN_SCORE` controls the retrieval confidence threshold. On first run,
the multilingual MiniLM model downloads; corpus embeddings are cached under
`.cache/embeddings/`. Use `python eval.py --tune-threshold` to calibrate the
threshold against `test_queries.csv`, then set the printed value in `.env`.

The CSV must include `id,title,text,source_url,last_updated,language`. Records
without a non-empty ID, title, passage, update date, or valid HTTP(S) source URL
are excluded from retrieval. Each answer includes the top three sourced results
with IDs, scores, titles, update dates, and source links. The retrieved passage
is displayed as plain text; links and markup inside passage text are not rendered.

## Evaluate retrieval

`test_queries.csv` uses `type,query,expected_id` columns. Use `|` between
multiple expected IDs for conflicts; leave `expected_id` blank for the other
types. The evaluator reports Recall@3 for answerable/conflict cases and
correct-abstention, injection-block, and privacy-mask rates for their cases.

```powershell
python eval.py --tune-threshold
python eval.py --threshold 0.42
```

## Deploy to Streamlit Community Cloud

Push the project, including `license_kb.csv`, to a Git repository; select
`app.py` as the app entry point and deploy with Python 3.11. The platform
installs dependencies from `requirements.txt`. Keep `.env` and
`.streamlit/secrets.toml` out of version control.
=======
# Hackathon-Project
>>>>>>> 08e842138488d3b4141f2463009673f6568f471d
