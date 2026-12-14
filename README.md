# BizInsight
Upload a CSV from any line of work (cafe, clinic, coaching centre, freelancing...) and get totals, trends, a data-health check and plain-English advice.

## Run it on your computer
1. `pip install -r requirements.txt`
2. Copy `.env.example` to `.env` and paste your API key
3. `python app.py` then open http://localhost:5000

## Deploy on Render
- Build command: `pip install -r requirements.txt`
- Start command: `gunicorn app:app`
- Environment variables: `LLM_API_KEY`, `LLM_BASE_URL`, `LLM_MODEL`

## How it works
Pandas calculates every number exactly. The AI only writes the advice. If the AI is unreachable, built-in advice is shown instead.

Built by Suhana Padiyar.
