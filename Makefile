.PHONY: setup train test app lint
setup:
	python3 -m venv .venv && .venv/bin/pip install -r requirements-dev.txt && .venv/bin/playwright install chromium
train:
	.venv/bin/python -m src.train && .venv/bin/python -m src.explain
test:
	.venv/bin/python -m pytest -q
app:
	.venv/bin/streamlit run app/app.py
lint:
	.venv/bin/ruff check . && .venv/bin/ruff format --check .
