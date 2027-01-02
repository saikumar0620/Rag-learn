.PHONY: ui api run test

ui:
	.venv/bin/streamlit run frontend/app.py

api:
	.venv/bin/uvicorn backend.main:app --reload --port 8000

run:
	@trap 'kill 0' EXIT; \
	.venv/bin/uvicorn backend.main:app --reload --port 8000 & \
	BACKEND_URL=http://127.0.0.1:8000 .venv/bin/streamlit run frontend/app.py

test:
	.venv/bin/python -m unittest discover -s tests -v
