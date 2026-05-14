.PHONY: setup db-up db-down migrate ingest dev dev-backend dev-frontend test lint format evals clean

PY := uv run
BACKEND := backend
FRONTEND := frontend

setup:
	@command -v uv >/dev/null 2>&1 || { echo "uv not found. Install: https://docs.astral.sh/uv/"; exit 1; }
	docker compose up -d
	cd $(BACKEND) && uv sync
	cd $(FRONTEND) && npm install
	@echo ""
	@echo "Waiting for postgres to be ready..."
	@until docker compose exec -T postgres pg_isready -U rag -d rag >/dev/null 2>&1; do sleep 1; done
	cd $(BACKEND) && $(PY) alembic upgrade head
	@echo ""
	@echo "Setup complete. Next: make ingest, then make dev."

db-up:
	docker compose up -d

db-down:
	docker compose down

migrate:
	cd $(BACKEND) && $(PY) alembic upgrade head

ingest:
	cd $(BACKEND) && $(PY) -m rag.ingestion.indexer

dev:
	@echo "Starting backend and frontend in parallel..."
	@trap 'kill 0' INT; \
		( cd $(BACKEND) && $(PY) uvicorn rag.main:app --reload --port 8000 ) & \
		( cd $(FRONTEND) && npm run dev ) & \
		wait

dev-backend:
	cd $(BACKEND) && $(PY) uvicorn rag.main:app --reload --port 8000

dev-frontend:
	cd $(FRONTEND) && npm run dev

test:
	cd $(BACKEND) && $(PY) pytest

lint:
	cd $(BACKEND) && $(PY) ruff check src tests

format:
	cd $(BACKEND) && $(PY) ruff format src tests

evals:
	cd $(BACKEND) && $(PY) -m evals.run_evals

clean:
	docker compose down -v
	rm -rf backend/.venv backend/__pycache__ backend/.pytest_cache
	rm -rf frontend/node_modules frontend/.next
