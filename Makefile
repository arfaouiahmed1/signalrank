# Steps must run in order, and latency timings need an otherwise idle machine, even under make -j.
.NOTPARALLEL:

.PHONY: example jobs serve test lint docker-up docker-down clean bench-env beir latency cvjob readme check reproduce


PY := .venv/bin/python

jobs:
	$(PY) scripts/fetch_jobs.py

serve:
	PYTHONPATH=backend:. $(PY) -m uvicorn app.main:app --app-dir backend --port 8000

test:
	PYTHONPATH=backend:. $(PY) -m pytest backend/tests -q

lint:
	ruff check backend/ bench/ scripts/

docker-up:
	docker compose -f infra/docker-compose.yml up --build

docker-down:
	docker compose -f infra/docker-compose.yml down

clean:
	rm -rf .cache/bench __pycache__

# --- Reproducible benchmark (see bench/) ---
export HF_HOME ?= $(CURDIR)/.cache/hf

bench-env:
	uv venv --python 3.12 .venv
	uv pip install --python $(PY) -r bench/requirements.txt

beir:
	PYTHONPATH=backend:. $(PY) -m bench.run --dataset scifact
	PYTHONPATH=backend:. $(PY) -m bench.run --dataset nfcorpus

latency:
	DEVICE=cpu PYTHONPATH=backend:. $(PY) -m bench.latency --dataset scifact
	@if $(PY) -c "import torch,sys; sys.exit(not torch.cuda.is_available())"; then \
		DEVICE=cuda PYTHONPATH=backend:. $(PY) -m bench.latency --dataset scifact; fi

cvjob:
	DEVICE=cpu PYTHONPATH=backend:. $(PY) -m bench.cvjob

readme:
	python3 scripts/make_readme.py

check:
	python3 scripts/check_artifacts.py
	python3 scripts/make_readme.py --check

reproduce: bench-env beir latency cvjob readme check

# Saved run of the example CV, shown by the web app when it has no API (VITE_DEMO=1).
example:
	PYTHONPATH=backend:. $(PY) scripts/make_example.py
