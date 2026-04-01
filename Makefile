PYTHONPATH=src

install:
	pip install -r requirements.txt

seed:
	PYTHONPATH=$(PYTHONPATH) python scripts/seed_sample_runs.py --db-path artifacts/eval_runs.db

api:
	PYTHONPATH=$(PYTHONPATH) python scripts/run_api.py --db-path artifacts/eval_runs.db

dashboard:
	PYTHONPATH=$(PYTHONPATH) streamlit run dashboard/app.py -- --db-path artifacts/eval_runs.db

test:
	PYTHONPATH=$(PYTHONPATH) pytest -q
