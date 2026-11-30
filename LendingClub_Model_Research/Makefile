.PHONY: install test run analysis app smoke clean
install:
	python -m pip install -r requirements.txt

test:
	pytest -q

run:
	python -m src.run_pipeline

analysis:
	python -m src.run_analysis

app:
	python runapp.py

smoke:
	python scripts/04_make_smoke_data.py --rows 40000 --out data/raw/smoke_test_synthetic.csv

clean:
	python -c "import shutil; [shutil.rmtree(p, ignore_errors=True) for p in ['data/interim','data/processed','reports/figures','reports/tables']]"
