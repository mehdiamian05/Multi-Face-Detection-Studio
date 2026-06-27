.PHONY: run test download-model

run:
	python -m streamlit run app.py

test:
	PYTHONPATH=src python -m unittest discover -s tests -v

download-model:
	python scripts/download_model.py
