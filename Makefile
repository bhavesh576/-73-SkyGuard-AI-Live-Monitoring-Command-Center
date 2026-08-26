.PHONY: install pipeline dashboard test clean

install:
	python -m pip install -r requirements.txt

pipeline:
	python run_pipeline.py

dashboard:
	streamlit run app.py --server.address=0.0.0.0

test:
	pytest -q

clean:
	rm -f results/*.csv results/*.json results/*.html assets/*.png models/* edge/* data/*.csv data/*.parquet
