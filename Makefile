.PHONY: install test smoke experiments figures all clean-results
install:
	pip install -e ".[dev]"
test:
	python -m pytest -q
smoke:
	python experiments/run.py --exp all --quick --workers 2
experiments:          ## full grid, ~1.5 h on 2 CPU cores
	python experiments/run.py --exp all --workers 2
figures:
	python experiments/analyze.py
all: test experiments figures
clean-results:
	rm -rf results/raw results/*.csv results/summary.md figures/*.png
