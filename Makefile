.PHONY: install test smoke experiments figures reproduce all clean-results
install:
	pip install -e ".[dev]"
test:
	python -m pytest -q
smoke:
	python experiments/run.py --exp all --quick --workers 2
experiments:          ## full grid, a few hours on 2 CPU cores (E7 needs the logits saved by E1 and E4)
	python experiments/run.py --exp all --workers 2
	python experiments/tuning.py
	python experiments/calibrators.py --src e1
	python experiments/calibrators.py --src e4
	python experiments/cagcn_sensitivity.py
figures:
	python experiments/analyze.py
reproduce:
	bash experiments/reproduce_all.sh
all: test experiments figures
clean-results:
	rm -rf results/raw results/*.csv results/summary.md figures/*.png figures/*.svg
