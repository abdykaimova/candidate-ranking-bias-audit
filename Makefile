.PHONY: all audit advanced test clean

all: audit advanced

audit:
	python src/audit.py

advanced:
	python src/advanced_analysis.py

test:
	python -m pytest tests -q

clean:
	rm -rf src/__pycache__ tests/__pycache__
