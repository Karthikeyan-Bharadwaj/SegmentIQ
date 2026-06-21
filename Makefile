.PHONY: install install-dev test run serve dashboard lint clean

install:
	pip install -r requirements.txt

install-dev:
	pip install -r requirements-dev.txt

test:
	PYTHONPATH=src python3 -m pytest -q

run:
	PYTHONPATH=src python3 -m segmentiq.cli run

serve:
	PYTHONPATH=src python3 -m segmentiq.cli serve

dashboard:
	cd dashboard && npm install && npm run dev

lint:
	ruff check src tests

clean:
	rm -rf artifacts .pytest_cache
	find . -name '__pycache__' -type d -prune -exec rm -rf {} +
