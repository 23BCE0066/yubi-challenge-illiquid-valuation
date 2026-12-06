.PHONY: run test docker-run

run:
	python3 -m pytest -q tests/ && python3 -m src.main

test:
	python3 -m pytest -v tests/

docker-run:
	docker build -t yubi-challenge-illiquid-valuation . && docker run --rm yubi-challenge-illiquid-valuation
