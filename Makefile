PY := .venv/bin/python
CONFIG ?= configs/pilot.yaml
SYSTEM ?= fc
REV := 98d7416c24c778c2fee6e6f3006e7a073259d48f
DATA := data/raw/longmemeval_s_cleaned.json

.PHONY: setup data subset test run

setup:
	python3 -m venv .venv
	$(PY) -m pip install -e ".[dev]"

data: $(DATA)
$(DATA):
	mkdir -p data/raw
	curl -L -o $@ https://huggingface.co/datasets/xiaowu0162/longmemeval-cleaned/resolve/$(REV)/longmemeval_s_cleaned.json

subset: $(DATA)
	$(PY) -m eval.select_subset --config configs/main.yaml --per-type 25 --pilot-per-type 5 --seed 42

test:
	$(PY) -m pytest -q

# make run SYSTEM=fc CONFIG=configs/pilot.yaml LIMIT=5
run: $(DATA)
	$(PY) -m eval.run --config $(CONFIG) --system $(SYSTEM) $(if $(LIMIT),--limit $(LIMIT))
