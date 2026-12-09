PY := .venv/bin/python
CONFIG ?= configs/pilot.yaml
SYSTEM ?= fc
REV := 98d7416c24c778c2fee6e6f3006e7a073259d48f
SHA256 := d6f21ea9d60a0d56f34a05b609c79c88a451d2ae03597821ea3d5a9678c3a442
DATA := data/raw/longmemeval_s_cleaned.json

.PHONY: setup data subset test run judge report eval spend audit-export audit-score figure

setup:
	python3 -m venv .venv
	$(PY) -m pip install -e ".[dev]"
	$(PY) -m spacy download en_core_web_sm

data: $(DATA)
$(DATA):
	mkdir -p data/raw
	curl -fL -o $@.tmp https://huggingface.co/datasets/xiaowu0162/longmemeval-cleaned/resolve/$(REV)/longmemeval_s_cleaned.json
	echo "$(SHA256)  $@.tmp" | shasum -a 256 -c -
	mv $@.tmp $@

subset: $(DATA)
	$(PY) -m eval.select_subset --config configs/main.yaml --per-type 25 --pilot-per-type 5 --seed 42

test:
	$(PY) -m pytest -q

# make run SYSTEM=fc CONFIG=configs/pilot.yaml LIMIT=5
run: $(DATA)
	$(PY) -m eval.run --config $(CONFIG) --system $(SYSTEM) $(if $(LIMIT),--limit $(LIMIT)) $(if $(PER_TYPE),--per-type $(PER_TYPE))

judge:
	$(PY) -m eval.judge --config $(CONFIG)

# Rebuild every table from committed raw outputs. No API calls.
report:
	$(PY) -m eval.report --config $(CONFIG)

# Full pipeline: every system -> judge -> report. Reruns are free thanks to the LLM cache.
SYSTEMS ?= fc rag ours
eval: $(DATA)
	for s in $(SYSTEMS); do $(PY) -m eval.run --config $(CONFIG) --system $$s || exit 1; done
	$(MAKE) judge report CONFIG=$(CONFIG)

# Total Anthropic spend so far (summed over the LLM cache), vs the budget_usd cap in configs/main.yaml.
spend:
	@$(PY) -m memory.llm spend --config configs/main.yaml

# Hand-check the judge (no API calls): export a blind 50-row sheet, fill in y/n, then score agreement.
audit-export:
	$(PY) -m eval.judge_audit export --config configs/main.yaml
audit-score:
	$(PY) -m eval.judge_audit score --config configs/main.yaml

# The README chart, from the main-v2 metrics (no plotting dependency).
figure:
	$(PY) scripts/plot_frontier.py results/main-v2/metrics.json docs/frontier.svg
