PYTHON ?= .venv/bin/python
# Where run folders live; one setting for every target and Python entry point (e.g. `make eval RESULTS=/tmp/runs`).
RESULTS ?= results
export SCREEN_REPLACEMENT_RESULTS := $(RESULTS)

.PHONY: setup lint test detect score record index site serve publish eval run label label-review

# Idempotent: creates .venv if missing, installs pinned requirements and this package, installs the git hooks.
setup:
	python3 -m venv .venv
	$(PYTHON) -m pip install -r requirements.txt
	$(PYTHON) -m pip install -e . --no-deps
	@if command -v pre-commit >/dev/null; then pre-commit install; else echo "pre-commit not found; skipping git hooks"; fi

lint:
	$(PYTHON) -m ruff check .

# Lint, then check that the dataset is well formed.
test: lint
	$(PYTHON) -m pytest

# Writes $(RESULTS)/<run_id>/predictions.json. Needs yolov8l.pt and GEMINI_API_KEY unless ARGS has --mock.
# Narrow with e.g. `make detect ARGS="--only aalo"`.
detect:
	$(PYTHON) -m screen_replacement.detection.detect --images dataset/images $(ARGS)

# The product path: detect each TV screen and replace it with assets/replacement.jpg.
# Needs yolov8l.pt, GEMINI_API_KEY and assets/replacement.jpg. Defaults: `make run INPUT=dataset/images OUTPUT=out/replaced`.
# Narrow with ARGS, e.g. `make run ARGS="--only aalo --mock"`.
INPUT ?= dataset/images
OUTPUT ?= out/replaced
run:
	$(PYTHON) -m screen_replacement.run --input_dir $(INPUT) --output_dir $(OUTPUT) $(ARGS)

# Scores a predictions file against dataset/ground_truth.json:
# `make score PREDICTIONS=results/<run_id>/predictions.json [ARGS="--only aalo"]`
score:
	$(PYTHON) -m screen_replacement.scoring.score --predictions $(PREDICTIONS) $(ARGS)

# Joins a run's predictions, score and token log into $(RESULTS)/$(RUN)/record.json: `make record RUN=<folder>`.
record:
	$(PYTHON) -m screen_replacement.reporting.record --run-dir $(RESULTS)/$(RUN)

# Rebuilds $(RESULTS)/index.json from every run folder under $(RESULTS).
index:
	$(PYTHON) -m screen_replacement.reporting.index --root $(RESULTS)

# Builds the HTML pages (runs page and a page per run, with the kept images) under $(RESULTS).
site:
	$(PYTHON) -m screen_replacement.reporting.site --root $(RESULTS)

# Serves $(RESULTS) at http://localhost:$(PORT)/ (stop with Ctrl-C). Run `make site` first.
PORT ?= 8000
serve:
	$(PYTHON) -m http.server $(PORT) --directory $(RESULTS)

# Copies a run folder to a destination (directory or file:// URL) and rebuilds that destination's index and pages:
# `make publish RUN=<folder> TO=/tmp/site`.
publish:
	$(PYTHON) -m screen_replacement.reporting.publish --run-dir $(RESULTS)/$(RUN) --to $(TO)

# Detect, score and record one run, then rebuild the index and pages. ARGS go to both detect and score, so use only
# options both accept, such as --only.
eval:
	run=$(RESULTS)/$$(date -u +%Y%m%dT%H%M%S); \
	$(PYTHON) -m screen_replacement.detection.detect --images dataset/images --out $$run/predictions.json $(ARGS) && \
	$(PYTHON) -m screen_replacement.scoring.score --predictions $$run/predictions.json $(ARGS) && \
	$(PYTHON) -m screen_replacement.reporting.record --run-dir $$run && \
	$(PYTHON) -m screen_replacement.reporting.site --root $(RESULTS)

# Interactive (needs a display); keep out of CI and out of any aggregate target.
label:
	$(PYTHON) tools/label.py --images dataset/images --out dataset/ground_truth.json $(ARGS)

# Revisit labeled images; narrow with e.g. `make label-review ARGS="--only k11nb8"`.
label-review:
	$(PYTHON) tools/label.py --images dataset/images --out dataset/ground_truth.json --review $(ARGS)
