PYTHON ?= .venv/bin/python

.PHONY: label label-review

# Interactive (needs a display); keep out of CI and out of any aggregate target.
label:
	$(PYTHON) tools/label.py --images dataset/images --out dataset/ground_truth.json $(ARGS)

# Revisit labeled images; narrow with e.g. `make label-review ARGS="--only k11nb8"`.
label-review:
	$(PYTHON) tools/label.py --images dataset/images --out dataset/ground_truth.json --review $(ARGS)
