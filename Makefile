PYTHON := ./.venv/bin/python
PYTHONPATH := ./src
SAMPLE_PROGRAM := examples/sample.c
SAMPLE_GENERATED := examples/sample.generated.c
SAMPLE_OUTPUT := examples/sample.out
TRANSFORM_EXAMPLES := scripts/check_transform_examples.py

.PHONY: test sample sample-generated sample-output transform-examples-check transform-examples-refresh

test:
	$(PYTHON) -m pytest

sample: $(SAMPLE_GENERATED) $(SAMPLE_OUTPUT)
	cat $(SAMPLE_OUTPUT)

sample-generated: $(SAMPLE_GENERATED)

sample-output: $(SAMPLE_OUTPUT)

transform-examples-check:
	$(PYTHON) $(TRANSFORM_EXAMPLES) --mode check

transform-examples-refresh:
	$(PYTHON) $(TRANSFORM_EXAMPLES) --mode refresh

$(SAMPLE_GENERATED): $(SAMPLE_PROGRAM)
	PYTHONPATH=$(PYTHONPATH) $(PYTHON) -m rcc.cli $(SAMPLE_PROGRAM) -o $(SAMPLE_GENERATED)

$(SAMPLE_OUTPUT): $(SAMPLE_PROGRAM)
	PYTHONPATH=$(PYTHONPATH) $(PYTHON) -m rcc.cli $(SAMPLE_PROGRAM) -o $(SAMPLE_GENERATED) --compile-run > $(SAMPLE_OUTPUT)
