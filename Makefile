PYTHON ?= .venv/bin/python
.PHONY: setup test lint download validate pipeline check
setup:
	python3.12 scripts/setup_environment.py --cpu
test:
	$(PYTHON) -m pytest -q
lint:
	.venv/bin/ruff check src scripts tests app
check: test lint
	$(PYTHON) scripts/setup_environment.py --check
download:
	$(PYTHON) scripts/download_datasets.py --all
validate:
	$(PYTHON) scripts/validate_datasets.py
pipeline: validate
	$(PYTHON) scripts/prepare_splits.py
	$(PYTHON) scripts/preprocess_audio.py
	$(PYTHON) scripts/extract_features.py

.PHONY: setup-app prepare-data train-detector train-frozen train-finetune evaluate serve compare
setup-app:
	uv pip install --python $(PYTHON) -r requirements-app.txt
	uv pip install --python $(PYTHON) --no-deps -e .
prepare-data:
	$(PYTHON) -m infant_cry.data.manifest
train-detector:
	$(PYTHON) -m infant_cry.train --config configs/experiments/cry_detection.yaml
train-frozen:
	$(PYTHON) -m infant_cry.train --config configs/experiments/ast_frozen.yaml --set model.checkpoint=models/pretrained/ast
train-finetune:
	$(PYTHON) -m infant_cry.train --config configs/experiments/ast_partial_finetune.yaml --set model.checkpoint=models/pretrained/ast
evaluate:
	$(PYTHON) -m infant_cry.evaluate --checkpoint $(CHECKPOINT) --split-manifest $(SPLIT_MANIFEST)
serve:
	$(PYTHON) -m uvicorn app.main:app --host 127.0.0.1 --port 8000 --ws-max-size 262144 --ws-max-queue 8
compare:
	$(PYTHON) scripts/compare_experiments.py

.PHONY: research-report
research-report:
	$(PYTHON) scripts/report_data_centric_research.py

.PHONY: serve-lan
# Serve on the local network for phones; other devices need the monitor token (printed below).
serve-lan:
	PYTHONPATH=.:src $(PYTHON) scripts/monitor_url.py 8000
	$(PYTHON) -m uvicorn app.main:app --host 0.0.0.0 --port 8000 --ws-max-size 262144 --ws-max-queue 8

.PHONY: download-pretrained download-babycry
download-pretrained:
	PYTHONPATH=src $(PYTHON) scripts/download_pretrained.py --model ast
# ~81 GB from Zenodo; resumable (repeat until complete), verified against the official MD5.
download-babycry:
	PYTHONPATH=src $(PYTHON) scripts/download_babycry.py --seconds 3600
