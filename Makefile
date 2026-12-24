# One command to reproduce everything: `make reproduce`.
# Datasets, caches and training runs go under $NOISE_KIND_DATA (default data/raw, git-ignored).
# A 31 GB download, about 100 GB of disk at the peak of unpacking, and about two hours on an Apple M5 Pro.

PY := uv run python
RUNS := $(or $(NOISE_KIND_RUNS),$(or $(NOISE_KIND_DATA),data/raw)/runs)
SEEDS := 0 1 2

.PHONY: reproduce setup data manifests features leakage train ablations export evaluate baselines reference robustness report web test check clean-results

reproduce: setup data manifests features leakage train export evaluate baselines robustness ablations report test

setup:
	uv sync --all-groups
	npm ci

data:
	$(PY) data/download.py

manifests:
	$(PY) data/build_manifests.py

features:
	$(PY) data/extract_features.py

# Finds near-duplicate clips across the fit/test boundary. If it adds any to
# data/near_duplicates.csv, the manifests are rebuilt so they leave the fit split.
leakage:
	$(PY) data/leakage.py
	$(PY) data/build_manifests.py
	$(PY) data/leakage.py

train:
	for s in $(SEEDS); do $(PY) train/train.py --seed $$s --name main || exit 1; done

# Seed 0 is the released model. That was decided before any seed was trained.
export:
	$(PY) export/export_onnx.py --checkpoint $(RUNS)/main/seed0/model.pt
	$(PY) eval/evaluate.py --model packages/noise-kind/model/noise-kind.int8.onnx --tag int8
	$(PY) eval/evaluate.py --model packages/noise-kind/model/noise-kind.fp32.onnx --tag fp32
	$(PY) export/write_meta.py
	$(PY) web/make_clips.py
	$(PY) export/write_meta.py

evaluate:
	for s in $(SEEDS); do $(PY) eval/evaluate.py --model $(RUNS)/main/seed$$s/model.pt --tag seed$$s --no-bootstrap || exit 1; done

baselines:
	$(PY) eval/baselines.py

# The pretrained reference. Downloads a 330 MB model and takes about 40 minutes.
reference:
	uv run --group reference python eval/reference_ast.py

robustness:
	$(PY) eval/robustness.py

# What each choice bought: no augmentation, no auxiliary labels, and training on all licences.
ablations:
	$(PY) train/train.py --seed 0 --name no-augment --no-augment
	$(PY) train/train.py --seed 0 --name no-aux --aux 0
	$(PY) train/train.py --seed 0 --name all-licences --licences all
	for n in no-augment no-aux all-licences; do $(PY) eval/evaluate.py --model $(RUNS)/$$n/seed0/model.pt --tag ablation-$$n --no-bootstrap || exit 1; done
	rm -f $(RUNS)/all-licences/seed0/model.pt

report:
	$(PY) eval/error_analysis.py
	$(PY) eval/report.py

web:
	npm run build

test:
	uv run pytest -q
	npm run check
	npm run e2e

check:
	uv run ruff check .
	uv run pytest -q
	npm run check
