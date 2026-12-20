.DEFAULT_GOAL := help

OUTPUT ?=
RELEASE_PLAN ?= build/release-plan.json
RELEASE_DIR ?= build/release-candidate

.PHONY: help lint test review review-release test-model-free model-check paper workshop submission release-preview release-results release-plan release-build release-verify release-check

help:
	@printf '%s\n' \
	  'Repository review commands:' \
	  '  make review      Run lint checks and every maintained test (includes local model artifacts)' \
	  '  make review-release  Run lint and maintained tests without excluded model artifacts' \
	  '  make model-check     Check the original local model artifacts explicitly' \
	  '  make lint        Run static checks over maintained source' \
	  '  make test        Run every maintained test suite' \
	  '  make paper       Build the canonical anonymous ICLR PDF\n  make workshop    Build the anonymous NeurIPS SocialAgent workshop PDF' \
	  '  make submission  Build the ICLR source archive (OUTPUT=path.zip optional)' \
	  '  make release-plan    Audit and pin the local release selection' \
	  '  make release-preview Prepare the Hugging Face updating preview (once)' \
	  '  make release-results Collect supporting inputs and generate the public results index' \
	  '  make release-build   Export the pinned code/data candidate' \
	  '  make release-verify  Verify exported membership and checksums' \
	  '  make release-check   Run release-tool regression tests'

lint:
	./scripts/lint_active.sh

test:
	./scripts/test_active.sh

review: lint test

review-release: lint test-model-free

test-model-free:
	SOCIAL_SIM_MODEL_FREE=1 ./scripts/test_active.sh

model-check:
	python -m pytest -q -m model_artifacts exp3_training_transfer/mechanism_family/tests

paper:
	cd paper && latexmk -pdf -interaction=nonstopmode -halt-on-error main.tex

workshop:
	cd paper/socialagent2026 && latexmk -pdf -interaction=nonstopmode -halt-on-error main.tex
	cp paper/socialagent2026/main.pdf paper/socialagent2026/forecasting-42.pdf

submission:
	cd paper && ./make_submission_zip.sh $(OUTPUT)

release-plan:
	python release/manage.py plan --out $(RELEASE_PLAN)

release-preview:
	python release/prepare_hf.py

release-results:
	python release/collect_supporting_data.py
	python release/prepare_results.py --out release/derived/results-browser

release-build:
	python release/manage.py build --plan $(RELEASE_PLAN) --out $(RELEASE_DIR)

release-verify:
	python release/manage.py verify $(RELEASE_DIR)

release-check:
	python -m pytest -q release/tests
