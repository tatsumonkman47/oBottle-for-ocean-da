# SPDX-License-Identifier: Apache-2.0
#
install-linters: ## install the linters
	pip install ruff==0.6.9

lint:
	python3 ci/check_licenses.py
	python -m ruff format --check
	python -m ruff check

format:
	python3 ci/check_licenses.py --fix
	python -m ruff format

.PHONY: lint format install-linters
