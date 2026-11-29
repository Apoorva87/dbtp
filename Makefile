# SPDX-License-Identifier: MIT
PYTHON ?= python3.11
.PHONY: check privacy

check: privacy
	PYTHONPATH=framework $(PYTHON) -B -S -m unittest discover -s framework/tests
	$(PYTHON) -B -S -m unittest discover -s bootstrap -p 'test_*.py'
	framework/bin/dbtp --help >/dev/null

privacy:
	$(PYTHON) -B bootstrap/check_export.py .
