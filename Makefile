# music-search-bot test pipeline
# Gate 1: make test: the full pytest suite in tests/ (takes minutes, 30 s timeout per
#   test, needs pytest-timeout); external services are mocked (tests/conftest.py)
# Gate 2: make smoke / make smoke-fast: tests/smoke_runner.py runs live search
#   scenarios through bothub and yt-dlp; needs keys in .env and network access
#   smoke-fast: the same without the LLM judge (--no-judge)

.PHONY: test smoke smoke-fast check

test:
	python -m pytest tests/ -v --tb=short --timeout=30

smoke:
	@PYTHONUTF8=1 python tests/smoke_runner.py

smoke-fast:
	@PYTHONUTF8=1 python tests/smoke_runner.py --no-judge

check: test smoke-fast
	@echo "=== Full gate complete ==="
