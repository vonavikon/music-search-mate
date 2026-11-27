# music-search-bot test pipeline
# Gate 1: make test — полный pytest-набор tests/ (идёт минуты, таймаут 30 с на
#   тест, нужен pytest-timeout); внешние сервисы подменены моками (tests/conftest.py)
# Gate 2: make smoke / make smoke-fast — tests/smoke_runner.py: живые поисковые
#   сценарии через bothub и yt-dlp, нужны ключи в .env и сеть;
#   smoke-fast — то же без LLM-судьи (--no-judge)

.PHONY: test smoke smoke-fast check

test:
	python -m pytest tests/ -v --tb=short --timeout=30

smoke:
	@PYTHONUTF8=1 python tests/smoke_runner.py

smoke-fast:
	@PYTHONUTF8=1 python tests/smoke_runner.py --no-judge

check: test smoke-fast
	@echo "=== Full gate complete ==="
