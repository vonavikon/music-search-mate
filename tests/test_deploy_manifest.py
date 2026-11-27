"""Что уезжает на сервер бота при деплое (волна 45).

Список файлов собирается из git ls-files минус EXCLUDE-регулярка. Она записана
трижды: scripts/deploy.sh и workflow deploy-prod / deploy-dev. До 27.11.2026
якорь стоял вне группы, каталоги не исключались, и на прод уезжали tests/,
backups/ и .github/, а регулярку никто не проверял. Здесь она применяется к
настоящему списку файлов репозитория. В выкладке без файлов деплоя (публичное
зеркало) и вне git-репозитория тест пропускается."""
import re
import subprocess
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
SH = ROOT / "scripts" / "deploy.sh"
PROD = ROOT / ".github" / "workflows" / "deploy-prod.yml"
DEV = ROOT / ".github" / "workflows" / "deploy-dev.yml"
_LINE = re.compile(r"^\s*EXCLUDE='(.+)'\s*$", re.M)


def _in_git_checkout():
    return subprocess.run(["git", "rev-parse", "--is-inside-work-tree"], cwd=ROOT,
                          capture_output=True).returncode == 0


# Публичное зеркало бота без файлов деплоя и выкладка вне git: нечего проверять
pytestmark = pytest.mark.skipif(
    not (all(p.exists() for p in (SH, PROD, DEV)) and _in_git_checkout()),
    reason="deploy files or git checkout are not in this tree")


def _shipped():
    m = _LINE.search(SH.read_text(encoding="utf-8"))
    assert m, "EXCLUDE line not found in scripts/deploy.sh"
    rx = re.compile(m.group(1))
    out = subprocess.run(["git", "ls-files"], cwd=ROOT, capture_output=True, text=True,
                         check=True).stdout
    return [p for p in out.splitlines() if p and not rx.search(p)]


def test_three_lists_match():
    sh = _LINE.search(SH.read_text(encoding="utf-8")).group(1)
    prod = _LINE.search(PROD.read_text(encoding="utf-8")).group(1)
    dev = _LINE.search(DEV.read_text(encoding="utf-8")).group(1)
    # оба workflow сверх списка скрипта не вывозят compose стенда
    assert prod == dev == sh[:-1] + "|docker-compose\\.yml$)"


def test_no_test_docs_or_acceptance_files_ship():
    shipped = _shipped()
    assert not {p.split("/", 1)[0] for p in shipped} & {"tests", "backups", ".github", "docs", "acceptance"}
    assert not any(p.endswith("test_smoke.py") for p in shipped)


def test_runtime_files_ship():
    shipped = set(_shipped())
    for p in ("bot/main.py", "config.py", "requirements.txt", "Dockerfile",
              "docker-compose.yml", "services/llm_search.py", "assets/start.png"):
        assert p in shipped, p


def test_no_env_files_ship():
    for p in _shipped():
        name = p.rsplit("/", 1)[-1]
        if name.endswith(".example"):
            continue
        assert not (name.startswith(".env") or name.endswith(".env")), p
