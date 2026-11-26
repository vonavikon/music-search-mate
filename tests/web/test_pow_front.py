"""Тесты фронтового PoW-шва волны 53-3 (web/static/app.js).

Контракт: 429 тесного лимита на /api/search несёт JSON-поле pow
{salt, bits}. Фронт (fetch-фолбэк в requestSearch, единственный путь,
где тело 429 читается; SSE через EventSource тело не читает и не
трогается) молча решает sha256(salt + ':' + nonce) с bits ведущими
нулевыми битами (msmSolvePow, crypto.subtle, бюджет 2500 мс, yield
каждые ~5000 попыток) и повторяет запрос ровно один раз с заголовком
X-Msm-Pow: '<salt>:<nonce>'; guard по powValue не даёт второго ретрая,
провал решения или повторный 429 идут в штатную обработку rate.

Проверки строчные по исходнику (паттерн test_front_layout.py). Юнит
самой проверки бит: чистая msmPowOk(hex, bits) исполняется в node (если
он есть в PATH) на известных векторах из hashlib; дубль той же логики
на Python гоняется всегда и сверяется с эталоном по битовой строке.
Внешних URL и скриптов фронт не подхватывает (CSP 'self').
"""
import hashlib
import json
import re
import shutil
import subprocess
from pathlib import Path

import pytest

_SRC = Path(__file__).resolve().parents[2] / "web" / "static" / "app.js"


def _src():
    return _SRC.read_text(encoding="utf-8")


def _pow_region():
    """Кусок исходника между началом msmPowOk и следующим хелпером."""
    src = _src()
    start = src.index("const msmPowOk")
    end = src.index("const stripArtistPrefix")
    assert start < end
    return src[start:end]


def _leading_zero_bits(hex_str):
    """Эталон: позиция первого единичного бита битовой строки hex."""
    n = 0
    for ch in hex_str:
        v = int(ch, 16)
        for shift in (3, 2, 1, 0):
            if (v >> shift) & 1:
                return n
            n += 1
    return n


def _pow_ok_py(hex_str, bits):
    """Дубль логики msmPowOk на Python (та же прогулка по nibble и маска)."""
    need = int(bits)
    if need <= 0:
        return True
    s = str(hex_str or "")
    i = 0
    while i < len(s) and need > 0:
        try:
            v = int(s[i], 16)
        except ValueError:
            return False
        if need >= 4:
            if v != 0:
                return False
            need -= 4
        else:
            return (v & (15 << (4 - need))) == 0
        i += 1
    return need <= 0


def _cases():
    """Векторы (hex, bits, ожидание): реальные sha256 и синтетика."""
    hexes = []
    for msg in ("salt:0", "abcdef0123456789:1337", "ff:42"):
        hexes.append(hashlib.sha256(msg.encode()).hexdigest())
    hexes += ["0" * 64, "f" * 64, "8", "4", "2", "1", "7", "000f", ""]
    out = []
    for h in hexes:
        lz = _leading_zero_bits(h)
        for b in list(range(0, 28)) + [lz, lz + 1, 63, 64, 255, 256, 257, 1000]:
            out.append((h, b, b <= lz))
    for bad in ("00zz", "0x1", "gg", " ", "00.0"):
        lz = _leading_zero_bits(re.match(r"[0-9a-fA-F]*", bad).group(0))
        for b in (0, 1, 4, 8, 17):
            out.append((bad, b, b <= lz))
    return out


# ---------- строчные проверки: решатель и его бюджет ----------

def test_pow_helpers_present():
    """msmPowOk и msmSolvePow объявлены рядом с хелперами, без UI-вызовов."""
    region = _pow_region()
    assert "const msmPowOk = (hashHex, bits) =>" in region
    assert "parseInt(" in region and ", 16)" in region
    assert "const msmSolvePow = async (challenge) =>" in region
    for token in (
        "crypto.subtle",
        "digest('SHA-256'",
        "TextEncoder",
        "performance.now",
        "2500",
        "5000",
        "setTimeout(r, 0)",
        "String(nonce)",
        "return null",
    ):
        assert token in region, token
    # решатель молча: без тостов/аналитики/UI внутри
    for token in ("showRateLimited", "msmTrack(", "toast"):
        assert token not in region, token


def test_pow_solver_shape():
    """Цикл nonce от 0, sha256(salt + ':' + nonce), бюджет и yield на месте."""
    region = _pow_region()
    assert "for (let nonce = 0; ; nonce++)" in region
    assert "enc.encode(salt + ':' + nonce)" in region
    assert "perfNow() - t0 > 2500" in region
    assert "nonce % 5000 === 0" in region
    assert "new Uint8Array(buf)" in region


# ---------- строчные проверки: 429-шов и ровно один повтор ----------

def test_pow_retry_wiring():
    """fallbackFetch несёт powValue, читает j.pow, ставит X-Msm-Pow."""
    src = _src()
    assert "const fallbackFetch = (url, powValue) =>" in src
    assert "reqHeaders['X-Msm-Pow'] = powValue;" in src
    assert "fetch(url, { signal: ctrl.signal, headers: reqHeaders })" in src
    assert "typeof j.pow === 'object'" in src
    # guard от повторного ретрая: решаем только пока заголовка не было
    assert "if (!powValue && ch)" in src
    # ровно один повтор: единственный ре-вызов с тем же url и заголовком
    assert "fallbackFetch(url, pickStr(ch.salt) + ':' + nonce);" in src
    assert src.count("fallbackFetch(url,") == 1
    assert src.count("X-Msm-Pow") == 1
    # шов внутри 429-ветки, после чтения тела
    i429 = src.index("resp.status === 429")
    ipow = src.index("j.pow")
    iretry = src.index("fallbackFetch(url, pickStr(ch.salt)")
    assert i429 < ipow < iretry
    # провал решения или повторный 429 -> штатный rate-финал как раньше
    assert "finish({ __error: 'rate', retryAfter, detail });" in src


def test_pow_sse_path_untouched():
    """EventSource-путь (тела 429 не читает) не переводится на fetch
    и не участвует в PoW: X-Msm-Pow не расползается за fetch-фолбэк."""
    src = _src()
    assert "new EventSource(buildApiUrl('/api/search/stream', q, opts))" in src
    assert src.count("new EventSource(") == 1


# ---------- юнит msmPowOk: векторы hashlib ----------

def test_pow_ok_py_mirror_matches_reference():
    """Дубль логики msmPowOk сходится с эталоном на всех векторах:
    bits 0 всегда True, граница lz/lz+1, большие bits -> False."""
    cases = _cases()
    assert len(cases) > 300
    for h, b, expected in cases:
        got = _pow_ok_py(h, b)
        assert got is expected, (h, b, expected, got)
    h0 = hashlib.sha256(b"salt:0").hexdigest()
    assert _pow_ok_py(h0, 0) is True
    lz = _leading_zero_bits(h0)
    assert _pow_ok_py(h0, lz) is True
    assert _pow_ok_py(h0, lz + 1) is False
    assert _pow_ok_py(h0, 10 ** 6) is False


def _extract_msm_pow_ok(src):
    m = re.search(r"const msmPowOk = \(hashHex, bits\) => \{.*?\n  \};", src, re.S)
    assert m, "msmPowOk not found in app.js"
    return m.group(0)


@pytest.mark.skipif(shutil.which("node") is None, reason="node not in PATH")
def test_msm_pow_ok_js_vectors():
    """Сама msmPowOk из app.js (исполняет node) на тех же векторах."""
    fn = _extract_msm_pow_ok(_src())
    cases = _cases()
    script = (fn + "\nconst cases = " + json.dumps([[h, b] for h, b, _ in cases])
              + ";\nconsole.log(JSON.stringify(cases.map(c => msmPowOk(c[0], c[1]))));")
    proc = subprocess.run(["node", "-e", script], capture_output=True,
                          text=True, timeout=60)
    assert proc.returncode == 0, proc.stderr
    got = json.loads(proc.stdout.strip().splitlines()[-1])
    assert len(got) == len(cases)
    for (h, b, expected), val in zip(cases, got):
        assert isinstance(val, bool) and val is expected, (h, b, expected, val)


# ---------- внешних URL и скриптов нет (CSP 'self') ----------

def test_no_external_urls_or_scripts():
    """Новый код не тянет внешние URL; внешних литералов в файле ровно
    три (сервисные ссылки Spotify/Apple/YouTube, волна 71-2: кнопка
    клипа в ряду сервисов), скрипты не вставляются."""
    region = _pow_region()
    assert "http:" not in region and "https:" not in region
    src = _src()
    ext = re.findall(r"https?://[^'\"\s]+", src)
    assert ext, "baseline service links expected"
    assert all(u.startswith("https://open.spotify.com/")
               or u.startswith("https://music.apple.com/")
               or u.startswith("https://www.youtube.com/") for u in ext), ext
    assert "createElement('script')" not in src
    assert 'createElement("script")' not in src
    assert "document.write" not in src
