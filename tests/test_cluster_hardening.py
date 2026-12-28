"""TDD tests verifying systemd unit hardening and bench.py safety in freja-llama-cluster."""

import configparser
import importlib.util
import io
import json
from pathlib import Path
import urllib.error
import pytest

ROOT = Path(__file__).resolve().parents[1]


def _parse_unit(path: Path) -> configparser.ConfigParser:
    parser = configparser.ConfigParser(interpolation=None, strict=False)
    parser.optionxform = str
    parser.read(path, encoding="utf-8")
    return parser


@pytest.mark.parametrize("unit_name", ["llama-server.service", "llama-embed.service"])
def test_systemd_units_are_hardened_and_non_root(unit_name):
    """Issues #2/#3/#4/#8/#9: systemd units must run as a dedicated non-root user,
    use Restart=on-failure with RestartSec and start-limit guards, and enable
    CUDA-compatible systemd sandboxing directives."""
    unit = _parse_unit(ROOT / "systemd" / unit_name)
    svc = unit["Service"]

    assert svc.get("User") and svc.get("User") != "root"
    assert svc.get("Group") and svc.get("Group") != "root"
    assert "video" in svc.get("SupplementaryGroups", "")
    assert svc.get("Restart") == "on-failure"
    assert int(svc.get("RestartSec", "0")) >= 5
    assert svc.get("NoNewPrivileges") == "true"
    assert svc.get("ProtectSystem") == "strict"
    assert svc.get("ProtectHome") == "true"
    assert svc.get("PrivateTmp") == "true"
    assert svc.get("RestrictSUIDSGID") == "true"


def test_llama_server_preserves_cuda_visible_devices():
    unit = _parse_unit(ROOT / "systemd" / "llama-server.service")
    assert unit["Service"].get("Environment") == "CUDA_VISIBLE_DEVICES=0,1"


def _load_bench():
    spec = importlib.util.spec_from_file_location("bench", ROOT / "scripts" / "bench.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_bench_rejects_non_http_scheme():
    """Issue #23: bench.py must validate URL scheme before calling urlopen."""
    bench = _load_bench()
    with pytest.raises(ValueError, match="http"):
        bench.run_benchmark(url="file:///etc/passwd")


def test_bench_passes_timeout_and_handles_http_errors(monkeypatch):
    """Issue #23: bench.py must pass an explicit timeout and handle network/JSON errors cleanly."""
    bench = _load_bench()
    captured = {}

    class FakeResp:
        def __enter__(self):
            return self

        def __exit__(self, *a):
            return False

        def read(self):
            return json.dumps({"usage": {"prompt_tokens": 10, "completion_tokens": 20}}).encode()

    def fake_urlopen(req, timeout=None):
        captured["timeout"] = timeout
        return FakeResp()

    monkeypatch.setattr(bench.urllib.request, "urlopen", fake_urlopen)
    result = bench.run_benchmark(timeout=45.0)
    assert captured["timeout"] == 45.0
    assert result["prompt_tokens"] == 10
    assert result["completion_tokens"] == 20

    def failing_urlopen(req, timeout=None):
        raise urllib.error.URLError("connection refused")

    monkeypatch.setattr(bench.urllib.request, "urlopen", failing_urlopen)
    with pytest.raises(RuntimeError, match="Benchmark request failed"):
        bench.run_benchmark(timeout=5.0)
