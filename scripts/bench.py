import json
import sys
import time
import urllib.error
import urllib.parse
import urllib.request

DEFAULT_URL = "http://127.0.0.1:11434/v1/chat/completions"
DEFAULT_PROMPT = """Förklara i detalj hur en relationsdatabas indexerar data med B-träd och LSM-träd.
Beskriv skillnaderna i läs- och skrivprestanda, hur siddelningar (page splits) och komprimering fungerar,
samt varför LSM-träd ofta föredras i distribuerade databaser som Cassandra och RocksDB medan B-träd
dominerar i traditionella relationsdatabaser som PostgreSQL och MySQL."""


def run_benchmark(
    url: str = DEFAULT_URL,
    model: str = "gemma4:12b",
    prompt: str = DEFAULT_PROMPT,
    max_tokens: int = 350,
    temperature: float = 0.7,
    timeout: float = 120.0,
) -> dict:
    parsed = urllib.parse.urlparse(url)
    if parsed.scheme not in ("http", "https") or not parsed.netloc:
        raise ValueError(f"Unsupported benchmark URL (only http/https allowed): {url!r}")

    payload = {
        "model": model,
        "messages": [{"role": "user", "content": prompt}],
        "max_tokens": max_tokens,
        "temperature": temperature,
    }
    req = urllib.request.Request(
        url,
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json"},
    )
    t0 = time.monotonic()
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            res = json.loads(resp.read().decode("utf-8"))
    except (urllib.error.URLError, TimeoutError, json.JSONDecodeError, OSError) as err:
        raise RuntimeError(f"Benchmark request failed: {err}") from err
    dt = max(time.monotonic() - t0, 1e-6)

    usage = res.get("usage") or {}
    pt = int(usage.get("prompt_tokens", 0))
    ct = int(usage.get("completion_tokens", 0))
    return {
        "elapsed_seconds": dt,
        "prompt_tokens": pt,
        "completion_tokens": ct,
        "tokens_per_second": ct / dt,
    }


def main() -> int:
    try:
        stats = run_benchmark()
    except (ValueError, RuntimeError) as err:
        print(f"ERROR: {err}", file=sys.stderr)
        return 1
    print(
        f"Done in {stats['elapsed_seconds']:.2f}s | "
        f"Prompt: {stats['prompt_tokens']} tokens | "
        f"Completion: {stats['completion_tokens']} tokens | "
        f"Gen speed: {stats['tokens_per_second']:.2f} t/s"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
