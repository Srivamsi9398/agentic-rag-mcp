"""End-to-end agent eval on the golden set (calls Claude; needs credentials, costs tokens).

Correct = the answer contains a gold answer (normalized). Also reports route accuracy,
grounded rate, latency and token usage, and exits non-zero below --min-accuracy (regression gate).
"""
import argparse
import asyncio
import json
import re
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from agentic_rag.graph import ask  # noqa: E402


def norm(s: str) -> str:
    s = s.lower().replace(",", "")
    s = re.sub(r"(\d+\.\d*?)0+(?!\d)", r"\1", s)            # 2328.60 -> 2328.6
    s = re.sub(r"(\d+)\.(?!\d)", r"\1", s)                    # 2328. -> 2328
    return re.sub(r"\s+", " ", re.sub(r"[^a-z0-9.\s]", " ", s)).strip()


def correct(answer: str, gold: list[str]) -> bool:
    a = norm(answer)
    return any(norm(g) and re.search(r"(?<![a-z0-9])" + re.escape(norm(g)) + r"(?![a-z0-9])", a) for g in gold)


async def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--min-accuracy", type=float, default=0.8)
    a = ap.parse_args()
    golden = [json.loads(l) for l in (ROOT / "evals/golden.jsonl").read_text().splitlines() if l.strip()]
    golden = golden[: a.limit] if a.limit else golden
    results = []
    for g in golden:
        t = time.perf_counter()
        try:
            r = await ask(g["question"])
        except Exception as e:
            r = {"answer": f"ERROR {type(e).__name__}: {e}", "grounded": False, "route": {}, "usage": {}}
        want = "needs_database" if g["type"] == "database" else "needs_documents"
        results.append({"id": g["id"], "correct": correct(r["answer"], g["gold"]), "grounded": r["grounded"],
                        "route_ok": bool(r["route"].get(want)), "secs": round(time.perf_counter() - t, 1),
                        "usage": r.get("usage", {}), "answer": r["answer"], "gold": g["gold"]})
        print(f"{g['id']} correct={results[-1]['correct']} grounded={r['grounded']} {results[-1]['secs']}s")
    n = len(results)
    summary = {"questions": n,
               "accuracy": round(sum(r["correct"] for r in results) / n, 3),
               "grounded_rate": round(sum(r["grounded"] for r in results) / n, 3),
               "route_accuracy": round(sum(r["route_ok"] for r in results) / n, 3),
               "by_type": {t: round(sum(r["correct"] for r in results if r["id"].startswith(t)) /
                                    max(1, sum(r["id"].startswith(t) for r in results)), 3) for t in ("sql", "doc")},
               "median_secs": sorted(r["secs"] for r in results)[n // 2],
               "avg_input_tokens": round(sum(r["usage"].get("input_tokens", 0) for r in results) / n),
               "avg_output_tokens": round(sum(r["usage"].get("output_tokens", 0) for r in results) / n)}
    Path(ROOT / "reports").mkdir(exist_ok=True)
    (ROOT / "reports/agent_eval.json").write_text(json.dumps({"summary": summary, "results": results}, indent=2))
    print(json.dumps(summary, indent=2))
    sys.exit(0 if summary["accuracy"] >= a.min_accuracy else 1)


if __name__ == "__main__":
    asyncio.run(main())
