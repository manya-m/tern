"""Build the README's results tables and score-vs-cost chart from saved results only.

  uv run python -m tern.bench.report final-v0 final-v1-a final-v1-b --ablation practice:phase6-ref-a,...

Writes bench/report.md and bench/score_vs_cost.svg. Every number comes from
bench/results/<name>/*.json; nothing is typed in by hand.
"""

from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path

from .run import RESULTS, ROOT

LABEL = "self-reported, 30-task subset of Terminal-Bench 4.1"


def load(name: str) -> list[dict]:
    return [json.loads(f.read_text()) for f in sorted((RESULTS / name).glob("*.json"))
            if f.name not in ("summary.json", "run.json")]


def stats(rows: list[dict]) -> dict:
    n = len(rows)
    cost = sum(r.get("cost_usd") or 0 for r in rows)
    prompt = sum(r.get("prompt_tokens") or 0 for r in rows)
    cached = sum(r.get("cached_tokens") or 0 for r in rows)
    return {"n": n, "passed": sum(bool(r["passed"]) for r in rows), "cost": cost,
            "mean_cost": cost / n if n else 0.0, "cache": cached / prompt if prompt else 0.0,
            "hours": sum(r.get("wall_sec") or 0 for r in rows) / 3600}


def results_table(names: list[str]) -> str:
    lines = ["| run | tasks | passed | pass rate | total cost | cost / task | cache hit | wall time |",
             "|---|---|---|---|---|---|---|---|"]
    for name in names:
        s = stats(load(name))
        rate = s["passed"] / s["n"] if s["n"] else 0
        lines.append(f"| {name} | {s['n']} | {s['passed']} | {rate:.1%} | ${s['cost']:.2f} | "
                     f"${s['mean_cost']:.3f} | {s['cache']:.0%} | {s['hours']:.1f} h |")
    return "\n".join(lines)


def per_task_table(names: list[str]) -> str:
    runs = {n: {r["task"]: r for r in load(n)} for n in names}
    tasks = sorted(set().union(*[set(v) for v in runs.values()]))
    lines = ["| task | " + " | ".join(names) + " |", "|---|" + "---|" * len(names)]
    for t in tasks:
        cells = []
        for n in names:
            r = runs[n].get(t)
            cells.append("—" if r is None else f"{'✅' if r['passed'] else '❌'} ${r.get('cost_usd') or 0:.3f}")
        lines.append(f"| {t} | " + " | ".join(cells) + " |")
    return "\n".join(lines)


def ablation_table(groups: list[tuple[str, list[str]]]) -> str:
    lines = ["| configuration | trials | passed | total cost | cost / trial |", "|---|---|---|---|---|"]
    for label, names in groups:
        rows = [r for n in names for r in load(n)]
        s = stats(rows)
        lines.append(f"| {label} | {s['n']} | {s['passed']} | ${s['cost']:.2f} | ${s['mean_cost']:.3f} |")
    return "\n".join(lines)


def selfimprove_table(log: Path) -> str:
    """One row per 6B round, from the last decision logged for it in bench/selfimprove/log.jsonl."""
    latest: dict[int, dict] = {}
    cost: dict[int, float] = {}
    for line in log.read_text().splitlines():
        e = json.loads(line)
        if e.get("event") == "proposed":
            cost[e["round"]] = e.get("cost_usd") or 0.0
        if e.get("event") == "decision":
            latest[e["round"]] = e
    lines = ["| round | tern's hypothesis | proposal cost | current | candidate | verdict |",
             "|---|---|---|---|---|---|"]
    for r, e in sorted(latest.items()):
        hyp = next((l.lstrip("# ").replace("Hypothesis: ", "") for l in e.get("hypothesis", "").splitlines()
                    if l.startswith("#")), "?")
        n = e.get("trials_each", "?")
        early = re.search(r"decided after (\d+) of", e["verdict"])
        new_n = e.get("new_trials", int(early.group(1)) if early else n)
        lines.append(f"| {r} | {hyp} | ${cost.get(r, 0):.3f} | {e.get('current_passed', '?')}/{n}, "
                     f"${e.get('current_cost', 0):.2f} | {e.get('new_passed', '?')}/{new_n}, "
                     f"${e.get('new_cost', 0):.2f} | {e['verdict'].split(' (')[0]} |")
    return "\n".join(lines)


def rlm_table(path: Path) -> str:
    """The RLM vs truncation eval (tern.bench.rlm_eval), from its saved result file."""
    d = json.loads(path.read_text())
    lines = [f"Questions about one {d['log_chars'] / 1e6:.1f}M-character log; truncation keeps the first "
             f"{d['truncation_chars'] / 1e6:.1f}M characters. Model {d['model']} via {d['provider']}.", "",
             "| method | correct | cost |", "|---|---|---|"]
    for k, label in (("truncation", "truncate and ask in one call"), ("rlm", "rlm_query (code over the full log)")):
        r = d["summary"][k]
        lines.append(f"| {label} | {r['correct']}/{r['of']} | ${r['cost']:.4f} |")
    return "\n".join(lines)


def review_breakdown(name: str) -> str:
    """How the review gate went in each trial of a run, saved to bench/results/<name>-review.json.

    Reads the trial logs under jobs/ (not committed), so the saved file is what later reports cite."""
    saved = RESULTS / f"{name}-review.json"
    if not saved.exists():
        rows = []
        for r in load(name):
            d = Path(r["trial_dir"]) / "agent"
            s = json.loads((d / "tern-summary.json").read_text())
            calls = [x["function"]["name"] for m in json.loads((d / "transcript.json").read_text())
                     if m["role"] == "assistant" for x in (m.get("tool_calls") or [])]
            note = (s.get("review_note") or "").upper()
            review = ("not reached" if not s.get("review_outcome") else
                      "found problems" if note and "NO PROBLEMS" not in note else "approved")
            rows.append({"task": r["task"], "passed": bool(r["passed"]), "review": review,
                         "task_calls": calls.count("task"), "rlm_calls": calls.count("rlm_query")})
        saved.write_text(json.dumps(rows, indent=1) + "\n")
    rows = json.loads(saved.read_text())
    lines = ["| reviewer verdict | trials | passed the hidden tests |", "|---|---|---|"]
    for kind in ("approved", "found problems", "not reached"):
        k = [r for r in rows if r["review"] == kind]
        if k:
            lines.append(f"| {kind} | {len(k)} | {sum(r['passed'] for r in k)} |")
    lines += ["", f"Sub-agent (`task`) calls the model chose to make: {sum(r['task_calls'] for r in rows)}; "
              f"`rlm_query` calls: {sum(r['rlm_calls'] for r in rows)}."]
    return "\n".join(lines)


def tool_usage(names: list[str]) -> str:
    """How often the model called each tool across runs, saved to bench/results/tool-usage.json.

    Reads trial transcripts under jobs/ (not committed), so the saved file is what reports cite."""
    saved = RESULTS / "tool-usage.json"
    if not saved.exists():
        calls: dict[str, int] = {}
        runs_using: dict[str, int] = {}
        n = 0
        for name in names:
            for r in load(name):
                t = Path(r["trial_dir"]) / "agent" / "transcript.json"
                if not t.exists():
                    continue
                n += 1
                seen = set()
                for m in json.loads(t.read_text()):
                    for x in (m.get("tool_calls") or []) if m["role"] == "assistant" else []:
                        k = x["function"]["name"]
                        calls[k] = calls.get(k, 0) + 1
                        seen.add(k)
                for k in seen:
                    runs_using[k] = runs_using.get(k, 0) + 1
        saved.write_text(json.dumps({"runs": names, "trials": n, "calls": calls, "trials_using": runs_using},
                                    indent=1) + "\n")
    d = json.loads(saved.read_text())
    total = sum(d["calls"].values()) or 1
    lines = [f"Tool calls across {d['trials']} benchmark trials (v1 final run and all practice runs).", "",
             "| tool | calls | share | trials that used it |", "|---|---|---|---|"]
    for k, v in sorted(d["calls"].items(), key=lambda kv: -kv[1]):
        lines.append(f"| `{k}` | {v:,} | {v / total:.1%} | {d['trials_using'].get(k, 0)}/{d['trials']} |")
    return "\n".join(lines)


def splice_readme(readme: Path, report: str) -> bool:
    """Replace the text between the report markers in the README, if they are there."""
    start, end = "<!-- report:start -->", "<!-- report:end -->"
    text = readme.read_text() if readme.exists() else ""
    if start not in text or end not in text:
        return False
    head, rest = text.split(start, 1)
    readme.write_text(head + start + "\n" + report + end + rest.split(end, 1)[1])
    return True


def svg_chart(points: list[tuple[str, float, float]], path: Path) -> None:
    """Pass rate (y) against mean cost per task (x), one dot per run. Plain SVG, no dependencies."""
    w, h, pad = 560, 360, 60
    max_x = max([p[1] for p in points] + [0.01]) * 1.25
    max_y = max([p[2] for p in points] + [0.1]) * 1.25
    sx = lambda x: pad + x / max_x * (w - 2 * pad)
    sy = lambda y: h - pad - y / max_y * (h - 2 * pad)
    out = [f'<svg xmlns="http://www.w3.org/2000/svg" width="{w}" height="{h}" font-family="sans-serif" '
           'font-size="12">', f'<rect width="{w}" height="{h}" fill="white"/>',
           f'<line x1="{pad}" y1="{h - pad}" x2="{w - pad}" y2="{h - pad}" stroke="#333"/>',
           f'<line x1="{pad}" y1="{pad}" x2="{pad}" y2="{h - pad}" stroke="#333"/>']
    for i in range(5):
        x, y = max_x * i / 4, max_y * i / 4
        out.append(f'<text x="{sx(x):.0f}" y="{h - pad + 18}" text-anchor="middle" fill="#555">${x:.3f}</text>')
        out.append(f'<text x="{pad - 8}" y="{sy(y) + 4:.0f}" text-anchor="end" fill="#555">{y:.0%}</text>')
        out.append(f'<line x1="{pad}" y1="{sy(y):.0f}" x2="{w - pad}" y2="{sy(y):.0f}" stroke="#eee"/>')
    for label, x, y in points:
        out.append(f'<circle cx="{sx(x):.1f}" cy="{sy(y):.1f}" r="6" fill="#2a6fdb"/>')
        out.append(f'<text x="{sx(x) + 10:.1f}" y="{sy(y) + 4:.1f}" fill="#222">{label}</text>')
    out.append(f'<text x="{w / 2}" y="{h - 15}" text-anchor="middle">mean API cost per task (USD)</text>')
    out.append(f'<text x="18" y="{h / 2}" text-anchor="middle" transform="rotate(-90 18 {h / 2})">pass rate</text>')
    out.append(f'<text x="{w / 2}" y="24" text-anchor="middle" font-weight="bold">tern: score vs cost ({LABEL})</text>')
    out.append("</svg>")
    path.write_text("\n".join(out) + "\n")


def main() -> int:
    p = argparse.ArgumentParser()
    p.add_argument("runs", nargs="+", help="final-test result folders, in order")
    p.add_argument("--ablation", action="append", default=[],
                   help="label:folder1,folder2 (practice comparisons); repeatable")
    p.add_argument("--selfimprove", action="store_true", help="add the Phase 6B rounds table")
    p.add_argument("--review", help="run whose review-gate outcomes to tabulate")
    p.add_argument("--tool-usage", default="", help="comma-separated runs to count tool calls over")
    args = p.parse_args()
    parts = [f"## Results ({LABEL})", "", results_table(args.runs), "",
             "Per-task results: [bench/report.md](bench/report.md)."]
    per_task = ["", "### Per task", "", per_task_table(args.runs)]
    if args.ablation:
        groups = [(a.split(":", 1)[0], a.split(":", 1)[1].split(",")) for a in args.ablation]
        parts += ["", "## Ablations (practice tasks, not the final-test set)", "", ablation_table(groups)]
    if args.review:
        parts += ["", f"### Review gate in {args.review}", "", review_breakdown(args.review)]
    rlm = RESULTS / "rlm-vs-truncation.json"
    if rlm.exists():
        parts += ["", "## RLM vs truncation on a huge output", "", rlm_table(rlm)]
    if args.selfimprove:
        parts += ["", "## Self-improvement rounds (practice tasks)", "",
                  selfimprove_table(ROOT / "bench" / "selfimprove" / "log.jsonl")]
    if args.tool_usage:
        parts += ["", "## Tool usage", "", tool_usage(args.tool_usage.split(","))]
    report = "\n".join(parts) + "\n"
    (ROOT / "bench" / "report.md").write_text(report.replace(
        "Per-task results: [bench/report.md](bench/report.md).", "\n".join(per_task).strip()))
    if splice_readme(ROOT / "README.md", report.replace("## ", "### ")):
        print("README.md results section updated", file=sys.stderr)
    points = []
    for name in args.runs:
        s = stats(load(name))
        points.append((name, s["mean_cost"], s["passed"] / s["n"] if s["n"] else 0))
    svg_chart(points, ROOT / "bench" / "score_vs_cost.svg")
    print((ROOT / "bench" / "report.md").read_text())
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
