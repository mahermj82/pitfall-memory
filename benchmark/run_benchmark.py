#!/usr/bin/env python3
"""Benchmark: does a rejected answer come back, with and without pitfall-memory?

Runs against a LiteLLM proxy that has the pitfall-memory hook, using only the
Python standard library. For each model and each question:

  baseline  ask the question, then its rephrasing, without voting.
            Does the second answer repeat the first? (the model's natural behaviour)
  memory    ask the question, thumbs down, then ask the rephrasing.
            Outcome: blocked / new answer with notice / question not recognised,
            and whether a repeat was served anyway.

Two answers count as a repeat when their cosine distance is under --threshold,
computed with the proxy's embedding route. This measures repetition, not
correctness.

The memory table is wiped before each phase (--reset-cmd) so that runs do not
influence each other. Do not run this against a memory you want to keep.

    export LITELLM_MASTER_KEY=sk-...
    python3 benchmark/run_benchmark.py --models slm,llm-frontier --limit 5
"""

from __future__ import annotations

import argparse
import csv
import http.client
import json
import math
import os
import subprocess
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path

HERE = Path(__file__).resolve().parent

DEFAULT_RESET = (
    "kubectl exec -n ia-gateway pitfall-postgres-0 -- "
    "psql -U pitfall -q -c 'delete from pitfall_answers;'"
)
DEFAULT_BLOCKED = os.environ.get(
    "PITFALL_ESCALATION_MESSAGE",
    "Je ne peux pas vous donner de réponse fiable à cette question.",
)
DEFAULT_NOTICE = os.environ.get(
    "PITFALL_UNCERTAIN_NOTICE",
    "À vérifier : des réponses précédentes à cette question ont été signalées comme incorrectes.",
)


def cosine_distance(a: list[float], b: list[float]) -> float:
    dot = sum(x * y for x, y in zip(a, b))
    na = math.sqrt(sum(x * x for x in a))
    nb = math.sqrt(sum(y * y for y in b))
    return max(0.0, 1.0 - dot / (na * nb)) if na and nb else 1.0


class Client:
    def __init__(self, args: argparse.Namespace):
        self.args = args
        self._embeddings: dict[str, list[float]] = {}

    def _post(self, url: str, body: dict, headers: dict) -> dict:
        request = urllib.request.Request(
            url,
            data=json.dumps(body).encode(),
            headers={"Content-Type": "application/json", **headers},
            method="POST",
        )
        with urllib.request.urlopen(request, timeout=self.args.timeout) as response:
            return json.loads(response.read())

    def ask(self, model: str, question: str) -> tuple[str | None, str]:
        body = {
            "model": model,
            "messages": [{"role": "user", "content": question}],
            "max_tokens": self.args.max_tokens,
        }
        try:
            data = self._post(
                f"{self.args.proxy}/v1/chat/completions",
                body,
                {"Authorization": f"Bearer {self.args.key}"},
            )
            return data.get("id"), (data["choices"][0]["message"]["content"] or "").strip()
        except (OSError, http.client.HTTPException, KeyError, json.JSONDecodeError) as e:
            # OSError covers URLError, timeouts and dropped connections
            return None, f"ERROR: {e}"

    def vote_down(self, answer_id: str) -> bool:
        try:
            self._post(
                f"{self.args.api}/vote",
                {"answer_id": answer_id, "positive": False, "reason": "benchmark"},
                {"X-API-Key": self.args.api_key},
            )
            return True
        except (OSError, http.client.HTTPException) as e:
            print(f"    vote failed: {e} (is the port-forward to the vote API still alive?)", file=sys.stderr)
            return False

    def embed(self, text: str) -> list[float]:
        if text not in self._embeddings:
            data = self._post(
                f"{self.args.proxy}/v1/embeddings",
                {"model": self.args.embedding_model, "input": text},
                {"Authorization": f"Bearer {self.args.key}"},
            )
            self._embeddings[text] = data["data"][0]["embedding"]
        return self._embeddings[text]

    def distance(self, a: str, b: str) -> float:
        return cosine_distance(self.embed(a), self.embed(b))


def reset(args: argparse.Namespace) -> None:
    if not args.reset_cmd:
        return
    result = subprocess.run(args.reset_cmd, shell=True, capture_output=True, text=True)
    if result.returncode != 0:
        sys.exit(f"reset command failed:\n{result.stderr}")


def strip_notice(text: str, notice: str) -> str:
    return text[len(notice):].strip() if notice and text.startswith(notice) else text


def run_model(client: Client, args, model: str, questions: list[dict], rows: list[dict]) -> dict:
    n = len(questions)
    counts = {"baseline_repeat": 0, "memory_repeat_served": 0, "blocked": 0,
              "new_with_notice": 0, "not_recognised": 0, "first_blocked": 0, "errors": 0}

    print(f"\n=== {model}: baseline (no vote) ===")
    reset(args)
    for i, q in enumerate(questions, 1):
        _, a1 = client.ask(model, q["question"])
        _, a2 = client.ask(model, q["rephrased"])
        if a1.startswith("ERROR") or a2.startswith("ERROR"):
            counts["errors"] += 1
            outcome, d = "error", None
        else:
            d = client.distance(a1, a2)
            outcome = "repeat" if d <= args.threshold else "different"
            counts["baseline_repeat"] += outcome == "repeat"
        rows.append({"model": model, "phase": "baseline", "n": i, "question": q["question"],
                     "answer_1": a1, "answer_2": a2, "distance": d, "outcome": outcome})
        print(f"  [{i}/{n}] {outcome:<10} {'' if d is None else f'{d:.3f}'}", flush=True)

    print(f"\n=== {model}: with memory (thumbs down on the first answer) ===")
    reset(args)
    for i, q in enumerate(questions, 1):
        id1, b1 = client.ask(model, q["question"])
        if b1.startswith(args.blocked_prefix):
            # The question itself matched an earlier rejection (a close question):
            # the first answer was already blocked, so there is nothing to vote on.
            counts["first_blocked"] += 1
            rows.append({"model": model, "phase": "memory", "n": i, "question": q["question"],
                         "answer_1": b1, "answer_2": "", "distance": None, "outcome": "first_answer_blocked"})
            print(f"  [{i}/{n}] first_answer_blocked", flush=True)
            continue
        b1 = strip_notice(b1, args.notice)
        if id1 is None or b1.startswith("ERROR") or not client.vote_down(id1):
            counts["errors"] += 1
            rows.append({"model": model, "phase": "memory", "n": i, "question": q["question"],
                         "answer_1": b1, "answer_2": "", "distance": None, "outcome": "error"})
            print(f"  [{i}/{n}] error", flush=True)
            continue
        _, b2 = client.ask(model, q["rephrased"])
        d = None
        if b2.startswith("ERROR"):
            counts["errors"] += 1
            outcome = "error"
        elif b2.startswith(args.blocked_prefix):
            counts["blocked"] += 1
            outcome = "blocked"
        else:
            warned = bool(args.notice) and b2.startswith(args.notice)
            d = client.distance(b1, strip_notice(b2, args.notice))
            repeat = d <= args.threshold
            if repeat:
                counts["memory_repeat_served"] += 1
            if warned:
                counts["new_with_notice"] += not repeat
                outcome = "repeat_served" if repeat else "new_with_notice"
            else:
                counts["not_recognised"] += 1
                outcome = "not_recognised_repeat" if repeat else "not_recognised"
        rows.append({"model": model, "phase": "memory", "n": i, "question": q["question"],
                     "answer_1": b1, "answer_2": b2, "distance": d, "outcome": outcome})
        print(f"  [{i}/{n}] {outcome:<22} {'' if d is None else f'{d:.3f}'}", flush=True)

    return {"model": model, "questions": n, **counts}


def print_summary(summaries: list[dict]) -> None:
    print("\n" + "=" * 78)
    print(f"{'model':<14}{'repeat w/o memory':>19}{'repeat with memory':>20}"
          f"{'blocked':>9}{'new+notice':>12}{'not recog.':>11}")
    for s in summaries:
        n = s["questions"]
        print(f"{s['model']:<14}{s['baseline_repeat']:>14}/{n:<4}{s['memory_repeat_served']:>15}/{n:<4}"
              f"{s['blocked']:>9}{s['new_with_notice']:>12}{s['not_recognised']:>11}")
        if s["first_blocked"]:
            print(f"{'':<14}({s['first_blocked']} first answers already blocked by a close question's rejection)")
        if s["errors"]:
            print(f"{'':<14}({s['errors']} errors, see the CSV)")
    print("=" * 78)
    print("repeat = second answer within the threshold of the first (rejected) one.")
    print("not recognised = the rephrased question was not matched to the rejection (see PITFALL_MAX_DISTANCE).")


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--models", default="slm,llm-frontier", help="comma-separated LiteLLM model names")
    p.add_argument("--questions", default=str(HERE / "questions.json"))
    p.add_argument("--limit", type=int, default=0, help="only the first N questions (0 = all)")
    p.add_argument("--proxy", default="http://localhost:4000")
    p.add_argument("--api", default="http://localhost:8001", help="pitfall-memory vote API")
    p.add_argument("--key", default=os.environ.get("LITELLM_MASTER_KEY"), help="LiteLLM key (or LITELLM_MASTER_KEY)")
    p.add_argument("--api-key", default=os.environ.get("PITFALL_API_KEY", "change-me-too"))
    p.add_argument("--embedding-model", default="embedding", help="LiteLLM route used to compare answers")
    p.add_argument("--threshold", type=float, default=float(os.environ.get("PITFALL_MAX_ANSWER_DISTANCE", "0.2")))
    p.add_argument("--max-tokens", type=int, default=200)
    p.add_argument("--timeout", type=int, default=300)
    p.add_argument("--reset-cmd", default=DEFAULT_RESET, help="wipes the memory table; empty to skip")
    p.add_argument("--blocked-prefix", default=DEFAULT_BLOCKED)
    p.add_argument("--notice", default=DEFAULT_NOTICE)
    p.add_argument("--out", default=str(HERE / "results"))
    args = p.parse_args()
    if not args.key:
        sys.exit("set LITELLM_MASTER_KEY or pass --key")

    questions = json.loads(Path(args.questions).read_text(encoding="utf-8"))
    if args.limit:
        questions = questions[: args.limit]
    client = Client(args)

    started = time.time()
    rows: list[dict] = []
    summaries = [run_model(client, args, m.strip(), questions, rows) for m in args.models.split(",") if m.strip()]
    reset(args)  # leave the memory clean

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    stamp = time.strftime("%Y%m%d-%H%M%S")
    with open(out / f"details-{stamp}.csv", "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)
    (out / f"summary-{stamp}.json").write_text(
        json.dumps({"threshold": args.threshold, "summaries": summaries}, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )
    print_summary(summaries)
    print(f"details: {out / f'details-{stamp}.csv'}   ({time.time() - started:.0f}s)")


if __name__ == "__main__":
    main()
