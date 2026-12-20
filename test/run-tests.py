#!/usr/bin/env python3
"""Unit tests for the pure parts of run.py. No network, no packages."""
import io
import json
import sys
import tempfile
import zipfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import run  # noqa: E402

failed = 0


def check(name, ok):
    global failed
    print(("ok   " if ok else "FAIL ") + name)
    failed += not ok


check("a rating is read", run.rating("Good answer. Rating: [[8]]") == 8)
check("the last one counts", run.rating("[[3]] then [[7.5]]") == 7.5)
check("no rating is none", run.rating("Good answer.") is None and run.rating("[[42]]") is None)

check("strict IFEval accuracy is its score", run.main_score({"inst_level_strict_acc,none": 0.9, "prompt_level_strict_acc,none": 0.7}) == ("prompt_level_strict_acc,none", 0.7))
check("GSM8K uses the flexible match", run.main_score({"exact_match,strict-match": 0.1, "exact_match,flexible-extract": 0.8})[1] == 0.8)
check("an unknown metric is none", run.main_score({"bleu,none": 12.0}) is None)

P = {n: {"system_prompt": "s", "prompt_template": t} for n, t in {
    "single-v1": "{question}|{answer}",
    "single-math-v1": "{question}|{ref_answer_1}|{answer}",
    "single-v1-multi-turn": "{question_1}|{answer_1}|{question_2}|{answer_2}",
    "single-math-v1-multi-turn": "{question_1}|{ref_answer_1}|{question_2}|{ref_answer_2}|{answer_1}|{answer_2}",
}.items()}
Q = {"turns": ["q1", "q2"]}
check("turn 1", run.judge_prompt(P, Q, ["a1", "a2"], 0, None)[1] == "q1|a1")
check("turn 2", run.judge_prompt(P, Q, ["a1", "a2"], 1, None)[1] == "q1|a1|q2|a2")
check("turn 2 with a reference", run.judge_prompt(P, Q, ["a1", "a2"], 1, ["r1", "r2"])[1] == "q1|r1|q2|r2|a1|a2")


def zipped(files):
    b = io.BytesIO()
    with zipfile.ZipFile(b, "w") as z:
        for n, t in files.items():
            z.writestr(n, t)
    f = tempfile.NamedTemporaryFile(suffix=".zip", delete=False)
    f.write(b.getvalue())
    f.close()
    return Path(f.name).as_uri()


with tempfile.TemporaryDirectory() as d:
    a = run.fetch_adapter(zipped({"x/adapter_config.json": json.dumps({"r": 12})}), Path(d) / "a")
    check("the adapter's folder is found", a.name == "x")
    check("its rank goes up to one vLLM takes", run.lora_rank(a) == 16)
    for name, files in (("a zip without an adapter stops the run", {"readme": "x"}), ("a path outside the folder stops the run", {"../../evil": "x"})):
        try:
            run.fetch_adapter(zipped(files), Path(d) / "b")
            check(name, False)
        except SystemExit:
            check(name, True)

print("all tests passed" if not failed else f"{failed} failed")
sys.exit(bool(failed))
