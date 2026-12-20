#!/usr/bin/env python3
"""Belvedir driver for lm-eval and MT-Bench, on a hosted or a trained model.

  python3 run.py lm-eval    EleutherAI's lm-evaluation-harness
  python3 run.py mt-bench   80 two-turn questions, graded 1 to 10 by a judge

  env  MODEL            model under test: an endpoint's model id, or a Hugging
                        Face id to serve here
       MODEL_API_BASE   OpenAI-compatible base URL. Blank = serve MODEL in this
                        sandbox with vLLM (needs a GPU)
       MODEL_API_KEY    key for that endpoint
       ADAPTER_URL      zip of a PEFT LoRA adapter to load on top of MODEL
       MODEL_LABEL      name to report the score under
       HF_TOKEN         for gated models
       TASKS            lm-eval tasks, comma separated
       LIMIT            questions per task (lm-eval) or in total (MT-Bench)
       JUDGE_MODEL, JUDGE_API_BASE, JUDGE_API_KEY   MT-Bench's judge

Writes results.json with a numeric `score` from 0 to 1.
"""

from __future__ import annotations

import io
import json
import os
import re
import shutil
import subprocess
import sys
import time
import urllib.error
import urllib.request
import zipfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

OPENROUTER = "https://openrouter.ai/api/v1"
PORT = 8123
SERVED = "model-under-test"
MAX_LEN = 8192
# The version the Belvedir playground serves with.
VLLM = "vllm==0.26.0"
# Both score an answer the model writes, so they work on a hosted chat model.
# Tasks that read token probabilities (mmlu, hellaswag, arc) need a model
# served here.
DEFAULT_TASKS = "gsm8k_cot_zeroshot,ifeval"
DEFAULT_LIMIT = 100
DEFAULT_JUDGE = "anthropic/claude-haiku-4-5"
# The number each task is known by, most specific first.
METRICS = (
    "prompt_level_strict_acc,none",
    "exact_match,flexible-extract",
    "exact_match,strict-match",
    "math_verify,none",
    "acc,none",
    "exact_match,none",
    "mc2,none",
    "f1,none",
)
FASTCHAT = "https://raw.githubusercontent.com/lm-sys/FastChat/587d5cfa1609a43d192cedb8441cac3c17db105d/fastchat/llm_judge/data"
# MT-Bench's own answer temperatures.
TEMPERATURES = {"writing": 0.7, "roleplay": 0.7, "stem": 0.1, "humanities": 0.1}
WITH_REFERENCE = {"math", "reasoning", "coding", "arena-hard-200"}


def log(msg: str) -> None:
    print(f"belvedir: {msg}", flush=True)


def fail(msg: str) -> None:
    log(msg)
    sys.exit(1)


def env(name: str, default: str = "") -> str:
    return (os.environ.get(name) or default).strip()


def limit(default: int) -> int:
    raw = env("LIMIT", str(default))
    if not raw.isdigit() or int(raw) < 1:
        fail(f"LIMIT must be a whole number above 0, got {raw!r}")
    return int(raw)


# --- the model -----------------------------------------------------------------


def fetch_adapter(url: str, out: Path) -> Path:
    """The folder of a zipped PEFT adapter that holds adapter_config.json."""
    with urllib.request.urlopen(url, timeout=300) as res:
        data = res.read()
    with zipfile.ZipFile(io.BytesIO(data)) as z:
        root = out.resolve()
        for name in z.namelist():
            if not (root / name).resolve().is_relative_to(root):
                fail("the adapter zip has a path outside its folder")
        z.extractall(out)
    found = sorted(out.rglob("adapter_config.json"))
    if not found:
        fail("the adapter zip has no adapter_config.json")
    return found[0].parent


def prepare_served(model: str) -> Path | None:
    """Install vLLM and download the adapter. Returns the adapter's folder."""
    log("installing vLLM")
    # vLLM compiles GPU code when it starts. That takes a C compiler and
    # Python's headers, and for one part, the flashinfer sampler, CUDA's own
    # compiler too: leave that off.
    os.environ["VLLM_USE_FLASHINFER_SAMPLER"] = "0"
    if shutil.which("apt-get"):
        subprocess.run(
            "apt-get update -qq && apt-get install -y -qq --no-install-recommends build-essential python3-dev",
            shell=True, check=True, stdout=subprocess.DEVNULL,
        )
    subprocess.run(
        [sys.executable, "-m", "pip", "install", "--break-system-packages", "-q", VLLM], check=True
    )
    url = env("ADAPTER_URL")
    return fetch_adapter(url, Path("adapter")) if url else None


def lora_rank(adapter: Path) -> int:
    """vLLM takes only these sizes, so the next one up."""
    r = int(json.loads((adapter / "adapter_config.json").read_text()).get("r") or 16)
    return next((s for s in (8, 16, 32, 64, 128, 256, 320, 512) if s >= r), 512)


def serve(model: str, adapter: Path | None) -> subprocess.Popen:
    cmd = [
        sys.executable, "-m", "vllm.entrypoints.openai.api_server",
        "--model", model, "--port", str(PORT), "--host", "127.0.0.1",
        "--max-model-len", str(MAX_LEN), "--gpu-memory-utilization", "0.9",
    ]
    if adapter:
        cmd += ["--enable-lora", "--max-lora-rank", str(lora_rank(adapter)), "--lora-modules", f"{SERVED}={adapter}"]
    else:
        cmd += ["--served-model-name", SERVED]
    server = subprocess.Popen(cmd)
    started = time.time()
    while time.time() - started < 1500:
        if server.poll() is not None:
            fail("vLLM could not start this model; the reason is above. A 24 GB GPU holds models up to about 9B.")
        try:
            urllib.request.urlopen(f"http://127.0.0.1:{PORT}/health", timeout=5)
            log(f"model ready after {time.time() - started:.0f}s")
            return server
        except (urllib.error.URLError, OSError):
            time.sleep(5)
    server.kill()
    fail("vLLM took more than 25 minutes to load this model")
    raise AssertionError


def chat(base: str, key: str, body: dict, timeout: float = 300) -> str:
    """One chat call, tried again when the service is busy."""
    last = ""
    for attempt in range(6):
        if attempt:
            time.sleep(min(30, 2**attempt))
        req = urllib.request.Request(
            base.rstrip("/") + "/chat/completions",
            data=json.dumps(body).encode(),
            headers={"Content-Type": "application/json", "Authorization": f"Bearer {key or 'none'}"},
        )
        try:
            with urllib.request.urlopen(req, timeout=timeout) as res:
                text = json.loads(res.read())["choices"][0]["message"].get("content")
            if text and text.strip():
                return text
            last = "an empty reply"
        except urllib.error.HTTPError as e:
            last = f"HTTP {e.code}: {e.read().decode(errors='replace')[:200]}"
            if e.code < 500 and e.code not in (408, 409, 429):
                break
        except (OSError, ValueError, KeyError, IndexError) as e:
            last = str(e)
    raise RuntimeError(last)


# --- lm-eval -------------------------------------------------------------------


def main_score(scores: dict) -> tuple[str, float] | None:
    for key in METRICS:
        if isinstance(scores.get(key), (int, float)):
            return key, float(scores[key])
    return None


def lm_eval(model: str, base: str, key: str) -> dict:
    tasks = [t.strip() for t in env("TASKS", DEFAULT_TASKS).split(",") if t.strip()]
    cmd = [sys.executable, "-m", "lm_eval", "--tasks", ",".join(tasks), "--limit", str(limit(DEFAULT_LIMIT)),
           "--apply_chat_template", "--output_path", "lm_eval_out"]
    if base:
        os.environ["OPENAI_API_KEY"] = key or "none"
        cmd += ["--model", "local-chat-completions", "--model_args",
                f"model={model},base_url={base.rstrip('/')}/chat/completions,num_concurrent=16,max_retries=6,tokenized_requests=False",
                "--gen_kwargs", "max_gen_toks=4096"]
    else:
        adapter = prepare_served(model)
        args = f"pretrained={model},max_model_len={MAX_LEN},gpu_memory_utilization=0.85,dtype=auto,enable_thinking=False"
        if adapter:
            args += f",lora_local_path={adapter},enable_lora=True,max_lora_rank={lora_rank(adapter)}"
        cmd += ["--model", "vllm", "--model_args", args, "--batch_size", "auto"]
    log(f"lm-eval: {', '.join(tasks)}")
    if subprocess.run(cmd).returncode:
        fail("lm-eval stopped with an error; the reason is above")
    files = sorted(Path("lm_eval_out").rglob("results_*.json"), key=lambda p: p.stat().st_mtime)
    if not files:
        fail("lm-eval wrote no results")
    data = json.loads(files[-1].read_text())
    out = []
    for task in tasks:
        picked = main_score(data["results"].get(task) or {})
        if not picked:
            fail(f"no score this driver knows for {task}: {sorted(data['results'].get(task) or {})}")
        out.append({"task": task, "score": picked[1], "metric": picked[0],
                    "questions": (data.get("n-samples", {}).get(task) or {}).get("effective")})
    return {"score": sum(t["score"] for t in out) / len(out), "tasks": out,
            "total": sum(t["questions"] or 0 for t in out) or None}


# --- MT-Bench ------------------------------------------------------------------


def jsonl(url: str) -> list[dict]:
    with urllib.request.urlopen(url, timeout=60) as res:
        return [json.loads(line) for line in res.read().decode().splitlines() if line.strip()]


def rating(text: str) -> float | None:
    found = re.findall(r"\[\[(\d+(?:\.\d+)?)\]\]", text) or re.findall(r"\[(\d+(?:\.\d+)?)\]", text)
    if not found or not 1 <= float(found[-1]) <= 10:
        return None
    return float(found[-1])


def judge_prompt(prompts: dict, question: dict, answers: list[str], turn: int, reference: list[str] | None) -> tuple[str, str]:
    """MT-Bench's own judge prompt for one turn, filled in."""
    name = ("single-math-v1" if reference else "single-v1") + ("-multi-turn" if turn else "")
    p = prompts[name]
    ref = {f"ref_answer_{i + 1}": r for i, r in enumerate(reference or [])}
    if turn:
        values = {"question_1": question["turns"][0], "question_2": question["turns"][1],
                  "answer_1": answers[0], "answer_2": answers[1], **ref}
    else:
        values = {"question": question["turns"][0], "answer": answers[0], **ref}
    return p["system_prompt"], p["prompt_template"].format(**values)


def mt_bench(model: str, base: str, key: str) -> dict:
    judge = {"model": env("JUDGE_MODEL", DEFAULT_JUDGE), "base": env("JUDGE_API_BASE", OPENROUTER), "key": env("JUDGE_API_KEY")}
    if not judge["key"]:
        fail("JUDGE_API_KEY is not set")
    questions = jsonl(f"{FASTCHAT}/mt_bench/question.jsonl")
    n = min(limit(len(questions)), len(questions))
    # Spread over the eight categories, which come ten at a time.
    questions = [questions[i * len(questions) // n] for i in range(n)]
    prompts = {p["name"]: p for p in jsonl(f"{FASTCHAT}/judge_prompts.jsonl")}
    references = {r["question_id"]: r["choices"][0]["turns"] for r in jsonl(f"{FASTCHAT}/mt_bench/reference_answer/gpt-4.jsonl")}
    server, extra = None, {}
    if not base:
        server = serve(model, prepare_served(model))
        base, key, model = f"http://127.0.0.1:{PORT}/v1", "", SERVED
        extra = {"chat_template_kwargs": {"enable_thinking": False}}

    def one(q: dict) -> dict:
        row = {"task": f"{q['category']}-{q['question_id']}", "category": q["category"]}
        try:
            messages: list[dict] = []
            answers: list[str] = []
            for turn in q["turns"]:
                messages.append({"role": "user", "content": turn})
                text = chat(base, key, {"model": model, "messages": messages, "max_tokens": 4096,
                                        "temperature": TEMPERATURES.get(q["category"], 0.0), **extra})
                text = re.sub(r"<think>.*?</think>", "", text, flags=re.S).strip()
                answers.append(text)
                messages.append({"role": "assistant", "content": text})
            reference = references.get(q["question_id"]) if q["category"] in WITH_REFERENCE else None
            ratings = []
            for turn in (0, 1):
                system, user = judge_prompt(prompts, q, answers, turn, reference)
                body = {"model": judge["model"], "max_tokens": 2048,
                        "messages": [{"role": "system", "content": system}, {"role": "user", "content": user}]}
                said = chat(judge["base"], judge["key"], body)
                got = rating(said)
                if got is None:
                    # It sometimes explains and forgets the number.
                    body["messages"] += [
                        {"role": "assistant", "content": said},
                        {"role": "user", "content": "Reply with only your rating from 1 to 10, like this: [[5]]"},
                    ]
                    got = rating(chat(judge["base"], judge["key"], body))
                if got is None:
                    raise RuntimeError("the judge gave no rating")
                ratings.append(got)
            return {**row, "ratings": ratings, "score": sum(ratings) / 20}
        except RuntimeError as e:
            return {**row, "score": None, "error": str(e)[:200]}

    log(f"MT-Bench: {len(questions)} questions, judged by {judge['model']}")
    try:
        with ThreadPoolExecutor(8) as pool:
            rows = list(pool.map(one, questions))
    finally:
        if server:
            server.terminate()
    scored = [r for r in rows if r["score"] is not None]
    errored = len(rows) - len(scored)
    if not scored or errored / len(rows) > 0.3:
        fail(f"{errored} of {len(rows)} questions failed, so there is no score to report. The last: {next(r['error'] for r in reversed(rows) if r.get('error'))}")
    by: dict[str, list[float]] = {}
    for r in scored:
        by.setdefault(r["category"], []).append(r["score"] * 10)
    return {
        "score": sum(r["score"] for r in scored) / len(scored),
        # MT-Bench is usually quoted out of 10.
        "rating": round(sum(r["score"] for r in scored) / len(scored) * 10, 2),
        "categories": {c: round(sum(v) / len(v), 2) for c, v in by.items()},
        "judge": judge["model"], "total": len(scored), "errored": errored, "tasks": rows,
    }


def main() -> None:
    suites = {"lm-eval": lm_eval, "mt-bench": mt_bench}
    if len(sys.argv) != 2 or sys.argv[1] not in suites:
        fail("usage: python3 run.py lm-eval | mt-bench")
    model, base, key = env("MODEL"), env("MODEL_API_BASE"), env("MODEL_API_KEY")
    if not model:
        fail("MODEL is not set")
    if base and env("ADAPTER_URL"):
        # The platform targets a trained model: serve it, whatever the preset says.
        base = key = ""
    started = time.time()
    results = suites[sys.argv[1]](model, base, key)
    results = {**results, "model": env("MODEL_LABEL") or model, "suite": sys.argv[1], "elapsed_sec": round(time.time() - started)}
    Path("results.json").write_text(json.dumps(results, indent=2))
    log(f"done: score {results['score']:.3f} in {results['elapsed_sec']}s")


if __name__ == "__main__":
    main()
