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
import threading
import time
import urllib.error
import urllib.request
import zipfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

OPENROUTER = "https://openrouter.ai/api/v1"
PORT = 8123
SERVED = "model-under-test"
# What leaves a 9B model room to run on a 24 GB GPU: no graph capture, nearly
# all of the memory, and no vision half (these are text questions).
MAX_LEN = 4096
GPU_SHARE = 0.95
# Adapters vLLM can apply by itself. Anything else is merged into the model.
VLLM_LORA = {"q_proj", "k_proj", "v_proj", "o_proj", "qkv_proj", "gate_proj", "up_proj", "down_proj", "gate_up_proj"}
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


class Watched:
    """A child process whose output is passed on and whose errors are kept: a
    run page shows the end of the log, and vLLM buries the reason it failed
    under a hundred lines of traceback."""

    def __init__(self, cmd: list[str]) -> None:
        self.errors: list[str] = []
        self.process = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, errors="replace")
        self.reader = threading.Thread(target=self._read, daemon=True)
        self.reader.start()

    def _read(self) -> None:
        assert self.process.stdout
        for line in self.process.stdout:
            sys.stdout.write(line)
            sys.stdout.flush()
            found = error_in(line)
            if found and found not in self.errors:
                self.errors = [*self.errors[-19:], found]

    def wait(self) -> int:
        code = self.process.wait()
        self.reader.join(timeout=10)
        return code

    def reason(self) -> str:
        self.reader.join(timeout=10)
        return self.errors[0] if self.errors else "it gave no reason"


def error_in(line: str) -> str | None:
    """The message of a Python error, if this line of output is one."""
    found = re.search(r"\b((?:[\w.]+\.)?\w*(?:Error|Exception)): (.+)", line)
    # What the parent process says when a child already said why.
    if not found or "See root cause above" in line:
        return None
    return f"{found[1].rsplit('.', 1)[-1]}: {found[2].strip()}"[:300]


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


def merge_plan(pairs: dict[str, tuple[int, int]], rows: dict[str, int]) -> dict[str, list[tuple[str, int]]]:
    """Which weight each adapter pair lands in, and from which row.

    `pairs` is module -> (rows of lora_B, columns of lora_A) and `rows` is
    weight -> rows, over the model's files. Qwen 3.5 and later store the
    queries, keys and values of linear attention as ONE weight, in that order,
    while the fleet trains an adapter for each, so those land one under the
    other. Every pair must land somewhere: a fine-tune applied in part would
    score a model nobody trained.
    """
    plan: dict[str, list[tuple[str, int]]] = {}
    for module, (height, _) in pairs.items():
        weight = f"{module}.weight"
        if weight in rows:
            if rows[weight] != height:
                raise ValueError(f"{module}: the adapter has {height} rows and the model {rows[weight]}")
            plan.setdefault(weight, []).append((module, 0))
            continue
        stem, _, part = module.rpartition(".in_proj_")
        fused = f"{stem}.in_proj_qkv.weight"
        parts = [f"{stem}.in_proj_{p}" for p in "qkv"]
        if part not in ("q", "k", "v") or fused not in rows or any(p not in pairs for p in parts):
            raise ValueError(f"{module} is not in this model")
        heights = [pairs[p][0] for p in parts]
        if sum(heights) != rows[fused]:
            raise ValueError(f"{stem}: q, k and v have {sum(heights)} rows and the model {rows[fused]}")
        plan.setdefault(fused, []).append((module, sum(heights[: "qkv".index(part)])))
    return plan


def merge(model: str, adapter: Path, out: Path) -> Path:
    """A copy of `model` with the adapter added to its weights."""
    import torch
    from huggingface_hub import snapshot_download
    from safetensors import safe_open
    from safetensors.torch import load_file, save_file

    log("merging the adapter into the model")
    base = Path(snapshot_download(model, allow_patterns=["*.safetensors", "*.json", "*.txt", "*.jinja", "*.model"]))
    config = json.loads((adapter / "adapter_config.json").read_text())
    if config.get("rank_pattern") or config.get("alpha_pattern") or config.get("use_dora"):
        fail("this adapter sets its size per layer, which this driver can't merge")
    r = config["r"]
    scale = config["lora_alpha"] / (r**0.5 if config.get("use_rslora") else r)
    tensors = load_file(adapter / "adapter_model.safetensors")
    prefix, a_end, b_end = "base_model.model.", ".lora_A.weight", ".lora_B.weight"
    modules = {k.removeprefix(prefix).removesuffix(a_end) for k in tensors if k.endswith(a_end)}
    if len(modules) * 2 != len(tensors):
        fail("the adapter has weights that are not LoRA pairs")
    lora = {m: (tensors[prefix + m + a_end], tensors[prefix + m + b_end]) for m in modules}
    files, rows = {}, {}
    for shard in sorted(base.glob("*.safetensors")):
        with safe_open(shard, "pt") as f:
            for name in f.keys():
                files[name], rows[name] = shard, f.get_slice(name).get_shape()[0] if f.get_slice(name).get_shape() else 0
    plan = merge_plan({m: (b.shape[0], a.shape[1]) for m, (a, b) in lora.items()}, rows)
    out.mkdir(parents=True, exist_ok=True)
    changed = {files[w] for w in plan}
    for item in base.iterdir():
        if item not in changed:
            (out / item.name).symlink_to(item.resolve())
    device = "cuda" if torch.cuda.is_available() else "cpu"
    for shard in changed:
        weights = load_file(shard)
        for name in [w for w in plan if files[w] == shard]:
            kept = weights[name]
            full = kept.to(device, torch.float32)
            for module, start in plan[name]:
                a, b = (t.to(device, torch.float32) for t in lora[module])
                full[start : start + b.shape[0]] += scale * (b @ a)
            weights[name] = full.to(kept.dtype).cpu().contiguous()
        save_file(weights, out / shard.name, metadata={"format": "pt"})
    log(f"merged {len(modules)} adapter layers into {len(plan)} weights")
    torch.cuda.empty_cache()
    return out


def prepare(model: str) -> tuple[str, Path | None]:
    """What vLLM should load: the model, and an adapter it can apply itself."""
    adapter = prepare_served(model)
    if adapter:
        targets = set(json.loads((adapter / "adapter_config.json").read_text()).get("target_modules") or [])
        if not targets or targets - VLLM_LORA:
            try:
                return str(merge(model, adapter, Path("merged"))), None
            except ValueError as e:
                fail(f"this fine-tune doesn't fit its base model: {e}")
    return model, adapter


def has_vision(model: str) -> bool:
    from huggingface_hub import hf_hub_download

    path = Path(model) / "config.json"
    return "vision_config" in json.loads((path if path.is_file() else Path(hf_hub_download(model, "config.json"))).read_text())


def serve(model: str, adapter: Path | None) -> Watched:
    cmd = [
        sys.executable, "-m", "vllm.entrypoints.openai.api_server",
        "--model", model, "--port", str(PORT), "--host", "127.0.0.1",
        "--max-model-len", str(MAX_LEN), "--gpu-memory-utilization", str(GPU_SHARE), "--enforce-eager",
    ]
    if has_vision(model):
        cmd += ["--language-model-only"]
    if adapter:
        cmd += ["--enable-lora", "--max-lora-rank", str(lora_rank(adapter)), "--lora-modules", f"{SERVED}={adapter}"]
    else:
        cmd += ["--served-model-name", SERVED]
    server = Watched(cmd)
    started = time.time()
    while time.time() - started < 1500:
        if server.process.poll() is not None:
            fail(f"vLLM could not start this model: {server.reason()} (a 24 GB GPU holds models up to about 9B)")
        try:
            urllib.request.urlopen(f"http://127.0.0.1:{PORT}/health", timeout=5)
            log(f"model ready after {time.time() - started:.0f}s")
            return server
        except (urllib.error.URLError, OSError):
            time.sleep(5)
    server.process.kill()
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
        model, adapter = prepare(model)
        args = f"pretrained={model},max_model_len={MAX_LEN},gpu_memory_utilization={GPU_SHARE},dtype=auto,enforce_eager=True,enable_thinking=False"
        if has_vision(model):
            args += ",language_model_only=True"
        if adapter:
            args += f",lora_local_path={adapter},enable_lora=True,max_lora_rank={lora_rank(adapter)}"
        # lm-eval stops an answer at 256 tokens unless told otherwise, which
        # cuts worked answers short and scores them wrong.
        cmd += ["--model", "vllm", "--model_args", args, "--batch_size", "auto",
                "--gen_kwargs", f"max_gen_toks={MAX_LEN // 2}"]
    log(f"lm-eval: {', '.join(tasks)}")
    run = Watched(cmd)
    if run.wait():
        fail(f"lm-eval stopped with an error: {run.reason()}")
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
        server = serve(*prepare(model))
        base, key, model = f"http://127.0.0.1:{PORT}/v1", "", SERVED
        extra = {"chat_template_kwargs": {"enable_thinking": False}}

    def one(q: dict) -> dict:
        row = {"task": f"{q['category']}-{q['question_id']}", "category": q["category"]}
        try:
            messages: list[dict] = []
            answers: list[str] = []
            for turn in q["turns"]:
                messages.append({"role": "user", "content": turn})
                text = chat(base, key, {"model": model, "messages": messages, "max_tokens": 1024 if extra else 4096,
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
            server.process.terminate()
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
