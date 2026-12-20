# harness-vllm-evals

Belvedir's driver for two evaluations of a chat model:

| Command | What it runs |
|---|---|
| `python3 run.py lm-eval` | [lm-evaluation-harness](https://github.com/EleutherAI/lm-evaluation-harness): GSM8K and IFEval by default, any task with `TASKS` |
| `python3 run.py mt-bench` | [MT-Bench](https://github.com/lm-sys/FastChat/tree/main/fastchat/llm_judge): 80 two-turn questions graded by a judge with its own prompts |

The model is either a hosted one (`MODEL_API_BASE`) or one served here with
vLLM: a Hugging Face id with `MODEL_API_BASE` blank, or a fine-tune, given as
its base model plus `ADAPTER_URL`, a zip of a PEFT LoRA adapter. Serving needs
a GPU; 24 GB holds models up to about 9B. An adapter vLLM can't apply by itself
(Qwen 3.5 and later, whose linear attention is trained too) is merged into the
model's weights first.

| Env | Meaning |
|---|---|
| `MODEL`, `MODEL_API_BASE`, `MODEL_API_KEY` | the model under test |
| `ADAPTER_URL`, `MODEL_LABEL`, `HF_TOKEN` | a fine-tune: its adapter, the name to report, a token for gated bases |
| `TASKS` | lm-eval tasks. The defaults score what the model writes. Tasks that read token probabilities (`mmlu`, `hellaswag`) only work on a model served here |
| `LIMIT` | questions per task (lm-eval, default 100) or in total (MT-Bench, default 80) |
| `JUDGE_MODEL`, `JUDGE_API_BASE`, `JUDGE_API_KEY` | MT-Bench's judge, `anthropic/claude-haiku-4-5` on OpenRouter by default. The published leaderboard used GPT-4, so compare scores made with the same judge |

It writes `results.json` with a `score` from 0 to 1: the mean of the tasks'
main metrics, or MT-Bench's rating divided by 10 (`rating` has it out of 10).
More than 30% of questions failing means no score.

MT-Bench's questions, reference answers and judge prompts are FastChat's
(Apache 2.0), read from a fixed commit.

Tests: `python3 test/run-tests.py`
