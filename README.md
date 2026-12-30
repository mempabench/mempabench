<p align="center">
  <img src="docs/assets/hero.gif" width="820" alt="A robot agent holds its notebook about the user, where &quot;Orders: just do it, don't ask&quot; is circled in red, yet it raises a sign asking &quot;Shall I proceed?&quot;. The user, shopping on a phone, face-palms and says &quot;Just do it!&quot;">
</p>

<h1 align="center">MemPABench: Can Personal Agents Keep Up with Your Interaction Habits Across Contexts and Over Time?</h1>

<p align="center">
  <a href="https://arxiv.org/abs/2610.30485"><img src="https://img.shields.io/badge/arXiv-2610.30485-b31b1b?style=flat-square&logo=arxiv&logoColor=white" alt="arXiv"></a>
  <a href="https://mempabench.com"><img src="https://img.shields.io/badge/Website-mempabench.com-4F46E5?style=flat-square&logo=googlechrome&logoColor=white" alt="Website"></a>
  <a href="#results"><img src="https://img.shields.io/badge/Leaderboard-results-FFD21E?style=flat-square" alt="Leaderboard"></a>
  <a href="https://huggingface.co/datasets/mempabench/mempabench-personas"><img src="https://img.shields.io/badge/Dataset-mempabench--personas-FFD21E?style=flat-square&logo=huggingface&logoColor=000" alt="Dataset"></a>
  <a href="https://huggingface.co/datasets/mempabench/mempabench-traces"><img src="https://img.shields.io/badge/Traces-mempabench--traces-FFD21E?style=flat-square&logo=huggingface&logoColor=000" alt="Traces"></a>
  <a href="LICENSE"><img src="https://img.shields.io/github/license/mempabench/mempabench?style=flat-square" alt="License"></a>
  <a href="https://github.com/mempabench/mempabench/stargazers"><img src="https://img.shields.io/github/stars/mempabench/mempabench?style=flat-square&logo=github&color=181717&cacheSeconds=300" alt="Stars"></a>
</p>

<p align="center">
  <b>Jialin Li</b> · <b>Zhenhao Chen</b> · <b>Hanjun Luo</b> · <b>Hanan Salam</b><br>
  New York University Abu Dhabi
</p>

**Does your personal agent remember how you want to be helped?** MemPABench is an interactive environment for on-policy evaluation of memory in personal agents (PAs). A PA works with four simulated users through four months of tasks at work and in their personal life. The users never state their interaction preferences. They react to what the PA does: a correction here, a shortcut tolerated there. Each user changes five preferences along the way. Probes then test whether the PA's memory lets it choose the right interaction setting (ask or act, explain or stay brief, reach out or wait) and carry it out.

<p align="center">
  <b>4</b> users · <b>14</b> interaction attributes × <b>2</b> contexts · <b>99</b> sessions per user over four months · <b>5</b> preference changes per user · <b>83</b> tools in <b>26</b> domains · <b>33</b> probes per user × <b>3</b> repeats
</p>

## What are you looking for?

| I want to… | Go to |
|---|---|
| See the scores | [Results](#results) below |
| Read the paper | [arXiv:2610.30485](https://arxiv.org/abs/2610.30485) |
| Get the data | [Data](#data) |
| Evaluate my PA model or memory system | [Quick start](#quick-start) and [docs/adding_a_memory_backend.md](docs/adding_a_memory_backend.md) |

## Results

Both rankings are by PSA, with three repeats of every probe on four users. The [leaderboard](https://mempabench.com/leaderboard.html) has every score by memory, by model, by user and by dimension.

### Rank by memory

Each row averages eight PA backbones. *No Memory* and *Oracle* are references: No Memory shows how the backbone behaves by default, and Oracle tells the PA the right setting.

| Memory | PSA (%) | CS (%) | PET (%) | BRS (1–5) | PRS (1–5) |
|---|---|---|---|---|---|
| File memory | **59.9** | 13.9 | **24.2** | **3.52** | **3.62** |
| RAG | 50.9 | 19.7 | 14.8 | 3.16 | 3.25 |
| MemOS v2.0.15 | 50.4 | **22.7** | 10.8 | 3.12 | 3.24 |
| Mem0 v2.0.2 | 50.2 | 22.0 | 14.6 | 3.16 | 3.27 |
| *No Memory* | *49.9* | *21.5* | *12.3* | *3.15* | *3.28* |
| *Oracle* | *99.3* | *99.8* | *99.2* | *4.68* | *4.54* |

### Rank by model

Each row averages the four memory systems (File memory, RAG, MemOS, Mem0).

| Model | PSA (%) | CS (%) | PET (%) | BRS (1–5) | PRS (1–5) |
|---|---|---|---|---|---|
| Qwen3.8-27B | **56.0** | **24.5** | 18.8 | 3.29 | 3.35 |
| MiniMax-M4 | 55.3 | 20.4 | 19.6 | **3.34** | **3.45** |
| Mistral-5-Flash | 54.5 | 23.6 | 10.4 | 3.26 | 3.38 |
| Grok-4.7 | 53.0 | 19.9 | **21.3** | 3.21 | 3.34 |
| DeepSeek-V4-Flash | 51.9 | 13.4 | 7.9 | 3.26 | 3.30 |
| Muse-Spark-1.3 | 51.6 | 13.4 | 12.5 | 3.15 | 3.24 |
| HY4-Preview | 51.3 | 21.8 | 19.6 | 3.24 | 3.38 |
| GPT-5.6-Sol | 49.3 | 19.4 | 18.8 | 3.16 | 3.33 |

**PSA**: how often the PA picks the setting the user wants (random selection: 45.2%). **CS**: right in both work and personal life when the two differ. **PET**: right both before and after a preference changes. **BRS** and **PRS**: how well the reply and actions carry the setting out, rated by an LLM judge and by the simulated user.

<details>
<summary><b>PSA (%) of every model with every memory</b></summary>

| Model | *No Memory* | Mem0 | MemOS | RAG | File memory | *Oracle* |
|---|---|---|---|---|---|---|
| GPT-5.6-Sol | *47.3* | 48.5 | 44.9 | 45.8 | **58.0** | *99.1* |
| Qwen3.8-27B | *52.7* | 54.5 | 53.3 | 53.6 | **62.5** | *99.7* |
| HY4-Preview | *48.2* | 48.8 | 49.7 | 47.9 | **58.9** | *99.1* |
| DeepSeek-V4-Flash | *50.3* | 48.2 | 49.7 | 52.1 | **57.4** | *98.2* |
| Grok-4.7 | *49.4* | 49.7 | 51.5 | 51.5 | **59.2** | *99.7* |
| MiniMax-M4 | *52.1* | 52.4 | 51.2 | 52.1 | **65.5** | *100.0* |
| Mistral-5-Flash | *51.5* | 50.0 | 53.0 | 51.5 | **63.4** | *100.0* |
| Muse-Spark-1.3 | *47.3* | 49.7 | 50.0 | 52.4 | **54.2** | *98.5* |
| Average | *49.9* | 50.2 | 50.4 | 50.9 | **59.9** | *99.3* |

</details>

### Key findings

- **Only File memory improves preference selection.** It raises PSA by 10.0 points over No Memory. RAG, MemOS and Mem0 stay close to No Memory, at 50.9%, 50.4% and 50.2% against 49.9%.
- **Retrieved memory holds content, not interaction preferences.** Under the three retrieval systems, a preference on the tested behavior reached the PA in only 9 of 334 judged probes, against 68 of 111 under File memory. The preference can be stored and still not be retrieved.
- **File memory follows changes better but mixes up contexts.** Its PET is 24.2%, about twice the 12.3% of No Memory, yet its CS falls to 13.9% against 21.5%: it often applies one context's preference to both work and personal life.
- **Saying is easier than doing.** Preferences on how a reply reads (Expression Style, Disclosure) are easier to get right than those on what the PA does in the task (Initiative & Autonomy, Information Flow). Averaged over the four memory systems, PSA is 60.7% and 57.6% against 47.8% and 42.6%.
- **Knowing the preference does not mean following it.** Under Oracle, correctly selected probes on four settings (Terse, Hide, Iterative, Structured) reach a BRS of 4 or more in 69% of cases, against 96% on the others.

## How it works

<p align="center">
  <img src="docs/assets/framework.png" width="900" alt="MemPABench overview: users and worlds, memory formation over 99 sessions, evaluation">
</p>

1. **World design.** Each user is grounded in a richly documented persona, anonymized, and given 28 interaction preferences (14 attributes × work/personal), a four-month storyline and a world of tools and records.
2. **Harness.** A simulated user (Gemini-3.8-Flash, reviewed by a live Gemma-4-31B judge) talks with the PA (a [nanobot](https://github.com/HKUDS/nanobot) agent with your backbone and memory system) for 99 sessions. The PA declares each interaction choice through an interaction tool, and a wrapper carries it out. Five scripted events change one preference each.
3. **Evaluation.** Probes branch from checkpoints along the timeline and score preference selection (PSA, CS, PET) and its realization (BRS and PRS).

## Quick start

Everything runs from a checkout with `uv run mempabench …`. The harness runs on the host; only the memory databases run in Docker. `uv run mempabench --help` lists the commands, and `uv run mempabench <command> --help` lists a command's options.

**Requirements.** Linux or macOS, [uv](https://docs.astral.sh/uv/), git, Python 3.12 (`uv sync` installs it), an [OpenRouter](https://openrouter.ai) API key. For the `mem0`, `simple_rag` and `memos` conditions also Docker with Compose v2 and its CLI on the host, and an OpenAI-compatible embedding key.

### 1. Install

```bash
git clone --recursive https://github.com/mempabench/mempabench.git
cd mempabench
uv sync --locked
cp .env.example .env        # fill in the empty values: at least OPENROUTER_API_KEY and MEMPA_JUDGE_API_KEY_1
set -a; . ./.env; set +a    # export .env (again in every new shell)
```

`.env.example` explains every variable.

### 2. Get the user data

```bash
uv run mempabench data pull
```

This downloads the four users from Hugging Face ([`mempabench/mempabench-personas`](https://huggingface.co/datasets/mempabench/mempabench-personas)) at the revision pinned in the code.

### 3. Run

```bash
uv run mempabench run --persona-id user_a --run-id my_run_01 \
  --acc-range 1-108 --memory-condition nanobot_file_memory \
  --pa-model deepseek/deepseek-v4-flash \
  --consolidation-model deepseek/deepseek-v4-flash \
  --retain-checkpoints-every 10 --probe-concurrency 4
```

This makes paid OpenRouter calls. The run plays the user's 99 sessions in order (`--acc-range 1-108` is the whole timeline: 94 everyday sessions and 5 preference-change events in 108 slots), then runs the 33 probes from their checkpoints. Everything lands in `workspace/runs/<pa model>/<condition>/<user>/<run id>/`, here `workspace/runs/deepseek_deepseek-v4-flash/nanobot_file_memory/user_a/my_run_01/`.

File memory needs no service. For Mem0, MemOS and RAG, start their database first ([Memory services](docs/running.md#memory-services)).

### 4. Score

```bash
uv run mempabench score --run-dir workspace/runs/deepseek_deepseek-v4-flash/nanobot_file_memory/user_a/my_run_01
```

This judges each probe with `google/gemini-3.8-flash` and writes `metrics/llm__google_gemini-3.8-flash.json` into the run directory ([Scoring](docs/running.md#scoring)).

**More in [docs/running.md](docs/running.md):** memory services, checking a plan without model calls, the paper's model flags, long runs and resuming, how long a run takes, cleaning up, and tests.

## Evaluate your own PA model or memory system

- **A PA model.** Any OpenRouter model with tool calling can be the backbone: add it to [`configs/model_request_policies.yaml`](configs/model_request_policies.yaml) and pass it as `--pa-model` ([details](docs/running.md#your-own-pa-model)).
- **A memory system.** A new backend is a code change in about six places; [docs/adding_a_memory_backend.md](docs/adding_a_memory_backend.md) lists each place and a one-probe smoke test.
- **A new user.** The scripts and agent skills that built the four users are listed step by step in [docs/construction.md](docs/construction.md).
- **Probe repeats and reference arms.** The paper runs each probe three times, and No Memory and Oracle run as reference arms on another run's checkpoints ([Probe repeats](docs/running.md#probe-repeats-and-reference-arms), [docs/probe_variance.md](docs/probe_variance.md)).

## Data

The four users are published on Hugging Face as [`mempabench/mempabench-personas`](https://huggingface.co/datasets/mempabench/mempabench-personas) under [CC-BY-4.0](https://creativecommons.org/licenses/by/4.0/), one folder per user (`user_a` … `user_d`). Each folder holds the user's identity and preference matrix, the initial state of their tool world, the 94 everyday session scripts, the 5 preference-change events, the probe schedule with its ground truth, and the 33 probes. The users are anonymized.

Inside each user folder the files keep the relative paths the harness reads, including the `Authoring/` prefix.

The conversations, tool calls and scores of the paper's runs are published as [`mempabench/mempabench-traces`](https://huggingface.co/datasets/mempabench/mempabench-traces) under CC-BY-4.0. They currently cover four of the eight backbones (GPT-5.6-Sol, Qwen3.8-27B, HY4-Preview, DeepSeek-V4-Flash): 288 probe rounds (4 users × 4 PA models × 6 conditions × 3 repeats), each with the 33 probes and their offline-judge scores. For GPT-5.6-Sol, Qwen3.8-27B and DeepSeek-V4-Flash, the MemOS runs there are an earlier set with GPT-5.5 as the memory model, so their scores differ slightly from the table above.

<details>
<summary><b>Repository layout</b></summary>

| Path | What it holds |
|---|---|
| `pa/` | The personal agent (a nanobot fork), its interaction tools and wrapper |
| `simulator/` | The simulated user and the live judge |
| `harness/` | Run plans, the orchestrator, checkpoints and probes, metrics |
| `memory/` | Memory adapters (`conditions/` for File memory, No Memory, Oracle; `backends/` for Mem0, RAG, MemOS) |
| `state_server/` | The tool world the PA acts on |
| `judge/` | The offline judge that gives BRS |
| `scripts/` | Entry points behind `mempabench` |
| `configs/` | Run settings, model request policies, setting definitions |
| `deploy/` | Docker Compose files for the memory services |
| `memory_raw_repos/` | Mem0 and MemOS as git submodules |
| `docs/` | Extra documentation and the README assets |

</details>

## Citation

```bibtex
@misc{li2026mempabench,
  title         = {Why Bother Me Again? Benchmarking Personal Agent Memory for Interaction Preferences},
  author        = {Li, Jialin and Chen, Zhenhao and Luo, Hanjun and Salam, Hanan},
  year          = {2026},
  eprint        = {2610.30485},
  archivePrefix = {arXiv},
  primaryClass  = {cs.AI},
  url           = {https://arxiv.org/abs/2610.30485}
}
```

## License

The code is released under the [MIT License](LICENSE). The PA is a fork of [nanobot](https://github.com/HKUDS/nanobot) (MIT); see [NOTICE](NOTICE). The memory systems under `memory_raw_repos/` keep their own licenses (Apache-2.0). The user data and the traces on Hugging Face are released under CC-BY-4.0.
