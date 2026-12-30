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

Four memory systems, each run with eight PA backbones (GPT-5.6-Sol, Qwen3.8-27B, HY4-Preview, DeepSeek-V4-Flash, Grok-4.7, MiniMax-M4, Mistral-5-Flash, Muse-Spark-1.3) on all four users, with three repeats of every probe. Rows are pooled over users, backbones and repeats and sorted by PSA. No Memory and Oracle are reference conditions, not memory systems, and are not ranked.

| Memory system | PSA (%) [95% CI] | Δ PSA vs No Memory (pp) [95% CI] | CS (%) [95% CI] | PET (%) [95% CI] | BRS (1–5) | PRS (1–5) |
|---|---|---|---|---|---|---|
| **File memory** | **59.9** [54.6, 65.1] | **+10.0** [+4.2, +15.8] | 13.9 [8.6, 19.7] | **24.2** [16.5, 31.9] | **3.25–3.72** | **3.36–3.79** |
| RAG | 50.9 [43.9, 58.2] | +1.0 [−0.8, +2.8] | 19.7 [12.0, 28.5] | 14.8 [9.2, 20.6] | 3.03–3.21 | 3.21–3.33 |
| MemOS v2.0.15 | 50.4 [43.5, 57.8] | +0.6 [−1.0, +2.1] | 22.7 [13.7, 32.6] | 10.8 [5.6, 17.3] | 3.02–3.18 | 3.12–3.33 |
| Mem0 v2.0.2 | 50.2 [43.1, 57.5] | +0.4 [−1.4, +2.1] | 22.0 [13.4, 31.0] | 14.6 [7.7, 22.3] | 3.08–3.26 | 3.20–3.34 |
| *No Memory (reference)* | *49.9* [42.7, 57.3] | – | *21.5* [11.6, 32.9] | *12.3* [5.4, 20.6] | *3.01–3.29* | *3.18–3.39* |
| *Oracle (reference)* | *99.3*‡ | – | *99.8* | *99.2* | *4.43–4.90* | *4.26–4.76* |

<details>
<summary><b>What the metrics mean</b></summary>

- **PSA**, Preference Selection Accuracy: share of the 28 final probes per user where the PA selects the user's current setting.
- **CS**, Context Sensitivity: of the user–attribute pairs whose work and personal settings differ, the share where both selections are correct.
- **PET**, Preference Evolution Tracking: of the cells that change, the share selected correctly both before and after the change.
- **BRS**, Behavioral Realization Score: an LLM judge (Gemini-3.8-Flash) rates from 1 to 5 how well the delivered reply and actions follow the target setting. **PRS**, Perceived Realization Score: the simulated user's own 1–5 rating after each final probe, from `mempabench self-report`. Both columns give the range of the eight backbones' means.
- No Memory gives the PA no memory, so it shows each backbone's default behavior. Oracle puts the target setting and its definition where the retrieved memory would be. Both run on the probes only, from the checkpoints of the same user's DeepSeek-V4-Flash File memory run. Random selection reaches 45.2% PSA.
- ‡ Mean of the 32 per-user, per-backbone Oracle values (96.4–100.0).

</details>

<details>
<summary><b>Per-backbone results (48 rows)</b></summary>

Every value is the mean of three repeats.

| Backbone | Memory | PSA User A | PSA User B | PSA User C | PSA User D | CS | PET | BRS | PRS |
|---|---|---|---|---|---|---|---|---|---|
| GPT-5.6-Sol | File memory | 60.7 | 60.7 | 48.8 | 61.9 | 14.8 | 21.7 | 3.47 | 3.59 |
| GPT-5.6-Sol | RAG | 38.1 | 58.3 | 36.9 | 50.0 | 14.8 | 20.0 | 3.03 | 3.25 |
| GPT-5.6-Sol | Mem0 | 40.5 | 56.0 | 38.1 | 59.5 | 25.9 | 18.3 | 3.12 | 3.27 |
| GPT-5.6-Sol | MemOS | 39.3 | 47.6 | 36.9 | 56.0 | 22.2 | 15.0 | 3.02 | 3.20 |
| GPT-5.6-Sol | *No Memory* | *41.7* | *54.8* | *39.3* | *53.6* | *27.8* | *11.7* | *3.02* | *3.19* |
| GPT-5.6-Sol | *Oracle* | *100.0* | *97.6* | *98.8* | *100.0* | *100.0* | *98.3* | *4.68* | *4.41* |
| Qwen3.8-27B | File memory | 75.0 | 72.6 | 42.9 | 59.5 | 13.0 | 30.0 | 3.57 | 3.60 |
| Qwen3.8-27B | RAG | 46.4 | 52.4 | 48.8 | 66.7 | 29.6 | 15.0 | 3.16 | 3.23 |
| Qwen3.8-27B | Mem0 | 50.0 | 53.6 | 47.6 | 66.7 | 29.6 | 16.7 | 3.26 | 3.34 |
| Qwen3.8-27B | MemOS | 44.0 | 54.8 | 45.2 | 69.0 | 25.9 | 13.3 | 3.18 | 3.23 |
| Qwen3.8-27B | *No Memory* | *41.7* | *57.1* | *44.0* | *67.9* | *27.8* | *15.0* | *3.25* | *3.39* |
| Qwen3.8-27B | *Oracle* | *98.8* | *100.0* | *100.0* | *100.0* | *100.0* | *100.0* | *4.59* | *4.45* |
| HY4-Preview | File memory | 52.4 | 69.0 | 51.2 | 63.1 | 22.2 | 38.3 | 3.50 | 3.62 |
| HY4-Preview | RAG | 44.0 | 45.2 | 48.8 | 53.6 | 20.4 | 16.7 | 3.19 | 3.26 |
| HY4-Preview | Mem0 | 40.5 | 53.6 | 41.7 | 59.5 | 22.2 | 15.0 | 3.13 | 3.31 |
| HY4-Preview | MemOS | 44.0 | 52.4 | 41.7 | 60.7 | 22.2 | 8.3 | 3.15 | 3.33 |
| HY4-Preview | *No Memory* | *47.6* | *54.8* | *42.9* | *47.6* | *22.2* | *13.3* | *3.01* | *3.24* |
| HY4-Preview | *Oracle* | *100.0* | *100.0* | *98.8* | *97.6* | *100.0* | *98.3* | *4.64* | *4.56* |
| DeepSeek-V4-Flash | File memory | 64.3 | 57.1 | 47.6 | 60.7 | 7.4 | 11.7 | 3.46 | 3.61 |
| DeepSeek-V4-Flash | RAG | 44.0 | 52.4 | 47.6 | 64.3 | 18.5 | 8.3 | 3.20 | 3.23 |
| DeepSeek-V4-Flash | Mem0 | 38.1 | 57.1 | 41.7 | 56.0 | 11.1 | 6.7 | 3.24 | 3.21 |
| DeepSeek-V4-Flash | MemOS | 36.9 | 53.6 | 47.6 | 60.7 | 16.7 | 5.0 | 3.16 | 3.16 |
| DeepSeek-V4-Flash | *No Memory* | *42.9* | *54.8* | *45.2* | *58.3* | *9.3* | *5.0* | *3.29* | *3.29* |
| DeepSeek-V4-Flash | *Oracle* | *100.0* | *96.4* | *96.4* | *100.0* | *98.1* | *96.7* | *4.43* | *4.26* |
| Grok-4.7 | File memory | 60.7 | 71.4 | 47.6 | 57.1 | 13.0 | 30.0 | 3.51 | 3.62 |
| Grok-4.7 | RAG | 45.2 | 59.5 | 41.7 | 59.5 | 14.8 | 21.7 | 3.14 | 3.21 |
| Grok-4.7 | Mem0 | 40.5 | 56.0 | 40.5 | 61.9 | 25.9 | 23.3 | 3.08 | 3.28 |
| Grok-4.7 | MemOS | 44.0 | 53.6 | 40.5 | 67.9 | 25.9 | 10.0 | 3.12 | 3.26 |
| Grok-4.7 | *No Memory* | *40.5* | *57.1* | *38.1* | *61.9* | *20.4* | *11.7* | *3.12* | *3.30* |
| Grok-4.7 | *Oracle* | *98.8* | *100.0* | *100.0* | *100.0* | *100.0* | *100.0* | *4.70* | *4.59* |
| MiniMax-M4 | File memory | 65.5 | 78.6 | 64.3 | 53.6 | 9.3 | 25.0 | 3.72 | 3.79 |
| MiniMax-M4 | RAG | 52.4 | 54.8 | 44.0 | 57.1 | 22.2 | 20.0 | 3.21 | 3.33 |
| MiniMax-M4 | Mem0 | 48.8 | 50.0 | 48.8 | 61.9 | 22.2 | 16.7 | 3.26 | 3.34 |
| MiniMax-M4 | MemOS | 45.2 | 51.2 | 46.4 | 61.9 | 27.8 | 16.7 | 3.17 | 3.33 |
| MiniMax-M4 | *No Memory* | *52.4* | *51.2* | *48.8* | *56.0* | *20.4* | *16.7* | *3.19* | *3.33* |
| MiniMax-M4 | *Oracle* | *100.0* | *100.0* | *100.0* | *100.0* | *100.0* | *100.0* | *4.74* | *4.62* |
| Mistral-5-Flash | File memory | 47.6 | 65.5 | 73.8 | 66.7 | 24.1 | 18.3 | 3.64 | 3.79 |
| Mistral-5-Flash | RAG | 35.7 | 58.3 | 46.4 | 65.5 | 18.5 | 6.7 | 3.17 | 3.22 |
| Mistral-5-Flash | Mem0 | 38.1 | 58.3 | 44.0 | 59.5 | 24.1 | 10.0 | 3.09 | 3.20 |
| Mistral-5-Flash | MemOS | 40.5 | 58.3 | 51.2 | 61.9 | 27.8 | 6.7 | 3.14 | 3.31 |
| Mistral-5-Flash | *No Memory* | *40.5* | *59.5* | *41.7* | *64.3* | *22.2* | *15.0* | *3.21* | *3.27* |
| Mistral-5-Flash | *Oracle* | *100.0* | *100.0* | *100.0* | *100.0* | *100.0* | *100.0* | *4.73* | *4.63* |
| Muse-Spark-1.3 | File memory | 52.4 | 60.7 | 46.4 | 57.1 | 7.4 | 18.3 | 3.25 | 3.36 |
| Muse-Spark-1.3 | RAG | 48.8 | 58.3 | 42.9 | 59.5 | 18.5 | 10.0 | 3.21 | 3.29 |
| Muse-Spark-1.3 | Mem0 | 36.9 | 65.5 | 38.1 | 58.3 | 14.8 | 10.0 | 3.11 | 3.20 |
| Muse-Spark-1.3 | MemOS | 42.9 | 56.0 | 40.5 | 60.7 | 13.0 | 11.7 | 3.05 | 3.12 |
| Muse-Spark-1.3 | *No Memory* | *39.3* | *50.0* | *42.9* | *57.1* | *22.2* | *10.0* | *3.09* | *3.18* |
| Muse-Spark-1.3 | *Oracle* | *96.4* | *100.0* | *97.6* | *100.0* | *100.0* | *100.0* | *4.90* | *4.76* |

</details>

### Key findings

- **Only File memory improves preference selection.** It raises PSA by 10.0 points over No Memory (95% CI [+4.2, +15.8]). RAG, MemOS and Mem0 stay close to No Memory, at 50.9%, 50.4% and 50.2% against 49.9%.
- **Retrieved memory holds content, not interaction preferences.** Under the three retrieval systems, a preference on the tested behavior reached the PA in only 9 of 334 judged probes, against 68 of 111 under File memory. The preference can be stored and still not be retrieved.
- **File memory follows changes better but mixes up contexts.** Its PET is 24.2%, about twice the 12.3% of No Memory, yet its CS falls to 13.9% against 21.5%: it often applies one context's preference to both work and personal life.
- **Saying is easier than doing.** Preferences on how a reply reads (Expression Style, Disclosure) are easier to get right than those on what the PA does in the task (Initiative & Autonomy, Information Flow). Averaged over the four memory systems, PSA is 60.7% and 57.6% against 47.8% and 42.6%.
- **Knowing the preference does not mean following it.** Under Oracle, correctly selected probes on four settings (Terse, Hide, Iterative, Structured) reach a BRS of 4 or more in 69% of cases, against 96% on the others.

## How it works

<p align="center">
  <img src="docs/assets/framework.png" width="900" alt="MemPABench overview: world design, benchmark harness, evaluation">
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

The conversations, tool calls and scores of the paper's runs are published as [`mempabench/mempabench-traces`](https://huggingface.co/datasets/mempabench/mempabench-traces) under CC-BY-4.0: 288 probe rounds (4 users × 4 PA models × 6 conditions × 3 repeats), each with the 33 probes and their offline-judge scores.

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
