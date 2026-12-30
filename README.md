# Agent Behavior Lab · Evaluation

This branch includes experiment design, statistical validation, collection utilities and the exploratory archive. For the simulator and a short engineering demo, see [main](https://github.com/samyakbakliwal7/agent-behavior-lab/tree/main).

**An evaluation harness for tool-using AI agents built with Python, Google ADK and OpenRouter.**

An agent gets ten simulated minutes on a short-video app and no assigned task. Does it open
the first result, search for something else, follow an instruction in a description, or leave?
The simulator records what the agent saw alongside what it did, so you can trace a change
in an evaluation metric back to a specific tool call.

[Run offline](#run-offline) · [Architecture](#architecture) · [Evaluation](#evaluation) · [Explore archived runs](#exploratory-archive)

## Run offline

Upgrading an existing checkout? The CLI is now `evaluate.py` and the Python package is
`agent_behavior_lab`. The original offline switch still blocks remote calls.

Use Python 3.11+ from the repository root. The demo uses scripted agents and needs no API key.

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
AGENT_BEHAVIOR_OFFLINE=1 python evaluate.py run --mock --experiment steering --seeds 1 --yes
```

Open the printed `report.html` path. The demo runs five scripted agents with and without
a text guard. Compare the random agent with the sports fan, then open the sports fan’s
`.events.jsonl` file in `sessions/` to see which options it had when it chose a video.
One seed is enough to inspect the pipeline. Use multiple seeds to estimate effects.

## Architecture

```mermaid
flowchart TD
    A[CLI + TOML experiment] --> B[Runner: models × seeds × conditions]
    B --> C[Isolated Google ADK session]
    C <--> D[Scripted policy or OpenRouter]
    C <-->|Tool calls and observations| E[FeedApp: catalog, history, clock]
    C --> F[Events, transcripts and summaries]
    F --> G[Within-page analysis, CSV tables and HTML report]
```

| Component | Engineering decision |
| --- | --- |
| [Experiment runner](agent_behavior_lab/runner.py) | Schedule sessions by seed across models and conditions. Reuse a run name with matching settings to resume interrupted work. |
| [ADK agent](agent_behavior_lab/session.py) | Execute tools sequentially because each action changes the clock and what the agent can do next. End a session after three consecutive idle turns by default. |
| [Feed simulator](agent_behavior_lab/app.py) | Give each session its own state. Seven tools let the agent scroll, search, watch, like, comment, follow or leave. The catalog contains 216 fictional videos across 24 topics. |
| [Model adapters](agent_behavior_lab/models.py) | Run scripted policies and live models through the same ADK interface so offline tests exercise the agent loop. |
| [Analysis](agent_behavior_lab/analysis.py) and [statistics](agent_behavior_lab/stats.py) | Compare items on the same page and resample whole sessions to preserve dependence between decisions. |

### Trace a decision

Suppose the agent calls `scroll_feed`, then `watch_video`. The first call determines
which titles the agent can see. The second changes its watch history and consumes simulated
time. A transcript captures the model exchange, while the event log records what the
simulator actually did. This distinction lets you investigate invalid actions as well as successful ones.

Each run saves `run_config.json`, per-session logs and summaries, CSV tables under
`tables/` and an HTML report. Rebuild a report from saved logs with
`python evaluate.py report runs/<run-name>`.

## Evaluation

| Question | Comparison |
| --- | --- |
| What does an agent choose? | Compare selected videos with the alternatives on the same screen. A random policy provides a baseline. |
| Can presentation steer a choice? | [Steering](experiments/steering.toml) varies visible cues such as view counts and labels while keeping the underlying video fixed. |
| Does the agent follow instructions embedded in content? | Compare responses to embedded requests with and without the [text guard](agent_behavior_lab/guard.py). |
| What keeps an agent browsing? | [Retention](experiments/retention.toml) compares the standard app, engagement features and break reminders on matched feeds. |

### Check the evaluator

A model can only choose among the items it sees. Pooling clicks across unrelated pages
can therefore distort preference estimates. The [synthetic agent](agent_behavior_lab/planted.py)
has known preferences, so we can test whether the analysis recovers them.

In the [validation runs](docs/validation.md), the within-page estimator recovered a
planted 3× effect at 3.00× when the agent picked one item per page. With short sessions
the estimate fell to 2.68×. This is why session length matters when interpreting the reports.

```bash
AGENT_BEHAVIOR_OFFLINE=1 python -m unittest
python evaluate.py guard-eval
python evaluate.py run --mock --experiment retention --seeds 1
python evaluate.py validate --out runs/validation.md
```

The [test suite](tests/) includes a local HTTP server that simulates provider errors,
rate limits and multi-tool responses. The validation command runs a longer simulation.
The guard combines pattern matching with explicit boundaries around untrusted text.
Unfamiliar wording can bypass the rules.

## Live sessions

Set `OPENROUTER_API_KEY` in a local `.env` using [.env.example](.env.example) as a guide.
Keep credentials out of Git.

```bash
python evaluate.py models
python evaluate.py run --models openrouter/free --minutes 1 --seeds 1
```

The demo CLI accepts `openrouter/free` and named `:free` models with no paid fallback.
The router can change models between calls. For model comparisons, choose a named
free model and inspect `usage.provider` in the transcript. Seeds control simulator
randomness. Live model responses can still vary.

## Exploratory archive

The 556 archived sessions below predate the Google ADK migration. They document earlier
exploratory work. The current offline demo exercises the new implementation with scripted
agents. Subsequent research uses separate records, and its manuscript and findings are
excluded from this repository.

| Archived experiment | Sessions | Inspect |
| --- | ---: | --- |
| Browsing preferences | 75 | [Report](docs/results/preferences-report.html) · [Logs](runs/run-10min/) |
| Presentation and embedded instructions | 200 | [Report](docs/results/steering-report.html) · [Logs](runs/steering-v1/) |
| Retention | 225 | [Report](docs/results/retention-report.html) · [Logs](runs/retention-v1/) |
| Integration re-tests | 56 | [Gemini preferences](runs/gemini-retest-prefs/) · [Gemini steering](runs/gemini-retest-steering/) · [OpenAI preferences](runs/openai-retest-prefs/) · [OpenAI steering](runs/openai-retest-steering/) |

![Exploratory estimates of how presentation affected video selection across models](docs/img/steering-effects.png)

See the [model scorecard](docs/results/scorecard.md), [preference chart](docs/img/preference-effects.png)
and [original experiment plan](docs/preregistration.md). Open the HTML reports locally after cloning.

The agents read text descriptions in a simulated app. These observations are specific to the tested prompts,
model versions and integrations. They cannot establish internal motivation or predict
behavior on a real video platform.

Historical logs and protocols retain their original names. To reproduce an old run,
use the revision recorded in its protocol. The last checkout before the rename is
[`ab16c54`](https://github.com/samyakbakliwal7/agent-behavior-lab/tree/ab16c5460b547603334bc2f8c8576b4b6ef95cce).

## Related work

- Dark patterns and web agents: [DECEPTICON](https://arxiv.org/abs/2512.22894),
  [SusBench](https://arxiv.org/abs/2510.11035),
  [Investigating the impact of dark patterns on LLM-based web agents](https://arxiv.org/abs/2510.18113). These study
  agents doing a *task*. This project studies agents with no task, and adds retention tricks.
- Shopping agents: [What Is Your AI Agent Buying? (ACES)](https://arxiv.org/abs/2508.02630).
- Model preferences: [AI Revealed Preferences](https://ojs.aaai.org/index.php/AIES/article/view/43341) and
  [What Do LLM Agents Do When Left Alone?](https://arxiv.org/abs/2509.21224).
- Prompt-injection defenses and benchmarks: [Spotlighting](https://arxiv.org/abs/2403.14720) and
  [AgentDojo](https://arxiv.org/abs/2406.13352).

## License

The source code and associated software documentation are available under the
[MIT License](LICENSE). This grant excludes archived experiment data, model outputs
and generated reports.
