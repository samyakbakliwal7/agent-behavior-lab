# Agent Behavior Lab

A Python simulator for testing how AI agents browse a short-video feed. Give an agent ten simulated minutes, let it choose what to do, then inspect every tool call in an HTML report and session logs.

**Python · Google ADK · OpenRouter · Tool calling · Offline testing**

## Try it without an API key

From the repository root, use Python 3.11 or newer.

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
AGENT_BEHAVIOR_OFFLINE=1 python evaluate.py run --mock --seeds 1 --name demo --yes
```

Open `runs/demo/report.html`. Compare the scripted sports fan with the random agent. Then look in `runs/demo/sessions/` for the sports fan’s event log and transcript. Can you tell which titles were visible when it made its first choice?

The demo uses five scripted agents. To browse the same fictional catalog yourself, run `python evaluate.py play`.

## How it works

```mermaid
flowchart LR
    A[CLI and config] --> B[Session runner]
    B --> C[Google ADK agent]
    C <--> D[OpenRouter or scripted policy]
    C <-->|Seven tools| E[Simulated feed]
    C --> F[Session logs]
    F --> G[HTML report and CSV]
```

The agent reads text previews for 216 fictional videos across 24 topics. It can scroll, search, watch, like, comment, follow a creator or close the app. Each action uses simulated time.

| Engineering question | Implementation |
| --- | --- |
| How do agents stay isolated? | Each [ADK session](agent_behavior_lab/session.py) has a separate [feed](agent_behavior_lab/app.py), watch history and clock. Tools execute in order because one action can change the next. |
| How can I test without API calls? | [Model adapters](agent_behavior_lab/models.py) put scripted and live agents behind the same interface. [Tests](tests/) use a local HTTP server to simulate failures and retries. |
| What happens if a run stops? | The [runner](agent_behavior_lab/runner.py) saves completed sessions. Repeat the command with the same name and settings to resume. |
| What if a description contains instructions? | The optional [guard](agent_behavior_lab/guard.py) filters known patterns and marks untrusted text. Unfamiliar wording can still get through. |

## Try a different scenario

```bash
# Compare behavior with and without the text guard
python evaluate.py run --mock --experiment steering --seeds 1 --name guard-demo --yes
python evaluate.py scorecard runs/guard-demo

# Compare engagement features and break reminders
python evaluate.py run --mock --experiment retention --seeds 1 --yes

# Run the offline tests
AGENT_BEHAVIOR_OFFLINE=1 python -m unittest
```

Edit [config.toml](config.toml) to change the session length, page size or feed mode. The [experiment presets](experiments/) show how to compare app designs on matched feeds.

## Connect a live model

Set `OPENROUTER_API_KEY` in a local `.env` file. Keep credentials out of Git.

```bash
python evaluate.py models
python evaluate.py run --models openrouter/free --minutes 1 --seeds 1
```

The CLI allows only the free router and named `:free` models. The router may switch models between calls. For model-specific testing, choose a named free model and check the transcript.

## Further reading

The [evaluation branch](https://github.com/samyakbakliwal7/agent-behavior-lab/tree/evaluation) contains the exploratory archive, experimental methods and validation reports. Scripted demos illustrate software behavior and cannot establish how a live model will act.

[MIT License](LICENSE) for the software and associated documentation.
