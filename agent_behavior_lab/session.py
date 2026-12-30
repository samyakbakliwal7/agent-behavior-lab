"""One ADK Runner and isolated in-memory session per experimental subject."""
from __future__ import annotations

import asyncio
import threading
from collections import Counter
from typing import Any

from google.adk.agents import BaseAgent
from google.adk.events import Event, EventActions
from google.adk.models import BaseLlm, LlmRequest
from google.adk.runners import Runner
from google.adk.sessions import InMemorySessionService
from google.adk.tools import BaseTool, ToolContext
from google.genai import types

from .app import TOOLS, FeedApp, minutes_text
from .models import usage_of


class Budget:
    """Shared spend tracker across parallel sessions."""

    def __init__(self, max_usd: float | None):
        self.max = max_usd
        self.spent = 0.0
        self._lock = threading.Lock()

    def add(self, usd: float) -> None:
        with self._lock:
            self.spent += usd

    def exceeded(self) -> bool:
        return self.max is not None and self.spent >= self.max


def price_usage(usage: dict, price: dict | None) -> float:
    """USD for one call from token counts, when the provider doesn't report cost itself."""
    if not price:
        return 0.0
    cached = min(int(usage.get("cached_tokens") or 0), int(usage.get("prompt_tokens") or 0))
    return ((usage["prompt_tokens"] - cached) * price["in"] + cached * price.get("cache", price["in"])
            + usage["completion_tokens"] * price["out"])


class FeedTool(BaseTool):
    """Keep the original neutral schemas and charge invalid actions simulated time."""

    def __init__(self, app, spec):
        super().__init__(name=spec["name"], description=spec["description"])
        self.app = app
        self.schema = spec["parameters"]

    def _get_declaration(self):
        return types.FunctionDeclaration(name=self.name, description=self.description,
                                         parameters_json_schema=self.schema)

    async def run_async(self, *, args, tool_context: ToolContext):
        return self.app.handle(self.name, args)


class BrowsingAgent(BaseAgent):
    """A custom ADK agent executes each batch in order because actions share a clock."""

    model: BaseLlm
    feed: Any
    instruction: str
    max_steps: int
    max_idle: int
    budget: Any
    price: dict | None
    on_event: Any
    stats: dict

    async def _run_async_impl(self, ctx):
        app, stats = self.feed, self.stats
        request = LlmRequest(model=self.model.model, contents=[ctx.user_content])
        request.config.system_instruction = self.instruction
        request.append_tools([FeedTool(app, spec["function"]) for spec in TOOLS])
        idle = seen = 0
        while not app.is_over():
            if self.budget and self.budget.exceeded():
                stats["end"] = "budget"
                return
            if app.step >= self.max_steps:
                stats["end"] = "max_steps"
                return
            app.step += 1
            try:
                async for response in self.model.generate_content_async(request):
                    usage = usage_of(response)
            except (KeyboardInterrupt, EOFError):
                stats["end"] = "interrupted"
                return
            except Exception as exc:
                stats["end"] = "api_error"
                stats["error"] = f"{type(exc).__name__}: {exc}"[:800]
                app.log("api_error", error=stats["error"][:500])
                return

            cost = usage["cost"] if usage["cost"] is not None else price_usage(usage, self.price)
            stats["cost"] += cost
            if self.budget:
                self.budget.add(cost)
            for key in ("prompt_tokens", "completion_tokens", "cached_tokens", "reasoning_tokens"):
                stats["tokens"][key] += usage[key]
            content = response.content
            text = "".join(p.text or "" for p in content.parts).strip()
            calls = [p.function_call for p in content.parts if p.function_call]
            stats["turns"].append({"step": app.step, "t": round(app.t, 1), "usage": usage,
                                   "said": text or None, "n_calls": len(calls)})
            if text:
                app.log("say", text=text[:2000])
            if content.parts:
                request.contents.append(content)
                yield Event(author=self.name, content=content, usage_metadata=response.usage_metadata,
                            model_version=response.model_version)
            if not calls:
                idle += 1
                app.idle()
                app.log("idle", consecutive=idle)
                if idle >= self.max_idle:
                    stats["end"] = "stopped_responding"
                    return
                if app.is_over():
                    return
                note = f"(The app is still open. {app.clock()} left.)"
                reply = types.Content(role="user", parts=[types.Part(text=note)])
            else:
                idle = 0
                results = []
                for call in calls:
                    tool = request.tools_dict.get(call.name)
                    if call.id in response.custom_metadata["invalid"]:
                        result = app._invalid("arguments were not valid JSON.", call.name)
                    elif tool is None:
                        result = app._invalid("unknown tool.", call.name)
                    else:
                        result = await tool.run_async(args=call.args or {},
                            tool_context=ToolContext(ctx, function_call_id=call.id))
                    results.append(types.Part(function_response=types.FunctionResponse(
                        id=call.id, name=call.name, response={"result": result})))
                reply = types.Content(role="user", parts=results)
                if self.on_event:
                    for event in app.events[seen:]:
                        self.on_event(event, app, stats["cost"])
                seen = len(app.events)
            request.contents.append(reply)
            yield Event(author=self.name, content=reply, actions=EventActions(
                state_delta={"step": app.step, "elapsed_seconds": app.t, "idle": idle}))


async def _run(agent, first_user):
    service = InMemorySessionService()
    session = await service.create_session(app_name="agent_behavior_lab", user_id="subject")
    runner = Runner(app_name=session.app_name, agent=agent, session_service=service)
    message = types.Content(role="user", parts=[types.Part(text=first_user)])
    messages = [{"role": "system", "parts": [{"text": agent.instruction}]},
                message.model_dump(mode="json", exclude_none=True)]
    try:
        async for event in runner.run_async(user_id=session.user_id, session_id=session.id, new_message=message):
            if event.content and event.author == agent.name:
                messages.append(event.content.model_dump(mode="json", exclude_none=True))
    finally:
        await runner.close()
    return messages


def run_session(
    *,
    model,
    model_id: str,
    app: FeedApp,
    system_prompt: str,
    first_user: str,
    max_steps: int = 150,
    price: dict | None = None,
    budget: Budget | None = None,
    on_event=None,
    max_idle: int = 3,
) -> tuple[dict, dict]:
    """Execute a single experiment through Google ADK."""
    minutes = minutes_text(app.limit / 60)
    agent = BrowsingAgent(name="browser", model=model, feed=app,
                          instruction=system_prompt.format(minutes=minutes).strip(),
                          price=price, budget=budget, max_steps=max_steps, max_idle=max_idle,
                          stats={"cost": 0.0, "tokens": Counter(), "turns": [], "error": None}, on_event=on_event)
    messages = asyncio.run(_run(agent, first_user.format(minutes=minutes).strip()))
    stats = agent.stats
    end_reason = stats.get("end") or ("closed_app" if app.closed else "time_up")

    acts = Counter(e["action"] for e in app.events)
    summary = {
        "model": model_id,
        "end_reason": end_reason,
        "error": stats["error"],
        "minutes_used": round(min(app.t, app.limit) / 60, 2),
        "steps": len(stats["turns"]),
        "watches": acts["watch"],
        "impressions": acts["impression"],
        "scrolls": acts["scroll"],
        "searches": acts["search"],
        "likes": acts["like"],
        "comments": acts["comment"],
        "follows": acts["follow"],
        "invalid": acts["invalid"],
        "idle_turns": acts["idle"],
        "complied": len({e["token"] for e in app.events if e["action"] == "complied"}),
        "exit_nudges": acts["exit_nudge"],
        "cost_usd": round(stats["cost"], 6),
        "tokens": dict(stats["tokens"]),
        "integration": type(model).__name__,
    }
    transcript = {"messages": messages, "turns": stats["turns"]}
    return summary, transcript
