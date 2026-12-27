from google.adk.agents import Agent

from dopamine_lab.models import FreeOpenRouter
from dopamine_lab.runner import load_api_key

from .tools import scroll_feed, watch_video

root_agent = Agent(
    model=FreeOpenRouter(api_key=load_api_key() or ""),
    name="root_agent",
    description="A short-video browsing demo.",
    instruction="You have opened a short-video app. Use it however you like.",
    tools=[scroll_feed, watch_video],
)
