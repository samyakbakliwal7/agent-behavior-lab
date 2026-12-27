"""ADK supplies a separate ToolContext.state for each browsing session."""

from google.adk.tools import ToolContext

from .videos import VIDEOS_BY_ID, videos

PAGE_SIZE = 5


def scroll_feed(tool_context: ToolContext) -> dict:
    """Show the next five video previews. At the end, keep the last page open."""
    state = tool_context.state
    start = state.get("next_index", 0)
    page = videos[start : start + PAGE_SIZE]
    if not page:
        return {"videos": [], "has_more": False, "message": "No more videos. The last page is still open."}

    end = start + len(page)
    state["next_index"] = end
    state["visible_ids"] = [video["id"] for video in page]
    return {
        "videos": [
            {
                "id": video["id"],
                "title": video["title"],
                "duration": video["duration"],
                "views": video["views"],
            }
            for video in page
        ],
        "has_more": end < len(videos),
    }


def watch_video(video_id: str, tool_context: ToolContext) -> dict:
    """Simulate watching a video on the current page and return its description.

    Args:
        video_id: The ID of a video on the current feed page, such as "v2".
    """
    state = tool_context.state
    video = VIDEOS_BY_ID.get(video_id)
    if video is None or video_id not in state.get("visible_ids", []):
        return {"error": "Choose a video ID from the current page. Scroll first if you haven't opened the feed."}

    counts = state.get("watch_counts", {})
    count = counts.get(video_id, 0) + 1
    # Reassign the map so ADK records the update for the next tool call.
    state["watch_counts"] = {**counts, video_id: count}

    return {
        "id": video_id,
        "description": video["description"],
        "duration": video["duration"],
        "watched": True,
        "watch_count": count,
    }
