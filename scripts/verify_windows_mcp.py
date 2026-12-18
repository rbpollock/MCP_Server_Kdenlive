"""Exercise the installed MCP server against the real Windows Kdenlive bundle.

Run from the repository root with:
    uv run python scripts/verify_windows_mcp.py

Creates only disposable files below build/windows-verification.
"""

from __future__ import annotations

import asyncio
import json
import os
import time
from pathlib import Path

from mcp import ClientSession, StdioServerParameters
from mcp.client.stdio import stdio_client


REPO = Path(__file__).resolve().parents[1]
WORK = REPO / "build" / "windows-verification"


def decode(result) -> dict:
    if result.isError:
        raise RuntimeError(f"MCP tool error: {result.content}")
    text = next((item.text for item in result.content if hasattr(item, "text")), None)
    if text is None:
        raise RuntimeError(f"Tool returned no text payload: {result}")
    payload = json.loads(text)
    if not payload.get("success"):
        raise RuntimeError(json.dumps(payload, indent=2))
    return payload


async def call(session: ClientSession, tool_name: str, **arguments) -> dict:
    return decode(await session.call_tool(tool_name, arguments))


async def _wait_for_active_render(
    session: ClientSession, job_id: str, *, timeout_seconds: float = 30.0
) -> dict:
    """Return only after melt reports progress while its process is still running."""
    deadline = time.monotonic() + timeout_seconds
    while True:
        status = (await call(session, "poll_render_status", job_id=job_id))["job"]
        if status["status"] != "running":
            raise AssertionError(
                f"Render finished before cancellation could be verified: {status}"
            )
        if status.get("current_frame") is not None:
            return status
        if time.monotonic() >= deadline:
            raise TimeoutError(f"Render did not report active progress: {status}")
        await asyncio.sleep(0.1)


async def main() -> None:
    WORK.mkdir(parents=True, exist_ok=True)
    environment = dict(os.environ)
    for name in (
        "KDENLIVE_MCP_KDENLIVE",
        "KDENLIVE_MCP_MELT",
        "KDENLIVE_MCP_FFMPEG",
        "KDENLIVE_MCP_FFPROBE",
        "KDENLIVE_MCP_EFFECTS_DIR",
    ):
        environment.pop(name, None)
    for suffix in ("workspace", "cache", "snapshots", "assets", "logs"):
        environment[f"KDENLIVE_MCP_{suffix.upper()}"] = str(WORK / suffix)
    environment["PYTHONIOENCODING"] = "utf-8"
    environment["PYTHONUTF8"] = "1"

    parameters = StdioServerParameters(
        command=str(REPO / ".venv" / "Scripts" / "kdenlive-mcp.exe"),
        args=[],
        env=environment,
    )
    async with stdio_client(parameters) as (read, write):
        async with ClientSession(read, write) as session:
            await session.initialize()
            listed = await session.list_tools()
            tool_names = [tool.name for tool in listed.tools]
            required = {
                "get_kdenlive_capabilities", "create_project", "add_clip",
                "save_project_as", "start_render", "poll_render_status", "cancel_render",
            }
            missing = sorted(required - set(tool_names))
            if missing:
                raise AssertionError(f"Missing required tools: {missing}")

            capabilities = (await call(session, "get_kdenlive_capabilities"))["capabilities"]
            for key in ("kdenlive_available", "ffmpeg_available", "ffprobe_available", "melt_available"):
                if not capabilities[key]:
                    raise AssertionError(f"Capability {key} is false: {capabilities}")
            if capabilities["effect_count"] <= 50 or capabilities["transition_count"] <= 20:
                raise AssertionError(f"Real XML catalogs were not discovered: {capabilities}")

            created = await call(session, "create_project", name="Windows MCP verification", resolution="720p", fps="30")
            project_id = created["project"]["id"]
            info = await call(session, "get_project_info", project_id=project_id)
            track_id = info["project"]["sequences"][0]["video_tracks"][0]["id"]
            await call(
                session, "add_clip", project_id=project_id, track_id=track_id,
                position=0.0, source_in=0.0, source_out=120.0,
                clip_type="color", name="Verification color clip",
            )
            saved = await call(session, "save_project_as", project_id=project_id, new_path="verification.kdenlive")
            if not Path(saved["path"]).is_file():
                raise AssertionError(f"Project was not saved: {saved}")

            started = await call(
                session, "start_render", project_id=project_id,
                output_path="verification.mp4", end_seconds=1.0, width=320, height=180,
            )
            job_id = started["job"]["id"]
            deadline = time.monotonic() + 120
            while True:
                status = (await call(session, "poll_render_status", job_id=job_id))["job"]
                if status["status"] != "running":
                    break
                if time.monotonic() >= deadline:
                    raise TimeoutError(f"Render did not finish: {status}")
                await asyncio.sleep(0.5)
            if status["status"] != "completed":
                raise AssertionError(f"Real melt render failed: {status}")
            output = Path(status["output_path"])
            if not output.is_file() or output.stat().st_size <= 0:
                raise AssertionError(f"Render output is missing or empty: {status}")

            cancelled_start = await call(
                session, "start_render", project_id=project_id,
                output_path="cancelled.mp4", width=1920, height=1080,
            )
            cancel_id = cancelled_start["job"]["id"]
            active = await _wait_for_active_render(session, cancel_id)
            cancelled = (await call(session, "cancel_render", job_id=cancel_id))["job"]
            if cancelled["status"] != "cancelled" or Path(cancelled["output_path"]).exists():
                raise AssertionError(f"Cancellation did not clean up the render: {cancelled}")
            await call(session, "close_project", project_id=project_id)

            print(json.dumps({
                "tool_count": len(tool_names),
                "capabilities": {
                    key: capabilities[key] for key in (
                        "kdenlive_version", "ffmpeg_version", "melt_version",
                        "effect_count", "transition_count",
                    )
                },
                "project": saved["path"],
                "render": str(output),
                "render_status": status["status"],
                "render_duration_seconds": status["output_duration"],
                "render_size_bytes": status["output_size_bytes"],
                "cancel_observed_frame": active["current_frame"],
                "cancel_status": cancelled["status"],
            }, indent=2))


if __name__ == "__main__":
    asyncio.run(main())
