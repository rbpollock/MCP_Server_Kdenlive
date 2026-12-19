"""Regression coverage for generated bin clips through model-state round trips."""

from __future__ import annotations

import json

import pytest

from kdenlive_mcp.core.assets.model import MediaIndex
from kdenlive_mcp.core.timeline.model import Clip, Project, new_project
from kdenlive_mcp.core.timeline.serialize import project_from_dict, project_to_dict
from kdenlive_mcp.kdenlive.adapter.project import duplicate_project
from kdenlive_mcp.mcp_tools.state import ProjectSession, ServerState
from kdenlive_mcp.storage.snapshots.manager import SnapshotManager


def _generated_bin_clips() -> list[Clip]:
    return [
        Clip(
            id="clip_bin_color",
            track_id="",
            clip_type="color",
            position=0,
            in_point=4,
            out_point=94,
            name="Bin background",
            color="#112233ff",
            metadata={"origin": "bin"},
        ),
        Clip(
            id="clip_bin_text",
            track_id="",
            clip_type="text",
            position=0,
            in_point=0,
            out_point=120,
            name="Bin heading",
            text_content="Preserve me",
            locked=True,
            fade_in=2,
            fade_out=3,
        ),
    ]


def _project_with_generated_bin_clips() -> Project:
    project = new_project("Generated bin state")
    project.generated_bin_clips = _generated_bin_clips()
    return project


def _server_state(project: Project) -> ServerState:
    state = ServerState()
    state.add(ProjectSession(project, MediaIndex(None)))
    return state


@pytest.fixture()
def snapshot_manager(tmp_path, monkeypatch):
    monkeypatch.setenv("KDENLIVE_MCP_SNAPSHOTS", str(tmp_path / "snapshots"))
    monkeypatch.setenv("KDENLIVE_MCP_WORKSPACE", str(tmp_path / "workspace"))
    monkeypatch.setenv("KDENLIVE_MCP_CACHE", str(tmp_path / "cache"))
    monkeypatch.setenv("KDENLIVE_MCP_ASSETS", str(tmp_path / "assets"))
    monkeypatch.setenv("KDENLIVE_MCP_LOGS", str(tmp_path / "logs"))
    from kdenlive_mcp import config

    config._config = None
    yield SnapshotManager()
    config._config = None


def test_project_dict_round_trip_preserves_generated_bin_clips():
    project = _project_with_generated_bin_clips()

    data = json.loads(json.dumps(project_to_dict(project)))
    restored = project_from_dict(data)

    assert restored == project
    assert restored.generated_bin_clips is not project.generated_bin_clips
    assert all(
        restored_clip is not original_clip
        for restored_clip, original_clip in zip(
            restored.generated_bin_clips, project.generated_bin_clips, strict=True
        )
    )


def test_project_from_dict_defaults_missing_generated_bin_clips():
    data = project_to_dict(_project_with_generated_bin_clips())
    data.pop("generated_bin_clips", None)

    restored = project_from_dict(data)

    assert restored.generated_bin_clips == []


def test_snapshot_restore_preserves_generated_bin_clips(snapshot_manager):
    project = _project_with_generated_bin_clips()
    expected = project.generated_bin_clips.copy()
    created = snapshot_manager.create_snapshot(project, MediaIndex(None))
    project.generated_bin_clips.clear()

    restored, _media = snapshot_manager.restore_snapshot(project.id, created.id)

    assert restored.generated_bin_clips == expected


def test_undo_restores_generated_bin_clips():
    project = _project_with_generated_bin_clips()
    expected = project.generated_bin_clips.copy()
    state = _server_state(project)
    state.checkpoint(project.id)
    project.generated_bin_clips.clear()

    restored = state.undo(project.id)

    assert restored.generated_bin_clips == expected


def test_redo_restores_generated_bin_clips():
    project = new_project("Generated bin redo")
    expected = _generated_bin_clips()
    state = _server_state(project)
    state.checkpoint(project.id)
    project.generated_bin_clips = expected.copy()

    assert state.undo(project.id).generated_bin_clips == []
    restored = state.redo(project.id)

    assert restored.generated_bin_clips == expected


def test_duplicate_project_preserves_generated_bin_clips():
    project = _project_with_generated_bin_clips()

    duplicate = duplicate_project(project)

    assert duplicate.generated_bin_clips == project.generated_bin_clips
    assert duplicate.generated_bin_clips is not project.generated_bin_clips
    assert all(
        duplicate_clip is not original_clip
        for duplicate_clip, original_clip in zip(
            duplicate.generated_bin_clips, project.generated_bin_clips, strict=True
        )
    )
