"""Tests for persistent project/media snapshots."""

import json
import shutil
from pathlib import Path

import pytest

from kdenlive_mcp.core.assets.model import MediaAsset, MediaIndex
from kdenlive_mcp.core.subtitles import ops as subtitle_ops
from kdenlive_mcp.core.timeline.model import Project, new_project
from kdenlive_mcp.errors import InvalidPathError, SnapshotNotFoundError
from kdenlive_mcp.storage.snapshots.manager import SnapshotManager


@pytest.fixture()
def snapshot_root(tmp_path, monkeypatch):
    monkeypatch.setenv("KDENLIVE_MCP_SNAPSHOTS", str(tmp_path / "snapshots"))
    monkeypatch.setenv("KDENLIVE_MCP_WORKSPACE", str(tmp_path / "workspace"))
    monkeypatch.setenv("KDENLIVE_MCP_CACHE", str(tmp_path / "cache"))
    monkeypatch.setenv("KDENLIVE_MCP_ASSETS", str(tmp_path / "assets"))
    monkeypatch.setenv("KDENLIVE_MCP_LOGS", str(tmp_path / "logs"))
    from kdenlive_mcp import config

    config._config = None
    yield tmp_path / "snapshots"
    config._config = None


def test_snapshot_round_trip_restores_project_and_media(snapshot_root):
    project = Project(id="project_test", name="Before", path=None)
    index = MediaIndex(None)
    index.upsert(MediaAsset(id="asset_test", path="C:/media/clip.mp4", kind="video"))
    manager = SnapshotManager()

    created = manager.create_snapshot(project, index, label="checkpoint")
    assert created.project_id == project.id
    assert created.label == "checkpoint"
    assert Path(created.path).is_file()
    assert [item.id for item in manager.list_snapshots(project.id)] == [created.id]

    project.name = "After"
    index.remove("asset_test")
    restored_project, restored_index = manager.restore_snapshot(project.id, created.id)

    assert restored_project.name == "Before"
    assert restored_project is not project
    assert restored_index.get("asset_test").path == "C:/media/clip.mp4"
    assert restored_index is not index


def test_snapshot_restore_does_not_read_serialized_media_index_path(
    snapshot_root, tmp_path
):
    project = Project(id="project_test", name="Embedded media", path=None)
    serialized_index_path = tmp_path / "media-index.json"
    serialized_index_path.mkdir()
    index = MediaIndex(None)
    index.upsert(MediaAsset(id="asset_test", path="C:/media/clip.mp4", kind="video"))
    index.index_path = serialized_index_path
    manager = SnapshotManager()
    created = manager.create_snapshot(project, index)

    restored_project, restored_index = manager.restore_snapshot(project.id, created.id)

    assert restored_project.name == "Embedded media"
    assert restored_index.get("asset_test").path == "C:/media/clip.mp4"
    assert restored_index.index_path == serialized_index_path


def test_compare_and_restore_reject_unknown_or_cross_project_snapshots(snapshot_root):
    first = Project(id="project_one", name="One", path=None)
    second = Project(id="project_two", name="Two", path=None)
    manager = SnapshotManager()
    one = manager.create_snapshot(first, MediaIndex(None))
    two = manager.create_snapshot(second, MediaIndex(None))

    diff = manager.compare_snapshots(first.id, one.id, one.id)
    assert diff["identical"] is True

    with pytest.raises(SnapshotNotFoundError):
        manager.compare_snapshots(first.id, one.id, two.id)
    with pytest.raises(SnapshotNotFoundError):
        manager.restore_snapshot(first.id, "snapshot_does_not_exist")


@pytest.fixture(
    params=[
        "",
        ".",
        "..",
        "../outside",
        r"..\outside",
        "nested/project",
        r"nested\project",
        "C:relative",
        "project\x00id",
        "absolute",
    ]
)
def hostile_project_id(request, tmp_path):
    if request.param == "absolute":
        return str(tmp_path / "outside")
    return request.param


@pytest.mark.parametrize("operation", ["create", "list", "restore", "compare"])
def test_snapshot_operations_reject_unsafe_project_ids(
    snapshot_root, hostile_project_id, operation
):
    manager = SnapshotManager()
    project = Project(id=hostile_project_id, name="Hostile", path=None)

    with pytest.raises(InvalidPathError):
        if operation == "create":
            manager.create_snapshot(project, MediaIndex(None))
        elif operation == "list":
            manager.list_snapshots(hostile_project_id)
        elif operation == "restore":
            manager.restore_snapshot(hostile_project_id, "snapshot_test")
        else:
            manager.compare_snapshots(
                hostile_project_id, "snapshot_first", "snapshot_second"
            )


def _redirect_stored_path(source, target):
    source_path = Path(source.path)
    payload = json.loads(source_path.read_text(encoding="utf-8"))
    payload["info"]["path"] = target.path
    source_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")


def test_tampered_info_path_cannot_redirect_restore(snapshot_root):
    project = Project(id="project_test", name="Original", path=None)
    manager = SnapshotManager()
    original = manager.create_snapshot(project, MediaIndex(None))
    project.name = "Redirect target"
    target = manager.create_snapshot(project, MediaIndex(None))
    _redirect_stored_path(original, target)

    restored, _media = manager.restore_snapshot(project.id, original.id)

    assert restored.name == "Original"
    listed = manager.list_snapshots(project.id)
    assert Path(next(item for item in listed if item.id == original.id).path) == Path(
        original.path
    )


def test_tampered_info_path_cannot_redirect_compare(snapshot_root):
    project = Project(id="project_test", name="Original", path=None)
    manager = SnapshotManager()
    original = manager.create_snapshot(project, MediaIndex(None))
    project.name = "Changed"
    changed = manager.create_snapshot(project, MediaIndex(None))
    _redirect_stored_path(original, changed)

    diff = manager.compare_snapshots(project.id, original.id, changed.id)

    assert diff["identical"] is False
    assert {
        item["path"]: (item["before"], item["after"]) for item in diff["changed"]
    } == {"project.name": ("Original", "Changed")}


def test_snapshot_restore_survives_relocation(snapshot_root, tmp_path, monkeypatch):
    project = Project(id="project_test", name="Relocatable", path=None)
    manager = SnapshotManager()
    created = manager.create_snapshot(project, MediaIndex(None))
    stored_path = created.path
    relocated_root = tmp_path / "relocated"
    relocated_root.mkdir()
    shutil.move(
        str(snapshot_root / project.id), str(relocated_root / project.id)
    )
    monkeypatch.setenv("KDENLIVE_MCP_SNAPSHOTS", str(relocated_root))
    from kdenlive_mcp import config

    config._config = None

    restored, _media = manager.restore_snapshot(project.id, created.id)

    assert restored.name == "Relocatable"
    relocated_info = manager.list_snapshots(project.id)[0]
    assert Path(relocated_info.path) == relocated_root / project.id / Path(stored_path).name
    assert json.loads(Path(relocated_info.path).read_text(encoding="utf-8"))["info"][
        "path"
    ] == stored_path


def test_snapshot_restore_preserves_subtitles(snapshot_root):
    project = new_project("With subtitles")
    sequence = project.active_sequence()
    subtitle = subtitle_ops.add_subtitle(
        project, sequence.id, start_frame=15, end_frame=45, text="First line\nSecond line"
    )
    manager = SnapshotManager()
    created = manager.create_snapshot(project, MediaIndex(None))
    sequence.subtitles.clear()

    restored, _media = manager.restore_snapshot(project.id, created.id)

    assert restored.get_sequence(sequence.id).subtitles == [subtitle]


def test_snapshot_compare_detects_subtitle_changes(snapshot_root):
    project = new_project("With subtitles")
    sequence = project.active_sequence()
    subtitle = subtitle_ops.add_subtitle(
        project, sequence.id, start_frame=0, end_frame=30, text="Before"
    )
    manager = SnapshotManager()
    before = manager.create_snapshot(project, MediaIndex(None))
    subtitle_ops.edit_subtitle_text(
        project, sequence.id, subtitle.id, text="After"
    )
    after = manager.create_snapshot(project, MediaIndex(None))

    diff = manager.compare_snapshots(project.id, before.id, after.id)

    assert diff["identical"] is False
    assert diff["changed"] == [
        {
            "path": "project.sequences[0].subtitles[0].text",
            "before": "Before",
            "after": "After",
        }
    ]
