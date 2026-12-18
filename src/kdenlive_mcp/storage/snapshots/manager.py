"""Persistent named snapshots used by the MCP snapshot tools."""

from __future__ import annotations

import json
import re
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

from kdenlive_mcp.config import get_config
from kdenlive_mcp.core.assets.model import MediaAsset, MediaIndex
from kdenlive_mcp.core.timeline.model import Project, new_id
from kdenlive_mcp.core.timeline.serialize import project_from_dict, project_to_dict
from kdenlive_mcp.errors import InvalidOperationError, InvalidPathError, SnapshotNotFoundError


_SAFE_PROJECT_ID = re.compile(r"[A-Za-z0-9_-]+")


@dataclass(frozen=True)
class SnapshotInfo:
    id: str
    project_id: str
    label: str
    created_at: float
    path: str

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


class SnapshotManager:
    """Store each project snapshot as one JSON document below the configured root."""

    def _project_dir(self, project_id: str) -> Path:
        # IDs become exactly one portable path component; never accept path syntax.
        if not isinstance(project_id, str) or _SAFE_PROJECT_ID.fullmatch(project_id) is None:
            raise InvalidPathError(
                f"Unsafe project ID for snapshot storage: {project_id!r}",
                details={"project_id": project_id},
            )
        return get_config().snapshots_dir / project_id

    def create_snapshot(
        self, project: Project, media_index: MediaIndex, *, label: str = ""
    ) -> SnapshotInfo:
        snapshot_id = new_id("snapshot")
        project_dir = self._project_dir(project.id)
        project_dir.mkdir(parents=True, exist_ok=True)
        path = project_dir / f"{snapshot_id}.json"
        info = SnapshotInfo(
            id=snapshot_id,
            project_id=project.id,
            label=label,
            created_at=time.time(),
            path=str(path),
        )
        payload = {
            "version": 1,
            "info": info.to_dict(),
            "project": project_to_dict(project),
            "media_index_path": str(media_index.index_path) if media_index.index_path else None,
            "media": {asset.id: asset.to_dict() for asset in media_index.list()},
        }
        temporary = path.with_suffix(".tmp")
        temporary.write_text(json.dumps(payload, indent=2), encoding="utf-8")
        temporary.replace(path)
        return info

    def list_snapshots(self, project_id: str) -> list[SnapshotInfo]:
        project_dir = self._project_dir(project_id)
        snapshots: list[SnapshotInfo] = []
        if not project_dir.is_dir():
            return snapshots
        for path in project_dir.glob("snapshot_*.json"):
            try:
                raw = json.loads(path.read_text(encoding="utf-8"))
                metadata = raw["info"]
                if not isinstance(metadata, dict):
                    continue
                if metadata.get("id") != path.stem or metadata.get("project_id") != project_id:
                    continue
                # The enumerated file is authoritative; stored paths are informational only.
                snapshots.append(
                    SnapshotInfo(
                        id=metadata["id"],
                        project_id=metadata["project_id"],
                        label=metadata["label"],
                        created_at=metadata["created_at"],
                        path=str(path),
                    )
                )
            except (OSError, json.JSONDecodeError, KeyError, TypeError):
                # A corrupt snapshot must not hide the other usable checkpoints.
                continue
        return sorted(snapshots, key=lambda item: (item.created_at, item.id), reverse=True)

    def _load_snapshot(self, project_id: str, snapshot_id: str) -> tuple[SnapshotInfo, dict]:
        info = next((item for item in self.list_snapshots(project_id) if item.id == snapshot_id), None)
        if info is None:
            raise SnapshotNotFoundError(
                f"Snapshot '{snapshot_id}' was not found for project '{project_id}'"
            )
        try:
            payload = json.loads(Path(info.path).read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError) as exc:
            raise InvalidOperationError(f"Could not read snapshot '{snapshot_id}': {exc}") from exc
        return info, payload

    def restore_snapshot(self, project_id: str, snapshot_id: str) -> tuple[Project, MediaIndex]:
        _info, payload = self._load_snapshot(project_id, snapshot_id)
        try:
            project = project_from_dict(payload["project"])
            index_path = payload.get("media_index_path")
            media_index = MediaIndex(None)
            media_index.index_path = Path(index_path) if index_path else None
            media_index._assets = {
                asset_id: MediaAsset.from_dict(asset)
                for asset_id, asset in payload.get("media", {}).items()
            }
        except (KeyError, TypeError, ValueError) as exc:
            raise InvalidOperationError(f"Snapshot '{snapshot_id}' is invalid: {exc}") from exc
        if project.id != project_id:
            raise InvalidOperationError(
                f"Snapshot '{snapshot_id}' belongs to project '{project.id}', not '{project_id}'"
            )
        return project, media_index

    def compare_snapshots(self, project_id: str, snapshot_id_a: str, snapshot_id_b: str) -> dict:
        _info_a, first = self._load_snapshot(project_id, snapshot_id_a)
        _info_b, second = self._load_snapshot(project_id, snapshot_id_b)
        left = {"project": first.get("project"), "media": first.get("media", {})}
        right = {"project": second.get("project"), "media": second.get("media", {})}
        added: list[dict] = []
        removed: list[dict] = []
        changed: list[dict] = []
        _diff_values(left, right, "", added, removed, changed)
        return {
            "snapshot_id_a": snapshot_id_a,
            "snapshot_id_b": snapshot_id_b,
            "identical": not (added or removed or changed),
            "added": added,
            "removed": removed,
            "changed": changed,
        }


def _diff_values(
    before: Any,
    after: Any,
    path: str,
    added: list[dict],
    removed: list[dict],
    changed: list[dict],
) -> None:
    if type(before) is not type(after):
        changed.append({"path": path or "root", "before": before, "after": after})
        return
    if isinstance(before, dict):
        for key in sorted(before.keys() | after.keys()):
            child_path = f"{path}.{key}" if path else str(key)
            if key not in before:
                added.append({"path": child_path, "value": after[key]})
            elif key not in after:
                removed.append({"path": child_path, "value": before[key]})
            else:
                _diff_values(before[key], after[key], child_path, added, removed, changed)
        return
    if isinstance(before, list):
        for index in range(max(len(before), len(after))):
            child_path = f"{path}[{index}]"
            if index >= len(before):
                added.append({"path": child_path, "value": after[index]})
            elif index >= len(after):
                removed.append({"path": child_path, "value": before[index]})
            else:
                _diff_values(before[index], after[index], child_path, added, removed, changed)
        return
    if before != after:
        changed.append({"path": path or "root", "before": before, "after": after})
