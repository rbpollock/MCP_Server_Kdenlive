"""Regression tests for Windows installation discovery and subprocess handling."""

import pytest

from scripts import verify_windows_mcp as windows_verifier
from kdenlive_mcp import config
from kdenlive_mcp.kdenlive.transitions import catalog as transitions
from kdenlive_mcp.media.ffmpeg import runner


def test_discovers_bundled_windows_binaries(tmp_path, monkeypatch):
    install_bin = tmp_path / "kdenlive" / "bin"
    install_bin.mkdir(parents=True)
    melt = install_bin / "melt.exe"
    melt.touch()
    monkeypatch.setenv("ProgramFiles", str(tmp_path))
    monkeypatch.setattr(config, "_IS_WINDOWS", True, raising=False)
    monkeypatch.delenv("KDENLIVE_MCP_MELT", raising=False)

    assert config._find_melt() == (str(melt), {}, False)


def test_discovers_windows_effect_and_transition_dirs(tmp_path, monkeypatch):
    install_bin = tmp_path / "kdenlive" / "bin"
    effects = install_bin / "data" / "kdenlive" / "effects"
    transition_dir = install_bin / "data" / "kdenlive" / "transitions"
    effects.mkdir(parents=True)
    transition_dir.mkdir(parents=True)
    kdenlive = install_bin / "kdenlive.exe"
    kdenlive.touch()
    monkeypatch.setenv("KDENLIVE_MCP_KDENLIVE", str(kdenlive))
    monkeypatch.delenv("KDENLIVE_MCP_EFFECTS_DIR", raising=False)
    config._config = None

    assert config._discover_kdenlive_effects_dir() == effects
    assert transitions._discover_transitions_dir() == transition_dir
    config._config = None


def test_windows_background_process_uses_process_group_and_terminate(
    tmp_path, monkeypatch
):
    captured = {}

    class FakeProcess:
        pid = 1234
        terminated = False

        def terminate(self):
            self.terminated = True

    fake = FakeProcess()

    def fake_popen(*args, **kwargs):
        captured.update(kwargs)
        return fake

    monkeypatch.setenv("KDENLIVE_MCP_FFMPEG", str(tmp_path / "ffmpeg.exe"))
    monkeypatch.setattr(runner, "_IS_WINDOWS", True, raising=False)
    monkeypatch.setattr(
        runner.subprocess, "CREATE_NEW_PROCESS_GROUP", 512, raising=False
    )
    monkeypatch.setattr(runner.subprocess, "Popen", fake_popen)
    config._config = None

    process = runner.spawn_background("ffmpeg", ["-version"], stdout_path=tmp_path / "run.log")

    assert process is fake
    assert captured["creationflags"] == 512
    assert captured["start_new_session"] is False
    runner.terminate_background(process)
    assert fake.terminated is True
    config._config = None


@pytest.mark.asyncio
async def test_windows_verifier_waits_for_observed_render_progress(monkeypatch):
    jobs = iter(
        [
            {"id": "job", "status": "running", "current_frame": None},
            {"id": "job", "status": "running", "current_frame": 1},
        ]
    )

    async def fake_call(_session, tool_name, **arguments):
        assert tool_name == "poll_render_status"
        assert arguments == {"job_id": "job"}
        return {"job": next(jobs)}

    async def no_sleep(_seconds):
        return None

    monkeypatch.setattr(windows_verifier, "call", fake_call)
    monkeypatch.setattr(windows_verifier.asyncio, "sleep", no_sleep)

    status = await windows_verifier._wait_for_active_render(
        object(), "job", timeout_seconds=1
    )

    assert status["current_frame"] == 1


@pytest.mark.asyncio
async def test_windows_verifier_rejects_render_that_finishes_before_cancel(monkeypatch):
    async def fake_call(_session, tool_name, **arguments):
        return {
            "job": {
                "id": "job",
                "status": "completed",
                "current_frame": 3600,
            }
        }

    monkeypatch.setattr(windows_verifier, "call", fake_call)

    with pytest.raises(AssertionError, match="before cancellation"):
        await windows_verifier._wait_for_active_render(
            object(), "job", timeout_seconds=1
        )


def test_non_windows_background_termination_uses_process_group(monkeypatch):
    calls = []

    class FakeProcess:
        pid = 1234
        terminated = False

        def terminate(self):
            self.terminated = True

    fake = FakeProcess()
    monkeypatch.setattr(runner, "_IS_WINDOWS", False)
    monkeypatch.setattr(runner.os, "getpgid", lambda pid: 4321, raising=False)
    monkeypatch.setattr(
        runner.os,
        "killpg",
        lambda pgid, sig: calls.append((pgid, sig)),
        raising=False,
    )

    runner.terminate_background(fake)

    assert calls == [(4321, runner.signal.SIGTERM)]
    assert fake.terminated is False


@pytest.mark.parametrize("error_type", [ProcessLookupError, PermissionError])
def test_non_windows_background_termination_falls_back_to_terminate(
    monkeypatch, error_type
):
    class FakeProcess:
        pid = 1234
        terminated = False

        def terminate(self):
            self.terminated = True

    def fail_killpg(_pgid, _sig):
        raise error_type()

    fake = FakeProcess()
    monkeypatch.setattr(runner, "_IS_WINDOWS", False)
    monkeypatch.setattr(runner.os, "getpgid", lambda pid: 4321, raising=False)
    monkeypatch.setattr(runner.os, "killpg", fail_killpg, raising=False)

    runner.terminate_background(fake)

    assert fake.terminated is True
