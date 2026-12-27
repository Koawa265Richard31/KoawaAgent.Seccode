"""#51 rework round 6 regressions: resuming a parked parent from a fresh
runtime, continuing guidance on ``turn_waiting_for_child`` payloads with the
documented ok=false exit convention, and clearing the per-parent driver
generation once the parent Turn is terminal."""

from __future__ import annotations

import io
import json
import tempfile
import unittest
from contextlib import redirect_stdout
from pathlib import Path
from unittest.mock import patch
from uuid import UUID

from koawa_agent_v2.control.models import TERMINAL_TURN_STATUSES, TurnStatus
from koawa_agent_v2.runtime import cli
from koawa_agent_v2.runtime.app import AppRuntime
from tests.test_lane_f_wiring import _DelegatingModel, _config, _init_repo


class Rework8FreshProcessResumeTest(unittest.TestCase):
    """A parent parked on capacity must resume in a brand-new runtime.

    Process 1 parks the parent (foreign Turns hold every slot when the
    children should start); process 2 is a fresh ``AppRuntime`` on the same
    database with a free pool and runs ``resume`` on the parked parent.
    """

    def _fixture(self):
        temporary = tempfile.TemporaryDirectory(prefix="koawa-r8-resume-")
        self.addCleanup(temporary.cleanup)
        repo = Path(temporary.name) / "repo"
        repo.mkdir()
        _init_repo(repo)
        return _config(repo, max_in_flight_turns=2)

    def _park_parent(self, config):
        """Run one task while the children cannot start; returns the parked
        runtime together with the parent Turn id."""

        model = _DelegatingModel()
        app = AppRuntime(config, model_client=model)
        execution = app._ensure_execution_plane()
        slots = execution.delegation.slots
        self.assertIsNotNone(slots.try_acquire("external-a"))
        original_run_ready = execution.delegation.scheduler.run_ready

        def run_ready(agent_id):
            # The parent released its slot; another Turn grabs it first.
            slots.try_acquire("external-b")
            return original_run_ready(agent_id)

        execution.delegation.scheduler.run_ready = run_ready
        try:
            outcome = app.run("delegate the reading")
        finally:
            execution.delegation.scheduler.run_ready = original_run_ready
        self.assertFalse(outcome.ok)
        self.assertEqual("turn_waiting_for_child", outcome.code)
        self.assertEqual("paused", outcome.payload["status"])
        return app, outcome.payload["turn_id"]

    def test_resume_in_fresh_runtime_drives_parked_parent_to_terminal(self):
        config = self._fixture()
        app1, parent_turn_id = self._park_parent(config)
        app1.close()

        model2 = _DelegatingModel()
        app2 = AppRuntime(config, model_client=model2)
        self.addCleanup(app2.close)
        outcome = app2.resume(parent_turn_id)

        # No runtime_error and no escaped InvalidTransition: the parked
        # parent is driven like _run_worker drives it after a pause.
        self.assertNotEqual("runtime_error", outcome.code)
        parent = app2.assembled.runtime.get_turn(UUID(parent_turn_id))
        self.assertIn(parent.status, TERMINAL_TURN_STATUSES)
        # The fresh process really executed the child turn and the parent's
        # second model round (this fixture's parent ends failed with
        # d2:verification_required because the model never finalizes the
        # task; the fixture artifact is expected).
        self.assertIn("child#1", model2.labels)
        self.assertIn("parent#2", model2.labels)

    def test_resume_with_capacity_still_busy_reports_waiting(self):
        config = self._fixture()
        app1, parent_turn_id = self._park_parent(config)
        app1.close()

        model2 = _DelegatingModel()
        app2 = AppRuntime(config, model_client=model2)
        self.addCleanup(app2.close)
        slots = app2._ensure_execution_plane().delegation.slots
        self.assertIsNotNone(slots.try_acquire("external-c"))
        self.assertIsNotNone(slots.try_acquire("external-d"))

        outcome = app2.resume(parent_turn_id)

        self.assertFalse(outcome.ok)
        self.assertEqual("turn_waiting_for_child", outcome.code)
        self.assertEqual("paused", outcome.payload["status"])
        parent = app2.assembled.runtime.get_turn(UUID(parent_turn_id))
        self.assertEqual(TurnStatus.PAUSED, parent.status)
        self.assertEqual([], model2.labels)

    def test_resume_on_non_waiting_pause_returns_stable_code(self):
        # A pause that is not waiting_for_child (operator pause here) has no
        # driver to hand the Turn to: resume must report a stable code instead
        # of letting InvalidTransition escape start_turn.
        config = self._fixture()
        app = AppRuntime(config, model_client=_DelegatingModel())
        self.addCleanup(app.close)
        runtime = app.assembled.runtime
        thread = runtime.create_thread("r8-op-pause")
        turn = runtime.create_turn(
            thread.thread_id, "work",
            expected_thread_version=thread.version,
        )
        runtime.pause_turn(turn.turn_id, turn.version, "operator-pause")

        outcome = app.resume(turn.turn_id)

        self.assertFalse(outcome.ok)
        self.assertEqual("turn_not_startable", outcome.code)


class Rework8WaitingGuidanceTest(unittest.TestCase):
    """``turn_waiting_for_child`` outcomes must say how to continue and the
    CLI help must document the ok=false exit-1 convention."""

    def _fixture(self):
        temporary = tempfile.TemporaryDirectory(prefix="koawa-r8-guide-")
        self.addCleanup(temporary.cleanup)
        repo = Path(temporary.name) / "repo"
        repo.mkdir()
        _init_repo(repo)
        return _config(repo, max_in_flight_turns=2)

    def _parked_payload(self, config):
        model = _DelegatingModel()
        app = AppRuntime(config, model_client=model)
        execution = app._ensure_execution_plane()
        slots = execution.delegation.slots
        self.assertIsNotNone(slots.try_acquire("external-a"))
        original_run_ready = execution.delegation.scheduler.run_ready

        def run_ready(agent_id):
            slots.try_acquire("external-b")
            return original_run_ready(agent_id)

        execution.delegation.scheduler.run_ready = run_ready
        return app, execution, run_ready, original_run_ready

    def test_run_cli_payload_carries_resume_guidance_and_pure_json(self):
        config = self._fixture()
        app, execution, run_ready, original_run_ready = self._parked_payload(
            config,
        )
        out = io.StringIO()
        try:
            with patch.object(
                AppRuntime,
                "from_config_file",
                staticmethod(lambda *a, **k: app),
            ), redirect_stdout(out):
                code = cli.main([
                    "koawa-agent-v2",
                    "run",
                    "--config",
                    "unused.json",
                    "--task",
                    "delegate the reading",
                ])
        finally:
            execution.delegation.scheduler.run_ready = original_run_ready
            app.close()
        self.assertEqual(1, code)
        # stdout is pure JSON, parseable as one document.
        document = json.loads(out.getvalue())
        self.assertFalse(document["ok"])
        self.assertEqual("turn_waiting_for_child", document["code"])
        payload = document["payload"]
        self.assertEqual("resume", payload["next"]["action"])
        self.assertTrue(payload["next"]["command"].startswith("resume --turn-id "))
        self.assertIn(payload["turn_id"], payload["next"]["command"])
        self.assertTrue(payload["next"]["note"])

    def test_run_and_resume_help_document_ok_false_exit(self):
        for command in ("run", "resume"):
            with self.subTest(command=command):
                out = io.StringIO()
                with redirect_stdout(out):
                    with self.assertRaises(SystemExit) as caught:
                        cli.main(["koawa-agent-v2", command, "--help"])
                self.assertEqual(0, caught.exception.code)
                # argparse wraps the description; compare on one line.
                text = " ".join(out.getvalue().split())
                self.assertIn("ok=false", text)
                self.assertIn("waiting for its child turns", text)


class Rework8GenerationCleanupTest(unittest.TestCase):
    def test_parent_generations_cleared_after_terminal_parents(self):
        temporary = tempfile.TemporaryDirectory(prefix="koawa-r8-gen-")
        self.addCleanup(temporary.cleanup)
        repo = Path(temporary.name) / "repo"
        repo.mkdir()
        _init_repo(repo)
        config = _config(repo, max_in_flight_turns=2)
        app = AppRuntime(config, model_client=_DelegatingModel())
        self.addCleanup(app.close)
        delegation = app._ensure_execution_plane().delegation
        parents = []
        for _ in range(3):
            outcome = app.run("delegate the reading")
            parent = app.assembled.runtime.get_turn(
                UUID(outcome.payload["turn_id"]),
            )
            self.assertIn(parent.status, TERMINAL_TURN_STATUSES)
            parents.append(parent)
        # Every delegated parent settled; no driver-generation entry may
        # outlive its terminal Turn in this process.
        self.assertEqual({}, delegation._parent_generation)


if __name__ == "__main__":
    unittest.main()
