"""Issue #35 regression: the Docker test backend walks the SAME release
contract as the host runner.

Layer 1 (no Docker daemon): a generated fake ``docker`` CLI drives the real
``DockerCommandRunner`` lifecycle (doctor, allocation intent, create,
security inspect, attach, inspect, remove) against fixed, non-sensitive
synthetic test output.  The runner is wired through the normal configuration
entry (``build_verified_coding_tool_registry(command_runner=...)``) exactly
like the sandbox_write / workspace_write assembly planes, and receipts are
recorded through the real execution loop so scan, publication, and the
by-reference historical read all see the contract-shaped receipt.

Layer 2 (real container): the same receipt shapes are asserted against a
real Docker daemon; skipped honestly when Docker or the local image is
missing (skips are never counted as proof).

Proven here:
- one profile contract yields release-mode-consistent model receipts on the
  container backend: local_only -> withheld with an empty diagnostic and
  human handoff; aggregate -> execution status and verdict only; detailed
  with an unproven environment -> downgraded (restricted) carrying
  backend/duration_ms/exit_code provenance, mirroring the host runner;
- a detailed profile with proven environment (isolated manifest run) keeps
  its bounded failure excerpt through projection publication and the
  historical read - the projection embeds the §4 receipt verbatim instead
  of copying raw execution fields;
- a profile without its fixed contract identity refuses to execute (the
  fail-closed behaviour the host runner already had).
"""
from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from uuid import uuid4

from seccode.control.runtime import ThreadRuntime
from seccode.control.sqlite_store import SqliteEventStore
from seccode.execution.loop import AgentLoop, ToolExecutionContext
from seccode.execution.worker import TurnWorker
from seccode.ledger import LedgerExecutor, READ_ONLY_PROFILE, ToolLedgerStore
from seccode.model.protocol import ModelCallRef, ToolCallItem
from seccode.recovery.store import CheckpointStore
from seccode.retrieval.projection import (
    lookup_projection,
    publish_test_fact,
    scan_test_results,
)
from seccode.sandbox.protocol import SandboxCommandProfile
from seccode.sandbox.runtime import DockerCommandRunner
from seccode.verification.release_contracts import RECEIPT_SCHEMA_VERSION
from seccode.verification.tools import build_verified_coding_tool_registry

from tests.test_agent_loop import ScriptedClient, _final_script, _tool_script
from tests.test_runtime_assembly import _init_repo
from tests.test_wp_d_projection import _memory

IMAGE_ID = "sha256:" + "c" * 64
CONTAINER_ID = "d" * 64

#: Fixed, non-sensitive synthetic test result (a plain assertion failure).
SCENARIO = {
    "exit_code": 1,
    "stdout": (
        "FAIL: test_add (tests.test_app.AppTest)\n"
        "AssertionError: 3 != 5\n"
        "Ran 1 test in 0.001s\n"
        "FAILED (failures=1)\n"
    ),
    "stderr": "",
}

_FAKE_DOCKER_SOURCE = '''
import json
import sys
from pathlib import Path

BASE = Path(__file__).resolve().parent
STATE = BASE / "state"
IMAGE_ID = "@@IMAGE@@"
CONTAINER_ID = "@@CONTAINER@@"


def _scenario():
    return json.loads((BASE / "scenario.json").read_text(encoding="utf-8"))


def _create(argv):
    labels = {}
    mounts = []
    environment = []
    cap_drop = []
    security_opt = []
    name = None
    user = None
    working_directory = None
    entrypoint = None
    pids_limit = None
    cpus = None
    memory = None
    memory_swap = None
    tmpfs = None
    log_driver = None
    readonly_rootfs = False
    init = False
    positional = []
    paired = {
        "--name", "--label", "--mount", "--env", "--user", "--workdir",
        "--entrypoint", "--pids-limit", "--cpus", "--memory",
        "--memory-swap", "--tmpfs", "--cap-drop", "--security-opt",
        "--log-driver", "--pull", "--network",
    }
    index = 2
    while index < len(argv):
        value = argv[index]
        if value in paired:
            parameter = argv[index + 1]
            if value == "--name":
                name = parameter
            elif value == "--label":
                key, _, item = parameter.partition("=")
                labels[key] = item
            elif value == "--mount":
                mounts.append(parameter)
            elif value == "--env":
                environment.append(parameter)
            elif value == "--user":
                user = parameter
            elif value == "--workdir":
                working_directory = parameter
            elif value == "--entrypoint":
                entrypoint = parameter
            elif value == "--pids-limit":
                pids_limit = int(parameter)
            elif value == "--cpus":
                cpus = float(parameter)
            elif value == "--memory":
                memory = int(parameter)
            elif value == "--memory-swap":
                memory_swap = int(parameter)
            elif value == "--tmpfs":
                key, _, item = parameter.partition(":")
                tmpfs = {key: item}
            elif value == "--cap-drop":
                cap_drop.append(parameter)
            elif value == "--security-opt":
                security_opt.append(parameter)
            elif value == "--log-driver":
                log_driver = parameter
            index += 2
        elif value == "--read-only":
            readonly_rootfs = True
            index += 1
        elif value == "--init":
            init = True
            index += 1
        else:
            positional.append(value)
            index += 1
    image = positional[0] if positional else IMAGE_ID
    bound = []
    for destination in mounts:
        fields = {}
        for item in destination.split(","):
            key, _, item_value = item.partition("=")
            fields[key] = item_value
        bound.append({
            "Type": fields.get("type", "bind"),
            "Source": fields.get("src", ""),
            "Destination": fields.get("dst", ""),
            "RW": "readonly" not in fields,
        })
    document = {
        "Id": CONTAINER_ID,
        "Image": image,
        "Name": "/" + (name or "seccode-unknown"),
        "Path": entrypoint,
        "Args": positional[1:],
        "Config": {
            "Labels": labels,
            "User": user,
            "WorkingDir": working_directory,
            "Env": environment,
            "Image": image,
        },
        "Mounts": bound,
        "HostConfig": {
            "NetworkMode": "none",
            "ReadonlyRootfs": readonly_rootfs,
            "PidsLimit": pids_limit,
            "NanoCpus": int((cpus or 0.0) * 1_000_000_000),
            "Memory": memory,
            "MemorySwap": memory_swap,
            "Init": init,
            "CapDrop": cap_drop,
            "SecurityOpt": security_opt,
            "LogConfig": {"Type": log_driver},
            "Tmpfs": tmpfs or {},
        },
    }
    STATE.mkdir(parents=True, exist_ok=True)
    text = json.dumps(document)
    (STATE / (CONTAINER_ID + ".json")).write_text(text, encoding="utf-8")
    if name:
        (STATE / (name + ".json")).write_text(text, encoding="utf-8")
    sys.stdout.write(CONTAINER_ID + "\\n")
    return 0


def _inspect(reference):
    document = STATE / (reference + ".json")
    if not document.is_file():
        sys.stderr.write("Error: No such container: " + reference + "\\n")
        return 1
    payload = json.loads(document.read_text(encoding="utf-8"))
    if (STATE / (payload["Id"] + ".started")).is_file():
        scenario = _scenario()
        payload["State"] = {
            "ExitCode": int(scenario["exit_code"]),
            "OOMKilled": False,
            "Running": False,
        }
    sys.stdout.write(json.dumps([payload]) + "\\n")
    return 0


def _start(argv):
    container = argv[-1]
    scenario = _scenario()
    STATE.mkdir(parents=True, exist_ok=True)
    (STATE / (container + ".started")).write_text("started", encoding="utf-8")
    sys.stdout.write(scenario["stdout"])
    sys.stdout.flush()
    sys.stderr.write(scenario.get("stderr", ""))
    sys.stderr.flush()
    return int(scenario["exit_code"])


def _remove(argv):
    container = argv[-1]
    document = STATE / (container + ".json")
    if not document.is_file():
        sys.stderr.write("Error: No such container: " + container + "\\n")
        return 1
    payload = json.loads(document.read_text(encoding="utf-8"))
    for key in (container, str(payload.get("Name", "")).lstrip("/")):
        if key:
            (STATE / (key + ".json")).unlink(missing_ok=True)
            (STATE / (key + ".started")).unlink(missing_ok=True)
    return 0


def main():
    argv = sys.argv[1:]
    if argv[:1] == ["version"]:
        sys.stdout.write(json.dumps({
            "Client": {"Version": "28.0.0-fake"},
            "Server": {
                "Version": "28.0.0-fake", "Os": "linux", "Arch": "amd64",
            },
        }) + "\\n")
        return 0
    if argv[:2] == ["image", "inspect"]:
        sys.stdout.write(json.dumps([
            {"Id": argv[2], "Os": "linux", "Architecture": "amd64"},
        ]) + "\\n")
        return 0
    if argv[:2] == ["container", "ls"]:
        return 0  # no managed containers exist in the fake daemon
    if argv[:2] == ["container", "create"]:
        return _create(argv)
    if argv[:2] == ["container", "inspect"]:
        return _inspect(argv[2])
    if argv[:2] == ["container", "start"]:
        return _start(argv)
    if argv[:2] == ["container", "kill"]:
        return 0
    if argv[:2] == ["container", "rm"]:
        return _remove(argv)
    sys.stderr.write("fake-docker: unsupported command\\n")
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
'''


def _write_fake_docker(base: Path) -> Path:
    """Materialize the fake docker CLI (fixed scenario + wrapper script)."""

    base.mkdir(parents=True, exist_ok=True)
    (base / "scenario.json").write_text(
        json.dumps(SCENARIO), encoding="utf-8",
    )
    script = base / "fake_docker.py"
    script.write_text(
        _FAKE_DOCKER_SOURCE.replace("@@IMAGE@@", IMAGE_ID)
        .replace("@@CONTAINER@@", CONTAINER_ID),
        encoding="utf-8",
    )
    if os.name == "nt":
        wrapper = base / "docker.cmd"
        wrapper.write_text(
            "@echo off\r\n"
            f'"{sys.executable}" "{script}" %*\r\n',
            encoding="utf-8",
        )
    else:
        wrapper = base / "docker"
        wrapper.write_text(
            "#!/bin/sh\n"
            f'exec "{sys.executable}" "{script}" "$@"\n',
            encoding="utf-8",
        )
        wrapper.chmod(0o755)
    return wrapper


def _profile(
    profile_id: str,
    release_mode: str,
    *,
    manifest: tuple[str, ...] = (),
    **contract,
) -> SandboxCommandProfile:
    return SandboxCommandProfile(
        profile_id,
        ("/usr/local/bin/python", "-m", "unittest", "discover", "-s", "tests"),
        timeout_seconds=30.0,
        environment=(
            ("PYTHONDONTWRITEBYTECODE", "1"),
            ("TZ", "UTC"),
        ),
        workspace_manifest=manifest,
        profile_version="v1",
        release_mode=release_mode,
        **contract,
    )


def _call(name: str, arguments: dict[str, object], call_id: str) -> ToolCallItem:
    return ToolCallItem(
        0,
        f"item-{call_id}",
        call_id,
        name,
        json.dumps(arguments, ensure_ascii=False, separators=(",", ":")),
    )


def _context(run_id, call_id: str) -> ToolExecutionContext:
    model_turn_id = uuid4()
    return ToolExecutionContext(
        run_id,
        model_turn_id,
        1,
        ModelCallRef(model_turn_id, call_id),
        execution_id=uuid4(),
    )


class ContainerReceiptContractTest(unittest.TestCase):
    """Layer 1: a fake docker CLI drives the real container backend."""

    def setUp(self) -> None:
        if shutil.which("git") is None:
            raise unittest.SkipTest("git is not installed")
        temporary = tempfile.TemporaryDirectory(prefix="seccode-issue35-")
        self.addCleanup(temporary.cleanup)
        self.base = Path(temporary.name)
        self.root = self.base / "repo"
        self.root.mkdir()
        (self.root / "app.py").write_text("value = 1\n", encoding="utf-8")
        _init_repo(self.root)
        self.wrapper = _write_fake_docker(self.base / "docker-cli")
        self.store = SqliteEventStore(self.base / "store.sqlite3")

    def _registry(self, profiles):
        runner = DockerCommandRunner(
            self.root,
            profiles,
            self.store,
            IMAGE_ID,
            docker_executable=self.wrapper,
        )
        registry = build_verified_coding_tool_registry(
            self.root,
            command_runner=runner,
            required_test_profiles=tuple(
                profile.profile_id for profile in profiles
            ),
        )
        self.addCleanup(registry.close)
        return registry

    def _run_turn(self, registry, calls):
        """Record receipts through the real loop, then scan the facts."""

        runtime = ThreadRuntime(self.store)
        thread = runtime.create_thread(str(self.root))
        queued = runtime.create_turn(
            thread.thread_id, "run tests",
            expected_thread_version=thread.version,
        )
        ledger = ToolLedgerStore(self.store)
        profiles = {
            item.name: READ_ONLY_PROFILE for item in registry.definitions()
        }
        executor = LedgerExecutor(registry, ledger, profiles)
        scripts = [
            _tool_script(calls, "issue35-tools"),
            _final_script("done", "issue35-final"),
        ]
        loop = AgentLoop(
            ScriptedClient(*scripts),
            tool_executor=executor,
            memory=_memory(),
        )
        worker = TurnWorker(
            runtime, loop, provider="test", model="model",
            checkpoint_store=CheckpointStore(self.store),
        )
        result = worker.execute(queued.turn_id, queued.version)
        self.assertEqual("completed", result.turn.status.value, result)
        scan = scan_test_results(self.store, queued.turn_id)
        self.assertEqual(0, scan.untrusted, scan)
        self.assertEqual(0, scan.unverified, scan)
        return runtime, queued, thread, {
            fact["call_id"]: fact for fact in scan.facts
        }

    def _publish_and_read(self, runtime, queued, thread, fact):
        fact = {**fact, "turn_id": str(queued.turn_id)}
        published = publish_test_fact(
            self.store,
            turn_id=queued.turn_id,
            thread_id=thread.thread_id,
            run_id=runtime.get_turn(queued.turn_id).current_run_id,
            fact=fact,
        )
        self.assertTrue(published, published)
        served = lookup_projection(self.store, queued.turn_id, fact["call_id"])
        self.assertEqual("published", served["availability"], served)
        return served["projection"]

    def test_release_mode_matrix_is_consistent_on_the_container_backend(
        self,
    ) -> None:
        registry = self._registry(
            (
                _profile("mode-local", "local_only"),
                _profile("mode-agg", "aggregate"),
                _profile(
                    "mode-detail",
                    "detailed",
                    audience_policy_ref="audience/issue35",
                    environment_ref="env/issue35",
                ),
            )
        )
        runtime, queued, thread, facts = self._run_turn(
            registry,
            [
                ("c-local", "run_test_profile", '{"profile_id": "mode-local"}'),
                ("c-agg", "run_test_profile", '{"profile_id": "mode-agg"}'),
                ("c-detail", "run_test_profile", '{"profile_id": "mode-detail"}'),
            ],
        )
        self.assertEqual(3, len(facts))

        local = facts["c-local"]["receipt"]
        self.assertEqual(RECEIPT_SCHEMA_VERSION, local["schema_version"])
        self.assertEqual("withheld", local["execution_status"])
        self.assertEqual("withheld", local["verdict"])
        self.assertEqual({}, local["diagnostic"])
        self.assertEqual("unavailable", local["diagnostic_status"])
        self.assertIs(True, local["human_required"])
        self.assertEqual("human_required", local["next_action"])
        self.assertEqual("result_withheld", local["availability"])
        self.assertEqual(
            {"profile_id": "mode-local", "profile_version": "v1"},
            local["applicability"],
        )

        aggregate = facts["c-agg"]["receipt"]
        self.assertEqual("completed", aggregate["execution_status"])
        self.assertEqual("failed", aggregate["verdict"])
        self.assertEqual("restricted", aggregate["diagnostic_status"])
        self.assertEqual({}, aggregate["diagnostic"])
        self.assertEqual("continue_safe_work", aggregate["next_action"])

        detail = facts["c-detail"]["receipt"]
        # Environment unproven (no isolated manifest workspace): detailed
        # downgrades and the diagnostic stays restricted, but the structured
        # provenance fields still ride, exactly like the host runner.
        self.assertEqual("completed", detail["execution_status"])
        self.assertEqual("failed", detail["verdict"])
        self.assertEqual("restricted", detail["diagnostic_status"])
        self.assertTrue(detail["environment_unproven"])
        self.assertEqual("container", detail["isolation"])
        self.assertEqual(
            {
                "exit_code",
                "outcome",
                "duration_ms",
                "stderr_bytes",
                "stderr_truncated",
                "stdout_bytes",
                "stdout_truncated",
                "timeout_seconds",
                "backend",
                "immutable_image_id",
                "profile_digest",
                "allocation_id",
                "container_id",
                "isolated_workspace",
            },
            set(detail["diagnostic"]),
        )
        self.assertEqual("docker", detail["diagnostic"]["backend"])
        self.assertEqual(1, detail["diagnostic"]["exit_code"])
        self.assertGreater(detail["diagnostic"]["duration_ms"], 0)
        self.assertNotIn("diagnostics_excerpt", detail["diagnostic"])
        self.assertNotIn("stdout", detail["diagnostic"])

        for call_id in ("c-local", "c-agg"):
            receipt = facts[call_id]["receipt"]
            for field in (
                "exit_code", "outcome", "duration_ms", "stdout_bytes",
                "backend",
            ):
                self.assertNotIn(field, receipt, call_id)

        # Projection + historical read keep the same disclosure scope: the
        # §4 receipt is embedded verbatim, raw execution fields never leak
        # back as projection metadata.
        for call_id in ("c-local", "c-agg", "c-detail"):
            projection = self._publish_and_read(
                runtime, queued, thread, facts[call_id],
            )
            diagnostics = projection["diagnostics"]
            self.assertEqual(
                {"receipt": facts[call_id]["receipt"]}, diagnostics, call_id,
            )
            if call_id != "c-detail":
                document = json.dumps(diagnostics, sort_keys=True)
                for field in ("exit_code", "outcome", "duration_ms"):
                    self.assertNotIn(f'"{field}"', document)
            if call_id == "c-local":
                # The withheld receipt must not even carry completion status.
                document = json.dumps(diagnostics, sort_keys=True)
                self.assertNotIn("completed", document)
                self.assertNotIn("failed", document)

    def test_proven_environment_keeps_the_excerpt_through_projection(
        self,
    ) -> None:
        registry = self._registry(
            (
                _profile(
                    "iso-detail",
                    "detailed",
                    manifest=("app.py",),
                    scratch_policy_ref="scratch/issue35",
                    audience_policy_ref="audience/issue35",
                    environment_ref="env/issue35",
                ),
            )
        )
        runtime, queued, thread, facts = self._run_turn(
            registry,
            [
                (
                    "c-iso",
                    "run_test_profile",
                    '{"profile_id": "iso-detail"}',
                ),
            ],
        )
        self.assertEqual(1, len(facts))
        receipt = facts["c-iso"]["receipt"]
        self.assertEqual("completed", receipt["execution_status"])
        self.assertEqual("failed", receipt["verdict"])
        self.assertEqual("available", receipt["diagnostic_status"])
        self.assertNotIn("environment_unproven", receipt)
        diagnostic = receipt["diagnostic"]
        self.assertTrue(diagnostic["isolated_workspace"])
        self.assertEqual("docker", diagnostic["backend"])
        self.assertIn(
            "AssertionError",
            json.dumps(diagnostic["diagnostics_excerpt"]),
        )

        projection = self._publish_and_read(runtime, queued, thread, facts["c-iso"])
        self.assertEqual({"receipt": receipt}, projection["diagnostics"])
        self.assertIn(
            "AssertionError",
            json.dumps(projection["diagnostics"]["receipt"]["diagnostic"]),
        )

    def test_unversioned_profile_refuses_execution_like_the_host_runner(
        self,
    ) -> None:
        registry = self._registry(
            (
                SandboxCommandProfile(
                    "no-version",
                    ("/usr/local/bin/python", "-c", "print('x')"),
                    release_mode="detailed",
                    audience_policy_ref="audience/issue35",
                    environment_ref="env/issue35",
                ),
            )
        )
        receipt = registry.execute(
            _call(
                "run_test_profile", {"profile_id": "no-version"}, "c-nover",
            ),
            context=_context(uuid4(), "c-nover"),
        )
        self.assertTrue(receipt.is_error, receipt.content)
        self.assertIn("profile_version_required", receipt.content)


def _docker_ready() -> bool:
    try:
        completed = subprocess.run(
            ("docker", "version", "--format", "{{.Server.Version}}"),
            capture_output=True,
            timeout=20,
        )
    except (OSError, subprocess.SubprocessError):
        return False
    return completed.returncode == 0


def _image_digest(image: str) -> str | None:
    try:
        completed = subprocess.run(
            ("docker", "image", "inspect", image, "--format", "{{.Id}}"),
            capture_output=True,
            timeout=30,
        )
    except (OSError, subprocess.SubprocessError):
        return None
    if completed.returncode != 0:
        return None
    return completed.stdout.decode().strip() or None


IMAGE = os.environ.get("SECCODE_TEST_IMAGE", "python:3.12-slim")


@unittest.skipUnless(
    _docker_ready(),
    "docker daemon unavailable: 真实容器集成验收需要 Docker 与本地镜像",
)
class ContainerReceiptRealDockerTest(unittest.TestCase):
    """Layer 2: the same receipt shapes against a real container."""

    def setUp(self) -> None:
        digest = _image_digest(IMAGE)
        if digest is None:
            raise unittest.SkipTest(f"local image {IMAGE} unavailable")
        self.image = digest
        temporary = tempfile.TemporaryDirectory(prefix="seccode-issue35-rt-")
        self.addCleanup(temporary.cleanup)
        self.base = Path(temporary.name)
        self.root = self.base / "repo"
        self.root.mkdir()
        (self.root / "fixture.txt").write_text("fixture\n", encoding="utf-8")
        _init_repo(self.root)
        self.store = SqliteEventStore(self.base / "store.sqlite3")

    def test_real_container_receipts_follow_the_contract(self) -> None:
        profiles = (
            SandboxCommandProfile(
                "real-local",
                (
                    "/usr/local/bin/python",
                    "-c",
                    "import sys; print('failed'); sys.exit(1)",
                ),
                timeout_seconds=60.0,
                profile_version="v1",
                release_mode="local_only",
            ),
            SandboxCommandProfile(
                "real-agg",
                (
                    "/usr/local/bin/python",
                    "-c",
                    "import sys; print('failed'); sys.exit(1)",
                ),
                timeout_seconds=60.0,
                profile_version="v1",
                release_mode="aggregate",
            ),
        )
        runner = DockerCommandRunner(
            self.root,
            profiles,
            self.store,
            self.image,
        )
        registry = build_verified_coding_tool_registry(
            self.root,
            command_runner=runner,
            required_test_profiles=tuple(
                profile.profile_id for profile in profiles
            ),
        )
        self.addCleanup(registry.close)
        run_id = uuid4()
        local = registry.execute(
            _call(
                "run_test_profile",
                {"profile_id": "real-local"},
                "c-real-local",
            ),
            context=_context(run_id, "c-real-local"),
        )
        self.assertFalse(local.is_error, local.content)
        local_receipt = json.loads(local.content)
        self.assertEqual("withheld", local_receipt["execution_status"])
        self.assertEqual({}, local_receipt["diagnostic"])
        self.assertIs(True, local_receipt["human_required"])

        aggregate = registry.execute(
            _call(
                "run_test_profile",
                {"profile_id": "real-agg"},
                "c-real-agg",
            ),
            context=_context(run_id, "c-real-agg"),
        )
        self.assertFalse(aggregate.is_error, aggregate.content)
        aggregate_receipt = json.loads(aggregate.content)
        self.assertEqual("completed", aggregate_receipt["execution_status"])
        self.assertEqual("failed", aggregate_receipt["verdict"])
        self.assertEqual({}, aggregate_receipt["diagnostic"])


if __name__ == "__main__":
    unittest.main()
