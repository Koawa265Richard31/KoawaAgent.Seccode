"""Issue #57 regression: tool receipts are issued by DATA CONTACT RANGE.

The profile (the data source) honestly declares what its run touches
(``data_contact``: disclosable / real / unknown); the caller never guesses.
Under RESTRICTED disclosure the §4 contract receipt splits into the three
classes of docs/open-active/model-disclosure.md §入口二:

- confirmed disclosable contact (shareable code + synthetic data): the FIRST
  receipt keeps the run status and the evidenced failing assertions (with
  test file/line), while the bounded stack head is published as
  REFERENCE-ONLY diagnostics - stripped from the delivery, persisted with
  the projection, readable through the by-reference read afterwards;
- known real environment/real business data contact: only the
  contract-approved fixed fields; logs, query results and stack stay local;
- unconfirmable contact range: the fixed notice only (never a verdict).

Historical reads RE-ADJUDICATE every served projection under the CURRENT
mode and recipient (with the contact declaration recorded at production
time) - a result first issued as fixed fields never yields a stack later,
and a full-origin body read under restricted is stripped.

Layers:
- pure units: the location-aware failure diagnostics walk, the config
  surface of the declaration, the read-view matrix, the MCP restricted cap;
- loop-driven acceptance (no Docker daemon): the fake docker CLI drives the
  real container backend through the normal registry entry, receipts flow
  through the real loop, delivery gate, projection publication and the
  by-reference read tool - the same receipt path the host runner walks
  (issue #35), so host and container stay consistent.
"""
from __future__ import annotations

import json
import shutil
import sys
import tempfile
import unittest
from pathlib import Path
from uuid import uuid4

from seccode.control.event_store import StreamId
from seccode.control.runtime import ThreadRuntime
from seccode.control.sqlite_store import SqliteEventStore
from seccode.disclosure import DisclosureMode, DisclosureRecipient
from seccode.execution.loop import AgentLoop, ToolExecutionContext
from seccode.execution.worker import TurnWorker
from seccode.ledger import LedgerExecutor, READ_ONLY_PROFILE, ToolLedgerStore
from seccode.mcp.release_rules import McpReleaseRule, build_envelope
from seccode.model.protocol import ModelCallRef, ToolCallItem
from seccode.recovery.store import CheckpointStore
from seccode.retrieval.projection import (
    DELIVERY_DECIDED_EVENT,
    build_test_fact_payload,
    delivery_view,
    lookup_projection,
    projection_read_view,
    scan_test_results,
)
from seccode.retrieval.result_read_tool import register_result_read_tool
from seccode.runtime.config_loading import load_runtime_config
from seccode.sandbox.protocol import SandboxCommandProfile
from seccode.sandbox.runtime import DockerCommandRunner
from seccode.sandbox.test_workspace import (
    extract_diagnostics,
    extract_failure_diagnostics,
)
from seccode.verification.release_contracts import (
    CONTACT_UNCONFIRMED,
    CONTACT_UNCONFIRMED_MESSAGE,
    RECEIPT_SCHEMA_VERSION,
)
from seccode.verification.runner import (
    CommandOutcome,
    CommandProfile,
    CommandResult,
    RepositoryTrust,
    TrustedCommandRunner,
)
from seccode.verification.tools import build_verified_coding_tool_registry
from seccode.tools.registry import ToolRegistry
from tests.test_agent_loop import ScriptedClient, _final_script, _tool_script
from tests.test_container_release_contracts import (
    IMAGE_ID,
    _write_fake_docker,
)
from tests.test_runtime_assembly import _init_repo
from tests.test_wp_d_projection import _memory

RECIPIENT = DisclosureRecipient("test", "model")

#: The SAME failing order test, run once against synthetic data and once
#: against real data (the declaration differs, not the assertion text).  The
#: traceback carries a test frame AND a business-source frame - both are
#: evidence the output itself provides.
SCENARIO = {
    "exit_code": 1,
    "stdout": (
        "Traceback (most recent call last):\n"
        "  File \"tests/test_orders.py\", line 12, in test_reject_negative_total\n"
        "    total = order_total(order)\n"
        "  File \"app/orders.py\", line 30, in order_total\n"
        "    raise ValueError(\"negative total\")\n"
        "ValueError: negative total\n"
        "\n"
        "----------------------------------------------------------------------\n"
        "Ran 1 test in 0.002s\n"
        "\n"
        "FAILED (failures=1)\n"
    ),
    "stderr": "",
}

_MANIFEST = ("app.py", "tests/test_orders.py")


def _sandbox_profile(
    profile_id: str,
    *,
    data_contact: str | None,
) -> SandboxCommandProfile:
    kwargs = dict(
        profile_id=profile_id,
        argv=(
            "/usr/local/bin/python", "-m", "unittest", "discover", "-s", "tests",
        ),
        timeout_seconds=30.0,
        environment=(("PYTHONDONTWRITEBYTECODE", "1"),),
        workspace_manifest=_MANIFEST,
        profile_version="v1",
        release_mode="detailed",
        audience_policy_ref="audience/issue57",
        environment_ref="env/issue57",
        scratch_policy_ref="scratch/issue57",
    )
    if data_contact is not None:
        kwargs["data_contact"] = data_contact
    return SandboxCommandProfile(**kwargs)


def _call(name: str, arguments: dict[str, object], call_id: str) -> ToolCallItem:
    return ToolCallItem(
        0,
        f"item-{call_id}",
        call_id,
        name,
        json.dumps(arguments, ensure_ascii=False, separators=(",", ":")),
    )


def _context(run_id, call_id: str, *, turn_id=None) -> ToolExecutionContext:
    model_turn_id = uuid4()
    return ToolExecutionContext(
        run_id,
        model_turn_id,
        1,
        ModelCallRef(model_turn_id, call_id),
        turn_id=turn_id,
        execution_id=uuid4(),
    )


class _ScriptedContractRunner:
    """A runner test double with the release-contract accessor.

    Mirrors ``TrustedCommandRunner.release_contract`` for the single
    profile it registers, and replays queued CommandResults verbatim - so
    receipt issuance can be exercised at the registry boundary without a
    real process.
    """

    def __init__(self, profile: CommandProfile, results: list[CommandResult]):
        self._profile = profile
        self._results = list(results)

    @property
    def profile_ids(self) -> tuple[str, ...]:
        return (self._profile.profile_id,)

    def validate_profile(self, profile_id: str) -> None:
        if profile_id != self._profile.profile_id:
            raise Exception("unknown_command_profile")

    def release_contract(self, profile_id: str):
        from seccode.verification.release_contracts import (
            DataContact,
            ProfileReleaseContract,
            ReleaseMode,
        )

        return ProfileReleaseContract(
            profile_id=self._profile.profile_id,
            profile_version=self._profile.profile_version,
            audience_policy_ref=self._profile.audience_policy_ref,
            input_policy_ref=self._profile.input_policy_ref,
            candidate_admission_ref=self._profile.candidate_admission_ref,
            environment_ref=self._profile.environment_ref,
            release_mode=ReleaseMode(self._profile.release_mode or "local_only"),
            release_fields=self._profile.release_fields,
            producer_rules=self._profile.producer_rules,
            scratch_policy_ref=self._profile.scratch_policy_ref,
            budget_policy_ref=self._profile.budget_policy_ref,
            data_contact=DataContact(self._profile.data_contact),
            sensitive=self._profile.sensitive,
        )

    def run(self, profile_id, *, progress_guard=None, execution_id=None):
        del progress_guard, execution_id
        return self._results.pop(0)


class FailureLocationExtractionTest(unittest.TestCase):
    """The bounded walk serves both receipt shapes; locations ride only
    when the run's own output evidences them."""

    def test_unittest_traceback_pins_test_file_and_line(self) -> None:
        text = SCENARIO["stdout"]
        structured = extract_failure_diagnostics(text)
        exception_entries = [
            entry for entry in structured["assertions"] if entry["exception"]
        ]
        self.assertEqual(1, len(exception_entries))
        entry = exception_entries[0]
        self.assertIn("ValueError: negative total", entry["text"])
        # The exception location comes from the deepest evidenced frame.
        self.assertEqual("app/orders.py", entry["file"])
        self.assertEqual(30, entry["line"])
        # The test frame rides the reference stack, never inferred.
        self.assertTrue(
            any("tests/test_orders.py" in line for line in structured["stack_head"]),
            structured["stack_head"],
        )

    def test_pytest_trailing_location_and_summary_file(self) -> None:
        text = (
            "_______ test_total _______\n"
            "\n"
            "E       AssertionError: assert -5 == 5\n"
            "\n"
            "tests/test_orders.py:42: AssertionError\n"
            "====== short test summary info ======\n"
            "FAILED tests/test_orders.py::test_total - AssertionError: assert -5 == 5\n"
        )
        structured = extract_failure_diagnostics(text)
        located = {
            entry["text"]: (entry["file"], entry["line"])
            for entry in structured["assertions"]
        }
        self.assertEqual(
            ("tests/test_orders.py", 42),
            located["tests/test_orders.py:42: AssertionError"],
        )
        # The summary line names the test file reliably; no line number.
        summary = next(
            key for key in located if key.startswith("FAILED tests/")
        )
        self.assertEqual(("tests/test_orders.py", None), located[summary])
        # The bare E-line has no location evidence of its own.
        self.assertEqual((None, None), located["E       AssertionError: assert -5 == 5"])

    def test_lines_without_location_evidence_carry_none(self) -> None:
        text = "AssertionError: 3 != 5\nFAILED (failures=1)\n"
        structured = extract_failure_diagnostics(text)
        for entry in structured["assertions"]:
            self.assertIsNone(entry["file"])
            self.assertIsNone(entry["line"])

    def test_legacy_excerpt_shape_is_preserved(self) -> None:
        # extract_diagnostics keeps its exact legacy contract: plain texts
        # only, and the traceback exception line stays stack evidence.
        legacy = extract_diagnostics(SCENARIO["stdout"])
        self.assertNotIn("ValueError: negative total", legacy["assertions"])
        self.assertTrue(
            any(
                "tests/test_orders.py" in line
                for line in legacy["stack_head"]
            )
        )
        self.assertIn("FAILED (failures=1)", legacy["assertions"])
        self.assertIn("stack_head", legacy)


class ContactDeclarationConfigTest(unittest.TestCase):
    """The declaration is trusted, config-loaded surface: invalid values
    fail closed at load, unknown is the default, both runners mirror it."""

    def setUp(self) -> None:
        temporary = tempfile.TemporaryDirectory(prefix="seccode-i57-cfg-")
        self.addCleanup(temporary.cleanup)
        self.base = Path(temporary.name)

    def _load(self, data_contact):
        profile = {
            "profile_id": "orders",
            "argv": [str(Path(sys.executable).resolve()), "-B"],
            "profile_version": "v1",
            "release_mode": "aggregate",
        }
        if data_contact is not None:
            profile["data_contact"] = data_contact
        document = {
            "repo": str(self.base / "repo"),
            "db": str(self.base / "wire.sqlite3"),
            "provider": {
                "base_url": "http://127.0.0.1:1/v1",
                "api_key_env": "WIRE_TEST_KEY",
                "model": "wire-model",
            },
            "sandbox": {
                "runner": "host",
                "host_trust": "builtin_fixture",
            },
            "test_profiles": [profile],
            "policy": {},
        }
        config_path = self.base / "config.json"
        config_path.write_text(json.dumps(document), encoding="utf-8")
        return load_runtime_config(config_path)

    def test_invalid_declaration_fails_closed(self) -> None:
        from seccode.runtime.config_models import RuntimeConfigError

        with self.assertRaises(RuntimeConfigError) as caught:
            self._load("shareable")
        self.assertEqual("invalid_data_contact", caught.exception.code)

    def test_missing_declaration_stays_unknown(self) -> None:
        config = self._load(None)
        self.assertEqual("unknown", config.test_profiles[0].data_contact)

    def test_declared_value_survives_config_load(self) -> None:
        config = self._load("disclosable")
        self.assertEqual("disclosable", config.test_profiles[0].data_contact)

    def test_runner_mirrors_the_declaration_into_the_contract(self) -> None:
        from seccode.verification.release_contracts import DataContact

        profile = CommandProfile(
            "orders",
            (sys.executable, "-c", "print('x')"),
            profile_version="v1",
            release_mode="aggregate",
            data_contact="disclosable",
        )
        with tempfile.TemporaryDirectory(prefix="seccode-i57-run-") as tmp:
            runner = TrustedCommandRunner(
                tmp, (profile,), trust=RepositoryTrust.USER_CONFIRMED,
            )
            contract = runner.release_contract("orders")
        self.assertIs(DataContact.DISCLOSABLE, contract.data_contact)

    def test_invalid_profile_declaration_is_refused_at_construction(self) -> None:
        from seccode.verification.runner import CommandRunnerError
        from seccode.sandbox.protocol import SandboxError

        with self.assertRaises(CommandRunnerError) as caught:
            CommandProfile(
                "orders",
                (sys.executable, "-c", "print('x')"),
                data_contact="maybe",
            )
        self.assertEqual("invalid_data_contact", caught.exception.code)
        with self.assertRaises(SandboxError) as caught:
            _sandbox_profile("orders", data_contact="shareable")
        self.assertEqual("invalid_data_contact", caught.exception.code)


class ContactRangeReceiptAcceptanceTest(unittest.TestCase):
    """Loop-driven acceptance: one order-fix test profile family, the same
    failing run declared synthetic vs real vs undeclared, receipts and
    reads compared."""

    def setUp(self) -> None:
        if shutil.which("git") is None:
            raise unittest.SkipTest("git is not installed")
        temporary = tempfile.TemporaryDirectory(prefix="seccode-issue57-")
        self.addCleanup(temporary.cleanup)
        self.base = Path(temporary.name)
        self.root = self.base / "repo"
        (self.root / "tests").mkdir(parents=True)
        (self.root / "app.py").write_text(
            "def order_total(order):\n"
            "    if order[\"total\"] < 0:\n"
            "        raise ValueError(\"negative total\")\n"
            "    return order[\"total\"]\n",
            encoding="utf-8",
        )
        (self.root / "tests" / "test_orders.py").write_text(
            "import unittest\n"
            "from app import order_total\n"
            "\n"
            "class OrderTest(unittest.TestCase):\n"
            "    def test_reject_negative_total(self):\n"
            "        order_total({\"total\": -5})\n",
            encoding="utf-8",
        )
        _init_repo(self.root)
        self.wrapper = _write_fake_docker(self.base / "docker-cli")
        # The SAME failing run for every declaration (same order test).
        (self.base / "docker-cli" / "scenario.json").write_text(
            json.dumps(SCENARIO), encoding="utf-8",
        )
        self.store = SqliteEventStore(self.base / "store.sqlite3")

    def _registry(self, profiles, *, disclosure_mode=DisclosureMode.RESTRICTED):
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
            disclosure_mode=disclosure_mode,
            recipient=RECIPIENT,
        )
        self.addCleanup(registry.close)
        return registry

    def _run_turn(self, registry, calls, *, disclosure_mode=DisclosureMode.RESTRICTED):
        """Record receipts through the real loop + delivery gate."""

        from seccode.retrieval.projection import make_test_receipt_publisher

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
            _tool_script(calls, "issue57-tools"),
            _final_script("done", "issue57-final"),
        ]
        loop = AgentLoop(
            ScriptedClient(*scripts),
            tool_executor=executor,
            memory=_memory(),
            disclosure_mode=disclosure_mode,
            recipient=RECIPIENT,
            result_projection_publisher=make_test_receipt_publisher(
                self.store,
                ledger,
                runtime,
                disclosure_mode=disclosure_mode,
                recipient=RECIPIENT,
            ),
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
        deliveries = _delivery_contents(self.store, queued.turn_id)
        return runtime, queued, thread, {
            fact["call_id"]: fact for fact in scan.facts
        }, deliveries

    def test_three_classes_are_issued_by_the_declared_contact(self) -> None:
        registry = self._registry(
            (
                _sandbox_profile("orders-synthetic", data_contact="disclosable"),
                _sandbox_profile("orders-real", data_contact="real"),
                _sandbox_profile("orders-undeclared", data_contact=None),
            ),
        )
        runtime, queued, thread, facts, deliveries = self._run_turn(
            registry,
            [
                ("c-syn", "run_test_profile", '{"profile_id": "orders-synthetic"}'),
                ("c-real", "run_test_profile", '{"profile_id": "orders-real"}'),
                ("c-unknown", "run_test_profile", '{"profile_id": "orders-undeclared"}'),
            ],
        )
        self.assertEqual(3, len(facts))

        # Class 1 - confirmed disclosable: status + evidenced assertions,
        # stack published as REFERENCE-ONLY diagnostics.
        synthetic = facts["c-syn"]["receipt"]
        self.assertEqual(RECEIPT_SCHEMA_VERSION, synthetic["schema_version"])
        self.assertEqual("completed", synthetic["execution_status"])
        self.assertEqual("failed", synthetic["verdict"])
        self.assertEqual("disclosable", synthetic["data_contact"])
        excerpt = synthetic["diagnostic"]["diagnostics_excerpt"]
        located = [
            entry for entry in excerpt["assertions"]
            if entry["text"] == "ValueError: negative total"
        ]
        self.assertEqual(1, len(located), excerpt)
        self.assertEqual("app/orders.py", located[0]["file"])
        self.assertEqual(30, located[0]["line"])
        self.assertIsInstance(located[0]["line"], int)
        # The stack head is NOT in the first receipt...
        self.assertNotIn("stack_head", excerpt)
        # ...it is published reference-only, with the evidenced frames.
        reference = synthetic["reference_diagnostics"]
        self.assertTrue(reference["stack_head"], reference)
        self.assertTrue(
            any("tests/test_orders.py" in line for line in reference["stack_head"])
        )
        self.assertTrue(
            any("app/orders.py" in line for line in reference["stack_head"])
        )

        # Class 2 - known real-data contact: contract-approved fixed fields
        # only; the output body (logs, stack) stays local.
        real = facts["c-real"]["receipt"]
        self.assertEqual("completed", real["execution_status"])
        self.assertEqual("failed", real["verdict"])
        self.assertEqual("real", real["data_contact"])
        self.assertNotIn("diagnostics_excerpt", real["diagnostic"])
        self.assertNotIn("reference_diagnostics", real)
        self.assertIn("exit_code", real["diagnostic"])

        # Class 3 - unconfirmable contact: the fixed notice only.
        unknown = facts["c-unknown"]["receipt"]
        self.assertEqual(CONTACT_UNCONFIRMED, unknown["availability"])
        self.assertEqual(CONTACT_UNCONFIRMED_MESSAGE, unknown["message"])
        self.assertEqual("unknown", unknown["data_contact"])
        self.assertNotIn("execution_status", unknown)
        self.assertNotIn("verdict", unknown)
        self.assertNotIn("diagnostic", unknown)
        self.assertNotIn("reference_diagnostics", unknown)

        # The FIRST delivery never carries the reference-only stack.
        delivered_synthetic = json.loads(deliveries["c-syn"])
        delivered_receipt = delivered_synthetic["diagnostics"]["receipt"]
        self.assertNotIn("reference_diagnostics", delivered_receipt)
        self.assertIn("diagnostics_excerpt", delivered_receipt["diagnostic"])
        self.assertEqual(
            json.loads(json.dumps(synthetic["diagnostic"])),
            delivered_receipt["diagnostic"],
        )
        delivered_real = json.loads(deliveries["c-real"])
        self.assertNotIn(
            "diagnostics_excerpt",
            delivered_real["diagnostics"]["receipt"]["diagnostic"],
        )
        delivered_unknown = json.loads(deliveries["c-unknown"])
        self.assertEqual(
            CONTACT_UNCONFIRMED_MESSAGE,
            delivered_unknown["diagnostics"]["receipt"]["message"],
        )

        # The projection persists the declaration WITH the receipt, and the
        # by-reference read re-adjudicates under the CURRENT mode.
        for call_id in ("c-syn", "c-real", "c-unknown"):
            served = lookup_projection(
                self.store, queued.turn_id, call_id,
                facts[call_id]["model_turn_id"],
            )
            self.assertEqual("published", served["availability"], call_id)
            projection = served["projection"]
            self.assertEqual(
                facts[call_id]["receipt"]["data_contact"],
                projection["data_contact"],
                call_id,
            )
        synthetic_projection = lookup_projection(
            self.store, queued.turn_id, "c-syn",
            facts["c-syn"]["model_turn_id"],
        )["projection"]
        viewed = projection_read_view(
            synthetic_projection, DisclosureMode.RESTRICTED, recipient=RECIPIENT,
        )
        # Disclosable contact: the reference stack stays readable by
        # reference under the current restricted mode.
        self.assertIn(
            "reference_diagnostics",
            viewed["diagnostics"]["receipt"],
        )
        self.assertTrue(
            any(
                "app/orders.py" in line
                for line in viewed["diagnostics"]["receipt"][
                    "reference_diagnostics"
                ]["stack_head"]
            )
        )
        # First-issued fixed fields never yield a stack - under ANY current
        # mode: the real-contact projection carries no body to serve.
        real_projection = lookup_projection(
            self.store, queued.turn_id, "c-real",
            facts["c-real"]["model_turn_id"],
        )["projection"]
        for mode in (DisclosureMode.RESTRICTED, DisclosureMode.FULL):
            viewed_real = projection_read_view(
                real_projection, mode, recipient=RECIPIENT,
            )
            receipt = viewed_real["diagnostics"]["receipt"]
            self.assertNotIn("diagnostics_excerpt", receipt["diagnostic"], mode)
            self.assertNotIn("reference_diagnostics", receipt, mode)
        # The undeclared notice is served verbatim.
        unknown_projection = lookup_projection(
            self.store, queued.turn_id, "c-unknown",
            facts["c-unknown"]["model_turn_id"],
        )["projection"]
        viewed_unknown = projection_read_view(
            unknown_projection, DisclosureMode.RESTRICTED, recipient=RECIPIENT,
        )
        self.assertEqual(
            CONTACT_UNCONFIRMED,
            viewed_unknown["diagnostics"]["receipt"]["availability"],
        )

    def test_read_tool_re_adjudicates_under_the_current_mode(self) -> None:
        registry = self._registry(
            (_sandbox_profile("orders-synthetic", data_contact="disclosable"),),
        )
        runtime, queued, thread, facts, deliveries = self._run_turn(
            registry,
            [
                ("c-syn", "run_test_profile", '{"profile_id": "orders-synthetic"}'),
            ],
        )
        model_turn_id = facts["c-syn"]["model_turn_id"]
        read_registry = ToolRegistry()
        register_result_read_tool(
            read_registry,
            store=self.store,
            runtime=runtime,
            disclosure_mode=DisclosureMode.RESTRICTED,
            recipient=RECIPIENT,
        )
        context = _context(uuid4(), "c-read", turn_id=queued.turn_id)
        result = read_registry.execute(
            _call(
                "read_result_projection",
                {
                    "turn_id": str(queued.turn_id),
                    "call_id": "c-syn",
                    "model_turn_id": model_turn_id,
                },
                "c-read",
            ),
            context=context,
        )
        self.assertFalse(result.is_error, result.content)
        document = json.loads(result.content)
        self.assertEqual("published", document["availability"])
        receipt = document["projection"]["diagnostics"]["receipt"]
        # The stack is reachable BY REFERENCE under the restricted mode.
        self.assertIn("reference_diagnostics", receipt)
        # ...but the first delivery for the SAME result never had it.
        self.assertNotIn(
            "reference_diagnostics", json.loads(deliveries["c-syn"])[
                "diagnostics"
            ]["receipt"],
        )

    def test_full_mode_receipts_keep_the_contract_shape(self) -> None:
        registry = self._registry(
            (
                _sandbox_profile("orders-synthetic", data_contact="disclosable"),
                _sandbox_profile("orders-undeclared", data_contact=None),
            ),
            disclosure_mode=DisclosureMode.FULL,
        )
        runtime, queued, thread, facts, deliveries = self._run_turn(
            registry,
            [
                ("c-syn", "run_test_profile", '{"profile_id": "orders-synthetic"}'),
                ("c-unknown", "run_test_profile", '{"profile_id": "orders-undeclared"}'),
            ],
            disclosure_mode=DisclosureMode.FULL,
        )
        synthetic = facts["c-syn"]["receipt"]
        # Full mode: the legacy excerpt shape (plain texts + stack head)
        # and no reference-only split.
        excerpt = synthetic["diagnostic"]["diagnostics_excerpt"]
        self.assertIn("stack_head", excerpt)
        # Evidence-backed frames ride the legacy stack head (both the test
        # frame and the business frame the traceback shows).
        self.assertTrue(
            any(
                "tests/test_orders.py" in line
                for line in excerpt["stack_head"]
            )
        )
        self.assertTrue(
            any("app/orders.py" in line for line in excerpt["stack_head"])
        )
        self.assertNotIn("reference_diagnostics", synthetic)
        self.assertEqual("disclosable", synthetic["data_contact"])
        # No notice substitution under full mode.
        unknown = facts["c-unknown"]["receipt"]
        self.assertEqual("completed", unknown["execution_status"])
        self.assertNotIn("availability", unknown)

    def test_broken_input_premise_downgrades_to_unconfirmed(self) -> None:
        # The declared disclosable premise broke mid-run (a frozen input
        # changed): the receipt cannot confirm the declaration any more.
        profile = CommandProfile(
            "orders-synthetic",
            (sys.executable, "-c", "print('x')"),
            profile_version="v1",
            release_mode="detailed",
            audience_policy_ref="audience/issue57",
            environment_ref="env/issue57",
            data_contact="disclosable",
        )
        results = [
            CommandResult(
                profile_id="orders-synthetic",
                outcome=CommandOutcome.FAILED,
                exit_code=1,
                stdout=SCENARIO["stdout"],
                stderr="",
                stdout_bytes=len(SCENARIO["stdout"].encode()),
                stderr_bytes=0,
                stdout_truncated=False,
                stderr_truncated=False,
                duration_ms=5,
                argv=profile.argv,
                timeout_seconds=10.0,
                backend="docker",
                immutable_image_id="sha256:" + "1" * 64,
                isolated_workspace=True,
                inputs_changed=True,
            ),
        ]
        runner = _ScriptedContractRunner(profile, results)
        registry = build_verified_coding_tool_registry(
            self.root,
            command_runner=runner,
            required_test_profiles=("orders-synthetic",),
            disclosure_mode=DisclosureMode.RESTRICTED,
            recipient=RECIPIENT,
        )
        self.addCleanup(registry.close)
        result = registry.execute(
            _call(
                "run_test_profile", {"profile_id": "orders-synthetic"}, "c-broken",
            ),
            context=_context(uuid4(), "c-broken"),
        )
        self.assertFalse(result.is_error, result.content)
        receipt = json.loads(result.content)
        self.assertEqual(CONTACT_UNCONFIRMED, receipt["availability"])
        self.assertEqual(CONTACT_UNCONFIRMED_MESSAGE, receipt["message"])
        self.assertEqual("unknown", receipt["data_contact"])
        self.assertNotIn("diagnostic", receipt)

    def test_declared_contact_alone_does_not_release_the_body_on_host(self) -> None:
        # The declaration says WHAT data class; the contract still proves
        # the run stayed in a verified environment before any body is
        # released (host runs carry no such proof -> limited -> fixed
        # fields only).
        profile = CommandProfile(
            "orders-host",
            (sys.executable, "-c", "print('x')"),
            profile_version="v1",
            release_mode="detailed",
            audience_policy_ref="audience/issue57",
            environment_ref="env/issue57",
            data_contact="disclosable",
        )
        results = [
            CommandResult(
                profile_id="orders-host",
                outcome=CommandOutcome.FAILED,
                exit_code=1,
                stdout=SCENARIO["stdout"],
                stderr="",
                stdout_bytes=len(SCENARIO["stdout"].encode()),
                stderr_bytes=0,
                stdout_truncated=False,
                stderr_truncated=False,
                duration_ms=5,
                argv=profile.argv,
                timeout_seconds=10.0,
                backend="host",
            ),
        ]
        runner = _ScriptedContractRunner(profile, results)
        registry = build_verified_coding_tool_registry(
            self.root,
            command_runner=runner,
            required_test_profiles=("orders-host",),
            disclosure_mode=DisclosureMode.RESTRICTED,
            recipient=RECIPIENT,
        )
        self.addCleanup(registry.close)
        result = registry.execute(
            _call(
                "run_test_profile", {"profile_id": "orders-host"}, "c-host",
            ),
            context=_context(uuid4(), "c-host"),
        )
        receipt = json.loads(result.content)
        self.assertEqual("disclosable", receipt["data_contact"])
        self.assertEqual("completed", receipt["execution_status"])
        self.assertEqual("failed", receipt["verdict"])
        self.assertNotIn("diagnostics_excerpt", receipt["diagnostic"])
        self.assertNotIn("reference_diagnostics", receipt)
        # The container backend yields the assertions for the SAME setup
        # (covered by the acceptance class above) - the host and container
        # receipts walk the same contract path and differ only by proof.

    def test_contract_field_filter_gates_the_reference_stack_too(self) -> None:
        # §2: release_fields unlisted -> fields are not shown to the model.
        # The reference-only stack is the excerpt slot's body class, so a
        # contract that excludes diagnostics_excerpt keeps the stack local
        # as well - both in the receipt and through the reference read.
        profile = CommandProfile(
            "orders-gated",
            (sys.executable, "-c", "print('x')"),
            profile_version="v1",
            release_mode="detailed",
            audience_policy_ref="audience/issue57",
            environment_ref="env/issue57",
            release_fields=("exit_code",),
            data_contact="disclosable",
        )
        results = [
            CommandResult(
                profile_id="orders-gated",
                outcome=CommandOutcome.FAILED,
                exit_code=1,
                stdout=SCENARIO["stdout"],
                stderr="",
                stdout_bytes=len(SCENARIO["stdout"].encode()),
                stderr_bytes=0,
                stdout_truncated=False,
                stderr_truncated=False,
                duration_ms=5,
                argv=profile.argv,
                timeout_seconds=10.0,
                backend="docker",
                immutable_image_id="sha256:" + "1" * 64,
                isolated_workspace=True,
            ),
        ]
        runner = _ScriptedContractRunner(profile, results)
        registry = build_verified_coding_tool_registry(
            self.root,
            command_runner=runner,
            required_test_profiles=("orders-gated",),
            disclosure_mode=DisclosureMode.RESTRICTED,
            recipient=RECIPIENT,
        )
        self.addCleanup(registry.close)
        result = registry.execute(
            _call(
                "run_test_profile", {"profile_id": "orders-gated"}, "c-gated",
            ),
            context=_context(uuid4(), "c-gated"),
        )
        self.assertFalse(result.is_error, result.content)
        receipt = json.loads(result.content)
        self.assertEqual("disclosable", receipt["data_contact"])
        self.assertEqual("completed", receipt["execution_status"])
        self.assertEqual("failed", receipt["verdict"])
        # The excerpt slot is contract-filtered out...
        self.assertEqual(["exit_code"], sorted(receipt["diagnostic"]))
        # ...and the same-class reference stack never releases either.
        self.assertNotIn("reference_diagnostics", receipt)
        self.assertNotIn("stack_head", json.dumps(receipt))


class DeliveryBackfillViewTest(unittest.TestCase):
    """崩溃窗口(投影已发布、delivery-decided 写入前)的补账首投与循环内
    首投走同一个 delivery_view:reference-only stack 不随首投进入模型上下文,
    只能按结果引用读取 (issue #57)."""

    def setUp(self) -> None:
        if shutil.which("git") is None:
            raise unittest.SkipTest("git is not installed")
        temporary = tempfile.TemporaryDirectory(prefix="seccode-i57-backfill-")
        self.addCleanup(temporary.cleanup)
        self.base = Path(temporary.name)
        self.root = self.base / "repo"
        (self.root / "tests").mkdir(parents=True)
        (self.root / "app.py").write_text("value = 1\n", encoding="utf-8")
        (self.root / "tests" / "test_orders.py").write_text(
            "import unittest\n", encoding="utf-8",
        )
        _init_repo(self.root)
        self.wrapper = _write_fake_docker(self.base / "docker-cli")
        (self.base / "docker-cli" / "scenario.json").write_text(
            json.dumps(SCENARIO), encoding="utf-8",
        )
        self.store = SqliteEventStore(self.base / "store.sqlite3")

    def test_backfill_first_delivery_never_carries_the_reference_stack(
        self,
    ) -> None:
        from seccode.recovery.delivery import backfill_delivery_decisions
        from seccode.retrieval.projection import (
            DELIVERY_DECIDED_EVENT,
            DELIVERY_RECEIPT,
            publish_test_fact,
        )

        # The loop records the receipt fact WITHOUT any delivery decision
        # (no in-loop publisher wired): publish succeeded, crash before the
        # delivery-decided write.
        registry = build_verified_coding_tool_registry(
            self.root,
            command_runner=DockerCommandRunner(
                self.root,
                (
                    _sandbox_profile(
                        "orders-synthetic", data_contact="disclosable",
                    ),
                ),
                self.store,
                IMAGE_ID,
                docker_executable=self.wrapper,
            ),
            required_test_profiles=("orders-synthetic",),
            disclosure_mode=DisclosureMode.RESTRICTED,
            recipient=RECIPIENT,
        )
        self.addCleanup(registry.close)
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
        loop = AgentLoop(
            ScriptedClient(
                _tool_script(
                    [
                        (
                            "c-syn",
                            "run_test_profile",
                            '{"profile_id": "orders-synthetic"}',
                        ),
                    ],
                    "issue57-backfill-tools",
                ),
                _final_script("done", "issue57-backfill-final"),
            ),
            tool_executor=executor,
            memory=_memory(),
            disclosure_mode=DisclosureMode.RESTRICTED,
            recipient=RECIPIENT,
        )
        worker = TurnWorker(
            runtime, loop, provider="test", model="model",
            checkpoint_store=CheckpointStore(self.store),
        )
        result = worker.execute(queued.turn_id, queued.version)
        self.assertEqual("completed", result.turn.status.value, result)

        # Terminal catch-up publishes the fact's projection (restricted).
        scan = scan_test_results(self.store, queued.turn_id)
        self.assertEqual(1, len(scan.facts), scan)
        fact = {**scan.facts[0], "turn_id": str(queued.turn_id)}
        published = publish_test_fact(
            self.store,
            turn_id=queued.turn_id,
            thread_id=thread.thread_id,
            run_id=runtime.get_turn(queued.turn_id).current_run_id,
            fact=fact,
            disclosure_mode=DisclosureMode.RESTRICTED,
            recipient=RECIPIENT,
        )
        self.assertTrue(published, published)

        # Recovery backfill decides the pending first delivery.
        events = _execution_events(self.store, queued.turn_id)
        backfill_delivery_decisions(
            self.store,
            turn_id=queued.turn_id,
            thread_id=thread.thread_id,
            run_id=queued.current_run_id,
            events=events,
        )
        decisions = [
            dict(event.payload)
            for event in _execution_events(self.store, queued.turn_id)
            if event.event_type == DELIVERY_DECIDED_EVENT
        ]
        self.assertEqual(1, len(decisions), decisions)
        self.assertEqual(DELIVERY_RECEIPT, decisions[0]["delivery"])
        delivered = json.loads(decisions[0]["delivered_content"])
        receipt = delivered["diagnostics"]["receipt"]
        # The first delivery matches the in-loop view: status + evidenced
        # assertions, never the reference-only stack.
        self.assertNotIn("reference_diagnostics", receipt)
        self.assertIn("diagnostics_excerpt", receipt["diagnostic"])
        # ...while the by-reference read of the SAME projection still
        # serves the stack under the current restricted mode.
        served = lookup_projection(
            self.store, queued.turn_id, "c-syn", fact["model_turn_id"],
        )
        self.assertEqual("published", served["availability"], served)
        viewed = projection_read_view(
            served["projection"], DisclosureMode.RESTRICTED,
            recipient=RECIPIENT,
        )
        self.assertIn(
            "reference_diagnostics", viewed["diagnostics"]["receipt"],
        )


class HistoricalReadAdjudicationTest(unittest.TestCase):
    """历史读取按当前模式重新裁决,不能只信当时的结论 (issue #57)."""

    def _payload(
        self,
        *,
        producing_mode: str | None,
        data_contact: str | None,
        receipt: dict,
    ) -> dict:
        from seccode.disclosure import DisclosureMode as Mode
        from seccode.retrieval.projection import build_published_payload

        payload = build_published_payload(
            source_kind="test",
            call_id="c1",
            diagnostics={"receipt": receipt},
            body_ref={
                "stream": "run-execution",
                "turn_id": "turn",
                "model_turn_id": "mt",
                "source_content_sha256": "a" * 64,
            },
            disclosure_mode=Mode(producing_mode) if producing_mode else Mode.RESTRICTED,
            data_contact=data_contact,
        )
        if producing_mode is None:
            payload.pop("disclosure_mode", None)
        if data_contact is None:
            payload.pop("data_contact", None)
        return payload

    @staticmethod
    def _full_receipt() -> dict:
        return {
            "schema_version": RECEIPT_SCHEMA_VERSION,
            "profile_id": "orders",
            "test_output_policy": "test-output-policy-v1",
            "data_contact": "real",
            "execution_status": "completed",
            "verdict": "failed",
            "diagnostic_status": "available",
            "diagnostic": {
                "exit_code": 1,
                "diagnostics_excerpt": {
                    "assertions": ["AssertionError: boom"],
                    "stack_head": ["Traceback (most recent call last):"],
                },
            },
            "applicability": {"profile_id": "orders", "profile_version": "v1"},
        }

    def test_full_origin_real_contact_body_is_stripped_when_restricted(self) -> None:
        payload = self._payload(
            producing_mode="full",
            data_contact="real",
            receipt=self._full_receipt(),
        )
        viewed = projection_read_view(
            payload, DisclosureMode.RESTRICTED, recipient=RECIPIENT,
        )
        receipt = viewed["diagnostics"]["receipt"]
        self.assertNotIn("diagnostics_excerpt", receipt["diagnostic"])
        self.assertIn("exit_code", receipt["diagnostic"])
        self.assertEqual("completed", receipt["execution_status"])
        # The immutable payload is not mutated by the view.
        self.assertIn(
            "diagnostics_excerpt",
            payload["diagnostics"]["receipt"]["diagnostic"],
        )
        # ...and under the current full mode the published body serves.
        viewed_full = projection_read_view(
            payload, DisclosureMode.FULL, recipient=RECIPIENT,
        )
        self.assertIn(
            "diagnostics_excerpt",
            viewed_full["diagnostics"]["receipt"]["diagnostic"],
        )

    def test_disclosable_contact_keeps_the_reference_stack_when_restricted(
        self,
    ) -> None:
        receipt = self._full_receipt()
        receipt["data_contact"] = "disclosable"
        receipt["reference_diagnostics"] = {
            "stack_head": ["Traceback (most recent call last):"],
        }
        payload = self._payload(
            producing_mode="restricted",
            data_contact="disclosable",
            receipt=receipt,
        )
        viewed = projection_read_view(
            payload, DisclosureMode.RESTRICTED, recipient=RECIPIENT,
        )
        self.assertIn(
            "reference_diagnostics", viewed["diagnostics"]["receipt"],
        )

    def test_legacy_projection_without_declaration_is_body_free_when_restricted(
        self,
    ) -> None:
        payload = self._payload(
            producing_mode=None,
            data_contact=None,
            receipt=self._full_receipt(),
        )
        viewed = projection_read_view(
            payload, DisclosureMode.RESTRICTED, recipient=RECIPIENT,
        )
        self.assertNotIn(
            "diagnostics_excerpt",
            viewed["diagnostics"]["receipt"]["diagnostic"],
        )
        # Pre-upgrade behaviour under full mode stays available (never
        # marked full-origin).
        viewed_full = projection_read_view(
            payload, DisclosureMode.FULL, recipient=RECIPIENT,
        )
        self.assertIn(
            "diagnostics_excerpt",
            viewed_full["diagnostics"]["receipt"]["diagnostic"],
        )

    def test_recipient_mismatch_keeps_fixed_fields_only(self) -> None:
        from seccode.retrieval.projection import build_published_payload
        from seccode.disclosure import DisclosureMode as Mode

        receipt = self._full_receipt()
        receipt["reference_diagnostics"] = {
            "stack_head": ["Traceback (most recent call last):"],
        }
        payload = build_published_payload(
            source_kind="test",
            call_id="c1",
            diagnostics={"receipt": receipt},
            body_ref={
                "stream": "run-execution",
                "turn_id": "turn",
                "model_turn_id": "mt",
                "source_content_sha256": "a" * 64,
            },
            disclosure_mode=Mode.RESTRICTED,
            recipient=DisclosureRecipient("other", "model"),
            data_contact="disclosable",
        )
        viewed = projection_read_view(
            payload, DisclosureMode.RESTRICTED, recipient=RECIPIENT,
        )
        receipt_view = viewed["diagnostics"]["receipt"]
        self.assertNotIn("reference_diagnostics", receipt_view)
        self.assertNotIn("diagnostics_excerpt", receipt_view["diagnostic"])
        self.assertEqual("completed", receipt_view["execution_status"])

    def test_delivery_view_strips_only_the_reference_section(self) -> None:
        receipt = self._full_receipt()
        receipt["reference_diagnostics"] = {"stack_head": ["File \"a\", line 1"]}
        payload = self._payload(
            producing_mode="restricted",
            data_contact="disclosable",
            receipt=receipt,
        )
        delivered = delivery_view(payload)
        self.assertNotIn(
            "reference_diagnostics", delivered["diagnostics"]["receipt"],
        )
        self.assertIn(
            "diagnostics_excerpt",
            delivered["diagnostics"]["receipt"]["diagnostic"],
        )
        # A payload without the section is delivered byte-identical.
        plain = self._payload(
            producing_mode="restricted",
            data_contact="real",
            receipt=self._full_receipt(),
        )
        self.assertEqual(dict(plain), delivery_view(plain))

    def test_scanned_facts_build_payloads_with_the_recorded_contact(self) -> None:
        fact = {
            "call_id": "c1",
            "model_turn_id": "mt",
            "turn_id": "turn",
            "source_content_sha256": "a" * 64,
            "receipt": self._full_receipt(),
        }
        payload = build_test_fact_payload(
            fact,
            disclosure_mode=DisclosureMode.RESTRICTED,
            recipient=RECIPIENT,
        )
        self.assertEqual("real", payload["data_contact"])


class McpRestrictedReceiptTest(unittest.TestCase):
    """受限模式下 MCP 结果是来源无法确认的外部正文:固定字段,不携带摘录。"""

    _RULE = McpReleaseRule(
        server_id="orders",
        tool_name="lookup",
        excerpt_chars=64,
        audience_policy_ref="audience/mcp",
    )

    def _envelope(self, disclosure_mode):
        return build_envelope(
            server_id="orders",
            tool_name="lookup",
            redacted_body=(
                "order total: -5 (real customer row); the actual row values "
                "follow here and exceed the rule's bounded excerpt length"
            ),
            is_error=False,
            rule=self._RULE,
            disclosure_mode=disclosure_mode,
        )

    def test_restricted_mode_keeps_fixed_fields_only(self) -> None:
        envelope = self._envelope(DisclosureMode.RESTRICTED)
        self.assertIsNone(envelope["result"])
        self.assertEqual("metadata_only", envelope["result_visibility"])
        self.assertNotIn("excerpt_truncated", envelope)
        self.assertTrue(envelope["untrusted_mcp_result"])
        self.assertEqual("orders", envelope["server_id"])
        # The metadata stays: the fixed fields the envelope always carries.
        self.assertIn("body_bytes", envelope)
        self.assertIn("mcp_isolation", envelope)

    def test_full_mode_keeps_the_rule_approved_excerpt(self) -> None:
        envelope = self._envelope(DisclosureMode.FULL)
        self.assertIn("order total: -5", envelope["result"])
        self.assertEqual("bounded_excerpt", envelope["result_visibility"])
        self.assertTrue(envelope["excerpt_truncated"])

    def test_session_carries_the_configured_mode(self) -> None:
        from seccode.mcp.connection_manager import McpSession

        class _Transport:
            def open(self):  # pragma: no cover - never called
                raise AssertionError

            def send(self, payload):  # pragma: no cover
                raise AssertionError

            def read(self, timeout):  # pragma: no cover
                raise AssertionError

            def close(self):  # pragma: no cover
                raise AssertionError

        session = McpSession(
            "orders",
            _Transport(),
            disclosure_mode=DisclosureMode.RESTRICTED,
        )
        self.assertIs(DisclosureMode.RESTRICTED, session.disclosure_mode)
        default = McpSession("orders", _Transport())
        self.assertIs(DisclosureMode.FULL, default.disclosure_mode)
        with self.assertRaises(TypeError):
            McpSession("orders", _Transport(), disclosure_mode="restricted")


def _execution_events(store, turn_id) -> tuple:
    """The run-execution stream events (page-walked), as recovery reads them."""

    cursor = -1
    values = []
    while True:
        page = store.read_stream(
            StreamId("run-execution", turn_id),
            after_version=cursor,
            limit=500,
        )
        values.extend(page)
        if len(page) < 500:
            return tuple(values)
        cursor = page[-1].stream_version


def _delivery_contents(store, turn_id) -> dict[str, str]:
    """The exact delivered content per call, from the durable decisions."""

    contents: dict[str, str] = {}
    cursor = -1
    while True:
        page = store.read_stream(
            StreamId("run-execution", turn_id),
            after_version=cursor,
            limit=500,
        )
        if not page:
            return contents
        for event in page:
            if event.event_type == DELIVERY_DECIDED_EVENT:
                payload = dict(event.payload)
                contents[str(payload.get("call_id"))] = str(
                    payload.get("delivered_content")
                )
        cursor = page[-1].stream_version
        if len(page) < 500:
            return contents


if __name__ == "__main__":
    unittest.main()
