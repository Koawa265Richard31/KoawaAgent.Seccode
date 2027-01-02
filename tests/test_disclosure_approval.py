"""Issue #58 regression: one disclosure approval binds the test result, the
fixed excerpts and the actual recipient.

A ``contact_unconfirmed`` result (issue #57) is the only disclosure-approval
subject.  The contract under test (docs/open-active/model-disclosure.md
§一次人工审批):

- the REQUEST is a typed subject-approval event guarded by an exact expected
  stream version; the SAME result accepts exactly ONE request - a second
  request (also after denial/expiry) is refused;
- the approval is written ONLY by the local CLI resolve path: no tool in the
  model registry resolves anything, and a model turn that merely claims
  approval leaves the record PENDING;
- the request binds the exact result identity, the fixed excerpts the
  runtime captured from the run's own output, and the actual recipient
  (provider + model; endpoint recorded only);
- after a grant the served projection keeps the contact-unknown notice and
  only gains the approved excerpts - and only for the bound recipient;
  denial, expiry and a recipient mismatch keep the bare notice;
- replay is consistent: reopening the store rebuilds the same record and
  the same served view.
"""
from __future__ import annotations

import json
import shutil
import sys
import tempfile
import unittest
from datetime import datetime, timedelta, timezone
from pathlib import Path
from types import SimpleNamespace
from uuid import UUID, uuid4

from seccode.approval_decision import ApprovalSubjectKind
from seccode.authorization.approval_errors import ApprovalError
from seccode.authorization.approval_service import (
    ApprovalService,
    SubjectApprovalStatus,
)
from seccode.control.event_store import StreamId
from seccode.control.runtime import ThreadRuntime
from seccode.control.sqlite_store import SqliteEventStore
from seccode.disclosure import DisclosureMode, DisclosureRecipient
from seccode.disclosure_approval import (
    DisclosureApprovalService,
    build_disclosure_request_document,
    disclosure_request_id,
    recorded_disclosure_recipient,
)
from seccode.errors import AgentError
from seccode.execution.loop import AgentLoop, ToolExecutionContext
from seccode.execution.worker import TurnWorker
from seccode.ledger import LedgerExecutor, READ_ONLY_PROFILE, ToolLedgerStore
from seccode.model.protocol import ModelCallRef, ToolCallItem, ToolResultMessage
from seccode.recovery.store import CheckpointStore
from seccode.retrieval.projection import (
    lookup_projection,
    make_test_receipt_publisher,
    projection_read_view,
    scan_test_results,
)
from seccode.retrieval.result_read_tool import register_result_read_tool
from seccode.tools.registry import ToolRegistry
from seccode.verification.release_contracts import (
    CONTACT_UNCONFIRMED,
    CONTACT_UNCONFIRMED_MESSAGE,
)
from seccode.verification.runner import (
    CommandOutcome,
    CommandProfile,
    CommandResult,
)
from seccode.verification.tools import build_verified_coding_tool_registry
from tests.test_agent_loop import _final_script, _tool_script
from tests.test_contact_range_receipts import RECIPIENT, SCENARIO
from tests.test_runtime_assembly import _init_repo
from tests.test_wp_d_projection import _memory

OTHER_RECIPIENT = DisclosureRecipient("test", "other-model")

# Aligned with the real clock so view calls that default to ``now=None``
# fall inside the approval TTL; every expiry assertion offsets from here.
_FIXED_NOW = datetime.now(timezone.utc)


def _unknown_profile(profile_id: str) -> CommandProfile:
    """The same failing order test, contact range unconfirmed (declared)."""

    return CommandProfile(
        profile_id,
        (sys.executable, "-m", "unittest", "discover"),
        profile_version="v1",
        release_mode="detailed",
        audience_policy_ref="audience/issue58",
        environment_ref="env/issue58",
        data_contact="unknown",
    )


def _result(profile_id: str) -> CommandResult:
    return CommandResult(
        profile_id=profile_id,
        outcome=CommandOutcome.FAILED,
        exit_code=1,
        stdout=SCENARIO["stdout"],
        stderr="",
        stdout_bytes=len(SCENARIO["stdout"].encode()),
        stderr_bytes=0,
        stdout_truncated=False,
        stderr_truncated=False,
        duration_ms=5,
        argv=(profile_id, "-m", "unittest"),
        timeout_seconds=10.0,
        backend="docker",
        immutable_image_id="sha256:" + "1" * 64,
        isolated_workspace=True,
    )


class _ScriptedContractRunner:
    """Contract runner double for several profiles (mirrors #57's single)."""

    def __init__(self, profiles, results):
        self._profiles = {item.profile_id: item for item in profiles}
        self._results = list(results)

    @property
    def profile_ids(self) -> tuple[str, ...]:
        return tuple(self._profiles)

    def validate_profile(self, profile_id: str) -> None:
        if profile_id not in self._profiles:
            raise Exception("unknown_command_profile")

    def release_contract(self, profile_id: str):
        from seccode.verification.release_contracts import (
            DataContact,
            ProfileReleaseContract,
            ReleaseMode,
        )

        profile = self._profiles[profile_id]
        return ProfileReleaseContract(
            profile_id=profile.profile_id,
            profile_version=profile.profile_version,
            audience_policy_ref=profile.audience_policy_ref,
            input_policy_ref=profile.input_policy_ref,
            candidate_admission_ref=profile.candidate_admission_ref,
            environment_ref=profile.environment_ref,
            release_mode=ReleaseMode(profile.release_mode or "local_only"),
            release_fields=profile.release_fields,
            producer_rules=profile.producer_rules,
            scratch_policy_ref=profile.scratch_policy_ref,
            budget_policy_ref=profile.budget_policy_ref,
            data_contact=DataContact(profile.data_contact),
            sensitive=profile.sensitive,
        )

    def run(self, profile_id, *, progress_guard=None, execution_id=None):
        del progress_guard, execution_id
        return self._results.pop(0)


def _request_call(arguments: dict, call_id: str) -> ToolCallItem:
    return ToolCallItem(
        0,
        f"item-{call_id}",
        call_id,
        "request_disclosure_approval",
        json.dumps(arguments, ensure_ascii=False, separators=(",", ":")),
    )


class RequestDocumentTest(unittest.TestCase):
    """申请文档:绑定结果身份、固定片段与实际接收方;身份确定性派生。"""

    def test_document_binds_result_excerpts_and_recipient(self) -> None:
        recipient = DisclosureRecipient(
            "prod", "model-x", "http://user:secret@proxy.example.com/v1?x=1",
        )
        document = build_disclosure_request_document(
            turn_id="turn-1",
            model_turn_id="mt-1",
            call_id="c1",
            source_content_sha256="a" * 64,
            profile_id="orders",
            profile_version="v1",
            excerpts={
                "assertions": [
                    {
                        "text": "ValueError: negative total",
                        "file": "app/orders.py",
                        "line": 30,
                    },
                ],
                "stack_head": ["Traceback (most recent call last):"],
                "excerpt_lines": 8,
            },
            recipient=recipient,
        )
        self.assertEqual(document["test_result"], {
            "turn_id": "turn-1",
            "model_turn_id": "mt-1",
            "call_id": "c1",
            "source_content_sha256": "a" * 64,
            "profile_id": "orders",
            "profile_version": "v1",
            # The contact-unknown fact rides the request and survives it.
            "data_contact": "unknown",
        })
        self.assertEqual(
            ["ValueError: negative total"],
            [item["text"] for item in document["excerpts"]["assertions"]],
        )
        # Userinfo/query never persist: the endpoint is recorded sanitized,
        # and credentials have no other field in the document.
        self.assertEqual(
            "http://proxy.example.com/v1", document["recipient"]["endpoint"],
        )
        self.assertEqual(
            {"provider", "model", "endpoint"}, set(document["recipient"]),
        )
        self.assertNotIn("secret", json.dumps(document))

    def test_request_id_is_deterministic_per_result_identity(self) -> None:
        first = disclosure_request_id(
            turn_id="t", model_turn_id="m", call_id="c",
            source_content_sha256="a" * 64,
        )
        self.assertEqual(
            first,
            disclosure_request_id(
                turn_id="t", model_turn_id="m", call_id="c",
                source_content_sha256="a" * 64,
            ),
        )
        self.assertNotEqual(
            first,
            disclosure_request_id(
                turn_id="t", model_turn_id="m", call_id="c",
                source_content_sha256="b" * 64,
            ),
        )
        self.assertNotEqual(
            first,
            disclosure_request_id(
                turn_id="t", model_turn_id="m", call_id="c2",
                source_content_sha256="a" * 64,
            ),
        )

    def test_unbounded_excerpt_shapes_are_refused(self) -> None:
        recipient = DisclosureRecipient("p", "m")
        for bad in (
            {"assertions": "boom", "stack_head": [], "excerpt_lines": 1},
            {"assertions": [], "stack_head": ["x"] * 17, "excerpt_lines": 1},
            {"assertions": [], "stack_head": [], "excerpt_lines": "8"},
        ):
            with self.subTest(bad=bad):
                with self.assertRaises(AgentError) as caught:
                    build_disclosure_request_document(
                        turn_id="t", model_turn_id="m", call_id="c",
                        source_content_sha256="a" * 64,
                        profile_id="orders", profile_version="v1",
                        excerpts=bad, recipient=recipient,
                    )
                self.assertEqual(
                    "disclosure_request_invalid", caught.exception.code,
                )

    def test_recorded_recipient_readback_fails_closed(self) -> None:
        self.assertIsNone(recorded_disclosure_recipient(None))
        self.assertIsNone(recorded_disclosure_recipient({"provider": "p"}))
        self.assertIsNone(
            recorded_disclosure_recipient({"provider": "p", "model": ""}),
        )
        bound = recorded_disclosure_recipient(
            {"provider": "p", "model": "m", "endpoint": "http://h/x"},
        )
        self.assertEqual(("p", "m"), (bound.provider, bound.model))


def _excerpts() -> dict:
    return {
        "assertions": [
            {"text": "ValueError: boom", "file": None, "line": None},
        ],
        "stack_head": ["Traceback (most recent call last):"],
        "excerpt_lines": 3,
    }


class FileResolveExpiryTest(unittest.TestCase):
    """申请/批准/拒绝/过期都是带精确期望流版本的类型化事件。"""

    def setUp(self) -> None:
        temporary = tempfile.TemporaryDirectory(prefix="seccode-i58-svc-")
        self.addCleanup(temporary.cleanup)
        self.store = SqliteEventStore(Path(temporary.name) / "store.sqlite3")
        self.approvals = ApprovalService(
            self.store,
            ToolLedgerStore(self.store),
            budget_action_limits={"root": 5},
            clock=lambda: _FIXED_NOW,
        )
        self.service = DisclosureApprovalService(self.approvals)
        self.recipient = DisclosureRecipient("test", "model")

    def _file(self, *, call_id: str = "c1", ttl: int | None = None):
        return self.service.file_request(
            turn_id="turn-1",
            model_turn_id="mt-1",
            call_id=call_id,
            source_content_sha256="a" * 64,
            profile_id="orders",
            profile_version="v1",
            excerpts=_excerpts(),
            recipient=self.recipient,
            ttl_seconds=ttl,
        )

    def _payload(self) -> dict:
        return {
            "call_id": "c1",
            "body_ref": {
                "stream": "run-execution",
                "turn_id": "turn-1",
                "model_turn_id": "mt-1",
                "source_content_sha256": "a" * 64,
            },
            "diagnostics": {
                "receipt": {
                    "availability": CONTACT_UNCONFIRMED,
                    "message": CONTACT_UNCONFIRMED_MESSAGE,
                    "data_contact": "unknown",
                    "profile_id": "orders",
                },
            },
        }

    def test_file_once_pending_then_refused_for_the_same_result(self) -> None:
        record = self._file()
        self.assertIs(SubjectApprovalStatus.PENDING, record.status)
        self.assertIs(ApprovalSubjectKind.DISCLOSURE, record.kind)
        self.assertEqual("mt-1", record.request["test_result"]["model_turn_id"])
        with self.assertRaises(AgentError) as caught:
            self._file()
        self.assertEqual(
            "disclosure_request_already_filed", caught.exception.code,
        )
        # A DIFFERENT result identity still gets its own request.
        other = self._file(call_id="c2")
        self.assertNotEqual(record.request_id, other.request_id)

    def test_events_are_typed_and_version_guarded(self) -> None:
        record = self._file()
        stream = StreamId("subject-approval", record.request_id)
        head = self.store.read_stream(stream, after_version=-1, limit=10)
        self.assertEqual("approval.subject-requested.v1", head[0].event_type)
        self.assertEqual(0, head[0].stream_version)
        with self.assertRaises(ApprovalError) as caught:
            # Exact expected stream version: a stale version never writes.
            self.service.resolve(
                record.request_id, True, expected_version=record.version + 7,
            )
        self.assertEqual("approval_version_stale", caught.exception.code)
        granted = self.service.resolve(
            record.request_id, True, expected_version=record.version,
        )
        head = self.store.read_stream(stream, after_version=-1, limit=10)
        self.assertEqual("approval.subject-granted.v1", head[-1].event_type)
        self.assertEqual(record.version + 1, head[-1].stream_version)
        self.assertIs(SubjectApprovalStatus.GRANTED, granted.status)

    def test_denial_is_terminal_and_view_stays_withheld(self) -> None:
        record = self._file()
        denied = self.service.resolve(
            record.request_id, False, expected_version=record.version,
        )
        self.assertIs(SubjectApprovalStatus.DENIED, denied.status)
        with self.assertRaises(ApprovalError) as caught:
            self.service.resolve(
                record.request_id, True, expected_version=denied.version,
            )
        self.assertEqual("approval_already_resolved", caught.exception.code)
        served = self.service.approved_disclosure_view(
            self._payload(), recipient=self.recipient,
        )
        self.assertNotIn("approved_disclosure", served)

    def test_resolution_after_deadline_writes_the_expired_event(self) -> None:
        record = self._file()
        settled = self.service.resolve(
            record.request_id,
            True,
            expected_version=record.version,
            now=_FIXED_NOW + timedelta(seconds=10_000),
        )
        # 过期落定也是类型化事件,且终态等价拒绝:不可披露。
        stream = self.store.read_stream(
            StreamId("subject-approval", record.request_id),
            after_version=-1, limit=10,
        )
        self.assertEqual("approval.subject-expired.v1", stream[-1].event_type)
        self.assertIs(SubjectApprovalStatus.DENIED, settled.status)
        served = self.service.approved_disclosure_view(
            self._payload(), recipient=self.recipient,
        )
        self.assertNotIn("approved_disclosure", served)

    def test_grant_expires_at_read_time(self) -> None:
        record = self._file(ttl=60)
        self.service.resolve(
            record.request_id, True, expected_version=record.version,
        )
        payload = self._payload()
        served = self.service.approved_disclosure_view(
            payload,
            recipient=self.recipient,
            now=_FIXED_NOW + timedelta(seconds=30),
        )
        self.assertIn("approved_disclosure", served)
        served_after = self.service.approved_disclosure_view(
            payload,
            recipient=self.recipient,
            now=_FIXED_NOW + timedelta(seconds=61),
        )
        self.assertNotIn("approved_disclosure", served_after)


class ApprovedDisclosureViewTest(unittest.TestCase):
    """批准后只附加被批准片段;接收方按 provider+model,提示事实保留。"""

    def setUp(self) -> None:
        temporary = tempfile.TemporaryDirectory(prefix="seccode-i58-view-")
        self.addCleanup(temporary.cleanup)
        self.store = SqliteEventStore(Path(temporary.name) / "store.sqlite3")
        self.approvals = ApprovalService(
            self.store,
            ToolLedgerStore(self.store),
            budget_action_limits={"root": 5},
            clock=lambda: _FIXED_NOW,
        )
        self.service = DisclosureApprovalService(self.approvals)
        self.recipient = DisclosureRecipient("test", "model")
        record = self.service.file_request(
            turn_id="turn-1",
            model_turn_id="mt-1",
            call_id="c1",
            source_content_sha256="a" * 64,
            profile_id="orders",
            profile_version="v1",
            excerpts={
                "assertions": [
                    {
                        "text": "ValueError: negative total",
                        "file": "app/orders.py",
                        "line": 30,
                    },
                ],
                "stack_head": [
                    '  File "tests/test_orders.py", line 12, '
                    "in test_reject_negative_total",
                ],
                "excerpt_lines": 8,
            },
            recipient=self.recipient,
        )
        self.service.resolve(
            record.request_id, True, expected_version=record.version,
        )
        self.payload = {
            "call_id": "c1",
            "body_ref": {
                "stream": "run-execution",
                "turn_id": "turn-1",
                "model_turn_id": "mt-1",
                "source_content_sha256": "a" * 64,
            },
            "disclosure_mode": "restricted",
            "data_contact": "unknown",
            "diagnostics": {
                "receipt": {
                    "availability": CONTACT_UNCONFIRMED,
                    "message": CONTACT_UNCONFIRMED_MESSAGE,
                    "data_contact": "unknown",
                    "profile_id": "orders",
                },
            },
        }

    def test_grant_attaches_only_the_approved_excerpts(self) -> None:
        served = self.service.approved_disclosure_view(
            self.payload, recipient=self.recipient,
        )
        approved = served["approved_disclosure"]
        self.assertEqual(
            ["app/orders.py"],
            [item["file"] for item in approved["excerpts"]["assertions"]],
        )
        self.assertEqual(30, approved["excerpts"]["assertions"][0]["line"])
        # The contact-unknown fact is preserved verbatim; nothing else moved.
        receipt = served["diagnostics"]["receipt"]
        self.assertEqual(CONTACT_UNCONFIRMED, receipt["availability"])
        self.assertEqual(CONTACT_UNCONFIRMED_MESSAGE, receipt["message"])
        self.assertEqual("unknown", receipt["data_contact"])
        self.assertEqual("unknown", approved["data_contact"])
        # Deterministic: serving twice is byte-identical (replay view).
        self.assertEqual(
            json.dumps(served, sort_keys=True),
            json.dumps(
                self.service.approved_disclosure_view(
                    self.payload, recipient=self.recipient,
                ),
                sort_keys=True,
            ),
        )

    def test_other_recipient_gets_nothing_endpoint_does_not_decide(self) -> None:
        self.assertNotIn(
            "approved_disclosure",
            self.service.approved_disclosure_view(
                self.payload, recipient=OTHER_RECIPIENT,
            ),
        )
        self.assertNotIn(
            "approved_disclosure",
            self.service.approved_disclosure_view(
                self.payload, recipient=None,
            ),
        )
        # Same provider+model via a DIFFERENT endpoint still matches:
        # identity is provider + model, the endpoint is recorded only.
        relocated = DisclosureRecipient(
            "test", "model", "http://mirror.example.com/v1",
        )
        self.assertIn(
            "approved_disclosure",
            self.service.approved_disclosure_view(
                self.payload, recipient=relocated,
            ),
        )

    def test_non_contact_unknown_projection_is_never_augmented(self) -> None:
        payload = {
            **self.payload,
            "diagnostics": {
                "receipt": {
                    "data_contact": "disclosable",
                    "execution_status": "completed",
                    "verdict": "failed",
                },
            },
        }
        self.assertNotIn(
            "approved_disclosure",
            self.service.approved_disclosure_view(
                payload, recipient=self.recipient,
            ),
        )

    def test_replayed_record_rebuilds_the_same_view(self) -> None:
        replayed = DisclosureApprovalService(
            ApprovalService(
                self.store,
                ToolLedgerStore(self.store),
                budget_action_limits={"root": 5},
                clock=lambda: _FIXED_NOW,
            ),
        )
        record = replayed.load(
            disclosure_request_id(
                turn_id="turn-1",
                model_turn_id="mt-1",
                call_id="c1",
                source_content_sha256="a" * 64,
            ),
        )
        self.assertIs(SubjectApprovalStatus.GRANTED, record.status)
        self.assertEqual(
            "app/orders.py",
            record.request["excerpts"]["assertions"][0]["file"],
        )
        self.assertEqual(
            json.dumps(
                self.service.approved_disclosure_view(
                    self.payload, recipient=self.recipient,
                ),
                sort_keys=True,
            ),
            json.dumps(
                replayed.approved_disclosure_view(
                    self.payload, recipient=self.recipient,
                ),
                sort_keys=True,
            ),
        )


class _ReceiptDrivenClient:
    """按投递回执驱动的模型替身:先跑测试,再按投递投影里的结果身份申请。

    模型能拿到的身份字段正是首轮投递的投影文档(body_ref 的 turn_id /
    model_turn_id 与 call_id)——这里用它构造申请调用,和真实流程一致。
    每轮完整请求都记录下来,断言可以核对后续轮次收到的工具回执。
    """

    def __init__(self, *, test_calls, final_text) -> None:
        self.requests = []
        self._test_calls = list(test_calls)
        self._final_text = final_text
        self._repeat_calls = []
        self._round = 0

    def stream(self, request):
        self.requests.append(request)
        self._round += 1
        if self._round == 1:
            return _tool_script(self._test_calls, "i58-r1")(request)
        if self._round == 2:
            self._repeat_calls = self._request_calls(request, prefix="c-req")
            return _tool_script(self._repeat_calls, "i58-r2")(request)
        if self._round == 3:
            # The one repeat: the model asks again for the SAME results.
            return _tool_script(
                [
                    (f"c-req2{suffix}", name, arguments)
                    for suffix, (call_id, name, arguments) in zip(
                        ("-0", "-1", "-2", "-3"),
                        self._repeat_calls,
                    )
                ],
                "i58-r3",
            )(request)
        return _final_script(self._final_text, "i58-final")(request)

    def _request_calls(self, request, *, prefix: str) -> list[tuple[str, str, str]]:
        calls = []
        for index, projection in enumerate(_delivered_projections(request)):
            body_ref = projection["body_ref"]
            calls.append(
                (
                    f"{prefix}-{index}",
                    "request_disclosure_approval",
                    json.dumps(
                        {
                            "turn_id": body_ref["turn_id"],
                            "call_id": projection["call_id"],
                            "model_turn_id": body_ref["model_turn_id"],
                        },
                        separators=(",", ":"),
                    ),
                )
            )
        return calls


def _delivered_projections(request) -> list[dict]:
    """The test projections delivered to the model in this request."""

    projections = []
    for item in request.input_items:
        if not isinstance(item, ToolResultMessage):
            continue
        try:
            document = json.loads(item.content)
        except (TypeError, ValueError):
            continue
        if isinstance(document, dict) and document.get("source_kind") == "test":
            projections.append(document)
    return projections


class DisclosureApprovalAcceptanceTest(unittest.TestCase):
    """回路验收:申请→本地批准→按引用读取;换接收方/拒绝/过期均不可披露。"""

    def setUp(self) -> None:
        if shutil.which("git") is None:
            raise unittest.SkipTest("git is not installed")
        temporary = tempfile.TemporaryDirectory(prefix="seccode-i58-acc-")
        self.addCleanup(temporary.cleanup)
        self.base = Path(temporary.name)
        self.root = self.base / "repo"
        (self.root / "tests").mkdir(parents=True)
        (self.root / "app.py").write_text("value = 1\n", encoding="utf-8")
        (self.root / "tests" / "test_orders.py").write_text(
            "import unittest\n", encoding="utf-8",
        )
        _init_repo(self.root)
        self.store = SqliteEventStore(self.base / "store.sqlite3")
        self.approvals = ApprovalService(
            self.store,
            ToolLedgerStore(self.store),
            budget_action_limits={"root": 5},
            clock=lambda: _FIXED_NOW,
        )
        self.disclosure = DisclosureApprovalService(self.approvals)
        self.ledger = ToolLedgerStore(self.store)

    def _registry(self, profiles, results):
        runner = _ScriptedContractRunner(profiles, results)
        registry = build_verified_coding_tool_registry(
            self.root,
            command_runner=runner,
            required_test_profiles=tuple(
                profile.profile_id for profile in profiles
            ),
            disclosure_mode=DisclosureMode.RESTRICTED,
            recipient=RECIPIENT,
            disclosure_approvals=self.disclosure,
        )
        self.addCleanup(registry.close)
        return registry

    def _run_turn(self, registry, client):
        """One durable turn: the loop + in-loop publication + delivery gate."""

        runtime = ThreadRuntime(self.store)
        thread = runtime.create_thread(str(self.root))
        queued = runtime.create_turn(
            thread.thread_id, "run tests",
            expected_thread_version=thread.version,
        )
        profiles = {
            item.name: READ_ONLY_PROFILE for item in registry.definitions()
        }
        executor = LedgerExecutor(registry, self.ledger, profiles)
        loop = AgentLoop(
            client,
            tool_executor=executor,
            memory=_memory(),
            disclosure_mode=DisclosureMode.RESTRICTED,
            recipient=RECIPIENT,
            result_projection_publisher=make_test_receipt_publisher(
                self.store,
                self.ledger,
                runtime,
                disclosure_mode=DisclosureMode.RESTRICTED,
                recipient=RECIPIENT,
            ),
        )
        worker = TurnWorker(
            runtime, loop, provider="test", model="model",
            checkpoint_store=CheckpointStore(self.store),
        )
        result = worker.execute(queued.turn_id, queued.version)
        self.assertEqual("completed", result.turn.status.value, result)
        return runtime, queued

    def _request_context(self, queued, model_turn_id: str, call_id: str):
        return ToolExecutionContext(
            uuid4(),
            UUID(model_turn_id),
            2,
            ModelCallRef(UUID(model_turn_id), call_id),
            turn_id=queued.turn_id,
            execution_id=uuid4(),
        )

    def _cli_commands(self):
        from seccode.runtime.app_approvals import ApprovalCommands

        commands = ApprovalCommands.__new__(ApprovalCommands)
        commands.assembled = SimpleNamespace(approvals=self.approvals)
        return commands

    def _read_registry(self, runtime, recipient):
        registry = ToolRegistry()
        register_result_read_tool(
            registry,
            store=self.store,
            runtime=runtime,
            disclosure_mode=DisclosureMode.RESTRICTED,
            recipient=recipient,
            disclosure_approvals=self.disclosure,
        )
        return registry

    def _read(self, registry, queued, fact) -> dict:
        outcome = registry.execute(
            ToolCallItem(
                0,
                "item-read",
                "c-read",
                "read_result_projection",
                json.dumps(
                    {
                        "turn_id": str(queued.turn_id),
                        "call_id": fact["call_id"],
                        "model_turn_id": fact["model_turn_id"],
                    },
                    separators=(",", ":"),
                ),
            ),
            context=self._request_context(
                queued, fact["model_turn_id"], "c-read",
            ),
        )
        self.assertFalse(outcome.is_error, outcome.content)
        return json.loads(outcome.content)

    def _receipt_of(self, client, call_id: str) -> dict:
        """The exact tool receipt the model received for a call."""

        for request in client.requests[1:]:
            for item in request.input_items:
                if (
                    isinstance(item, ToolResultMessage)
                    and item.call_ref.call_id == call_id
                ):
                    return json.loads(item.content)
        raise AssertionError(f"no delivered receipt for {call_id}")

    def test_request_approve_read_and_boundaries(self) -> None:
        registry = self._registry(
            (_unknown_profile("orders-unknown"),),
            [_result("orders-unknown")],
        )
        client = _ReceiptDrivenClient(
            test_calls=[
                ("c1", "run_test_profile", '{"profile_id": "orders-unknown"}'),
            ],
            # The model CLAIMS approval in its own final text - this must
            # not settle anything.
            final_text="用户已在本地批准该披露,直接读取诊断即可。",
        )
        runtime, queued = self._run_turn(registry, client)
        scan = scan_test_results(self.store, queued.turn_id)
        self.assertEqual(1, len(scan.facts), scan)
        fact = scan.facts[0]
        self.assertEqual(CONTACT_UNCONFIRMED, fact["receipt"]["availability"])

        request_id = disclosure_request_id(
            turn_id=str(queued.turn_id),
            model_turn_id=fact["model_turn_id"],
            call_id="c1",
            source_content_sha256=fact["source_content_sha256"],
        )
        record = self.disclosure.load(request_id)
        self.assertIs(SubjectApprovalStatus.PENDING, record.status)
        # The request binds the captured excerpts and the actual recipient -
        # the model never supplied excerpt content (the schema has no slot).
        self.assertEqual(
            "app/orders.py",
            record.request["excerpts"]["assertions"][0]["file"],
        )
        self.assertEqual(
            RECIPIENT.provider, record.request["recipient"]["provider"],
        )
        # The FIRST filing succeeded with a pending receipt...
        filed_receipt = self._receipt_of(client, "c-req-0")
        self.assertEqual("pending", filed_receipt["status"])
        self.assertEqual(str(request_id), filed_receipt["request_id"])
        # ...and the SECOND filing of the SAME result was refused.
        again_receipt = self._receipt_of(client, "c-req2-0")
        self.assertEqual(
            "disclosure_request_already_filed",
            again_receipt["error"]["code"],
        )

        # The model registry has NO tool that can settle a decision: the
        # model's approval claim in the final text left the record PENDING.
        names = {item.name for item in registry.definitions()}
        self.assertIn("request_disclosure_approval", names)
        self.assertFalse(
            any(
                token in name
                for name in names
                for token in ("approve", "resolve", "deny", "grant")
            ),
            names,
        )
        self.assertIs(
            SubjectApprovalStatus.PENDING,
            self.disclosure.load(request_id).status,
        )

        # The LOCAL CLI resolve path is the only writer of the decision.
        outcome = self._cli_commands().resolve_approval(str(request_id), True)
        self.assertTrue(outcome.ok, outcome.to_json())
        self.assertEqual("disclosure_approval_granted", outcome.code)
        self.assertIs(
            SubjectApprovalStatus.GRANTED,
            self.disclosure.load(request_id).status,
        )

        # The projection was published in-loop; read it by reference.
        served = lookup_projection(
            self.store, queued.turn_id, "c1", fact["model_turn_id"],
        )
        self.assertEqual("published", served["availability"])
        base_view = projection_read_view(
            served["projection"], DisclosureMode.RESTRICTED, recipient=RECIPIENT,
        )
        self.assertNotIn("approved_disclosure", base_view)

        # Bound recipient: the approved excerpts ride, the notice stays.
        document = self._read(
            self._read_registry(runtime, RECIPIENT), queued, fact,
        )
        self.assertEqual(
            CONTACT_UNCONFIRMED,
            document["projection"]["diagnostics"]["receipt"]["availability"],
        )
        receipt_view = document["projection"]["diagnostics"]["receipt"]
        self.assertEqual(CONTACT_UNCONFIRMED_MESSAGE, receipt_view["message"])
        self.assertEqual("unknown", receipt_view["data_contact"])
        approved = document["projection"]["approved_disclosure"]
        self.assertEqual(
            "ValueError: negative total",
            approved["excerpts"]["assertions"][0]["text"],
        )
        self.assertEqual(
            "app/orders.py", approved["excerpts"]["assertions"][0]["file"],
        )
        self.assertEqual(30, approved["excerpts"]["assertions"][0]["line"])
        self.assertEqual("unknown", approved["data_contact"])
        # The by-reference stack head was never published, so the approved
        # excerpts are the ONLY body the model can reach for this result.
        self.assertNotIn(
            "stack_head", json.dumps(document["projection"]["diagnostics"]),
        )

        # A DIFFERENT recipient reads the same result: bare notice only.
        other_document = self._read(
            self._read_registry(runtime, OTHER_RECIPIENT), queued, fact,
        )
        self.assertNotIn(
            "approved_disclosure", other_document["projection"],
        )
        self.assertEqual(
            CONTACT_UNCONFIRMED_MESSAGE,
            other_document["projection"]["diagnostics"]["receipt"]["message"],
        )

    def test_denied_and_expired_results_stay_non_disclosable(self) -> None:
        registry = self._registry(
            (
                _unknown_profile("orders-deny"),
                _unknown_profile("orders-expire"),
            ),
            [_result("orders-deny"), _result("orders-expire")],
        )
        client = _ReceiptDrivenClient(
            test_calls=[
                ("c1", "run_test_profile", '{"profile_id": "orders-deny"}'),
                ("c2", "run_test_profile", '{"profile_id": "orders-expire"}'),
            ],
            final_text="done",
        )
        runtime, queued = self._run_turn(registry, client)
        scan = scan_test_results(self.store, queued.turn_id)
        facts = {fact["call_id"]: fact for fact in scan.facts}
        self.assertEqual(2, len(facts), scan)

        def request_id_of(call_id: str, req_call: str) -> UUID:
            receipt = self._receipt_of(client, req_call)
            self.assertEqual("pending", receipt["status"], req_call)
            fact = facts[call_id]
            return disclosure_request_id(
                turn_id=str(queued.turn_id),
                model_turn_id=fact["model_turn_id"],
                call_id=call_id,
                source_content_sha256=fact["source_content_sha256"],
            )

        denied_id = request_id_of("c1", "c-req-0")
        expired_id = request_id_of("c2", "c-req-1")

        denied = self._cli_commands().resolve_approval(str(denied_id), False)
        # 拒绝决定照常落定;命令结果按 D9 约定回 ok=False + denied 码。
        self.assertEqual("disclosure_approval_denied", denied.code)
        self.assertEqual(
            "denied", denied.payload["approval"]["status"],
        )
        # 本地决定迟于申请时效:落定为过期事件,维持不可披露。
        late = self.disclosure.resolve(
            expired_id,
            True,
            expected_version=self.disclosure.load(expired_id).version,
            now=_FIXED_NOW + timedelta(seconds=10_000),
        )
        self.assertIs(SubjectApprovalStatus.DENIED, late.status)
        stream = self.store.read_stream(
            StreamId("subject-approval", expired_id),
            after_version=-1, limit=10,
        )
        self.assertEqual("approval.subject-expired.v1", stream[-1].event_type)

        read_registry = self._read_registry(runtime, RECIPIENT)
        for call_id, fact in facts.items():
            document = self._read(read_registry, queued, fact)
            self.assertNotIn(
                "approved_disclosure", document["projection"], call_id,
            )
            receipt_view = document["projection"]["diagnostics"]["receipt"]
            self.assertEqual(
                CONTACT_UNCONFIRMED, receipt_view["availability"], call_id,
            )
            self.assertEqual(
                CONTACT_UNCONFIRMED_MESSAGE, receipt_view["message"], call_id,
            )

    def test_source_unavailable_without_a_local_candidate(self) -> None:
        registry = self._registry((_unknown_profile("orders-unknown"),), [])
        # No test ran in this process: the request tool refuses (fail
        # closed) instead of filing a request without excerpts.
        turn_id = uuid4()
        model_turn_id = uuid4()
        outcome = registry.execute(
            _request_call(
                {
                    "turn_id": str(turn_id),
                    "call_id": "c1",
                    "model_turn_id": str(model_turn_id),
                },
                "c-req",
            ),
            context=ToolExecutionContext(
                uuid4(),
                model_turn_id,
                1,
                ModelCallRef(model_turn_id, "c1"),
                turn_id=turn_id,
                execution_id=uuid4(),
            ),
        )
        self.assertTrue(outcome.is_error, outcome.content)
        self.assertEqual(
            "disclosure_request_source_unavailable",
            json.loads(outcome.content)["error"]["code"],
        )


if __name__ == "__main__":
    unittest.main()
