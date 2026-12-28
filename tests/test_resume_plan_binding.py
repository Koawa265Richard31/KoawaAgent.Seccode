"""续跑入口的计划板绑定(#25 补修):resume 与审批 resolve 之后的续跑。

PR #80 只接了 chat;resume、审批 resolve 触发的续跑以及不经审批直达的
resume(名额被占推迟后直接 resume 的 QUEUED 回合)同样在新进程里执行工具,
必须先按该回合所属线程绑定计划会话,续跑中的 update_plan 才会写进线程的
计划 journal。夹具复用 D16 交互会话测试的既有构造。
"""

from __future__ import annotations

import dataclasses
import tempfile
import unittest
from datetime import datetime, timezone
from pathlib import Path
from uuid import UUID, uuid4

from seccode.authorization.policy import Decision
from seccode.control.event_store import EventMetadata, NewEvent, StreamWrite
from seccode.model.protocol import AssistantTextItem, FinishReason
from seccode.plan import PLAN_EVENT_TYPE, PlanDurableJournal
from seccode.runtime.app import AppRuntime
from seccode.runtime.session import SessionHistory

from tests.test_d16_interactive_session import (
    _call,
    _init_repo,
    _runtime_config,
    _stream,
)


class _PlanThenPatchModel:
    """按轮次脚本:update_plan -> apply_patch(触发审批) -> update_plan -> 文本。

    ``start`` 让两个"进程"各自接续同一份全局轮次脚本:进程 A 用 0-2 轮,
    进程 B 从第 3 轮(批准后的续跑)开始。
    """

    def __init__(self, start: int) -> None:
        self.n = start

    def stream(self, request):
        self.n += 1
        if self.n == 1:
            return _stream(
                request,
                _call(
                    "update_plan",
                    {"texts": ["P1 step"], "statuses": ["pending"]},
                    "plan-1",
                ),
                FinishReason.TOOL_CALLS,
                "r1",
            )
        if self.n == 2:
            return _stream(
                request,
                _call("apply_patch", {"patch_json": "{}"}, "patch-1"),
                FinishReason.TOOL_CALLS,
                "r2",
            )
        if self.n == 3:
            return _stream(
                request,
                _call(
                    "update_plan",
                    {
                        "texts": ["P1 step", "P2 step"],
                        "statuses": ["done", "pending"],
                    },
                    "plan-2",
                ),
                FinishReason.TOOL_CALLS,
                "r3",
            )
        return _stream(
            request,
            AssistantTextItem(0, "chat-text:f", "finished after resume"),
            FinishReason.STOP,
            f"r{self.n}",
        )


class _PlanThenTextModel:
    """第 1 轮 update_plan,之后文本回答;给"名额被占推迟 -> 直接 resume"。"""

    def __init__(self, start: int = 0) -> None:
        self.n = start

    def stream(self, request):
        self.n += 1
        if self.n == 1:
            return _stream(
                request,
                _call(
                    "update_plan",
                    {"texts": ["P1 step"], "statuses": ["pending"]},
                    "plan-1",
                ),
                FinishReason.TOOL_CALLS,
                "r1",
            )
        return _stream(
            request,
            AssistantTextItem(0, "chat-text:t", "planned and done"),
            FinishReason.STOP,
            f"r{self.n}",
        )


def _shape(items) -> tuple:
    return tuple((i.item_id, i.text, i.status) for i in items)


class ResumePlanBindingTest(unittest.TestCase):
    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory(prefix="seccode-plan-resume-")
        repo = Path(self._tmp.name) / "repo"
        repo.mkdir()
        _init_repo(repo)
        self.repo = repo

    def tearDown(self) -> None:
        self._tmp.cleanup()

    def test_resolve_approval_resume_journals_plan_update(self) -> None:
        config = _runtime_config(self.repo, patch_decision=Decision.ASK)
        model_a = _PlanThenPatchModel(0)
        with AppRuntime(config, model_client=model_a) as app:
            first = app.chat(
                "make a plan then patch", history=SessionHistory(provider="test"),
            )
            thread_id = UUID(str(first.payload["thread_id"]))
            journal = PlanDurableJournal(app.assembled.store, thread_id)
            # 前置:首回合的 update_plan 已随 chat 绑定写入线程计划流,回合
            # 停在补丁审批上。
            self.assertEqual(0, journal.current_version())
            self.assertEqual(
                ((1, "P1 step", "pending"),), _shape(journal.load()),
            )
            self.assertEqual(
                "waiting_for_approval", first.payload.get("status"),
            )
            pending = app.pending_approvals().payload["pending_approvals"]
            self.assertEqual(1, len(pending))
        # 新运行时(新进程语义):批准审批触发续跑,续跑回合又调 update_plan。
        model_b = _PlanThenPatchModel(2)
        with AppRuntime(config, model_client=model_b) as app:
            pending = app.pending_approvals().payload["pending_approvals"]
            resolved = app.resolve_approval(pending[0]["request_id"], True)
            self.assertTrue(resolved.ok)
            self.assertEqual("completed", resolved.payload["resume"]["status"])
            # 续跑中的计划更新必须落到同一线程的计划流:版本 1、内容含 P2。
            journal = PlanDurableJournal(app.assembled.store, thread_id)
            self.assertEqual(1, journal.current_version())
            self.assertEqual(
                ((1, "P1 step", "done"), (2, "P2 step", "pending")),
                _shape(journal.load()),
            )
            # 绑定成功时结果 payload 不带退化标记。
            self.assertIsNone(resolved.payload["resume"].get("plan_session"))

    def test_direct_resume_of_queued_turn_journals_plan_update(self) -> None:
        # 不经审批直达 resume:名额被外部占用时 chat 推迟,回合持久 QUEUED,
        # 释放后新运行时直接 resume(真实恢复入口,无审批参与)。
        config = dataclasses.replace(
            _runtime_config(self.repo), max_in_flight_turns=1,
        )
        model_a = _PlanThenTextModel(0)
        with AppRuntime(config, model_client=model_a) as app:
            execution = app._ensure_execution_plane()
            delegation = execution.delegation
            self.assertIsNotNone(delegation)
            lease = delegation.slots.try_acquire("external-turn")
            self.assertIsNotNone(lease)
            try:
                deferred = app.chat(
                    "plan the work", history=SessionHistory(provider="test"),
                )
            finally:
                delegation.slots.release("external-turn")
            self.assertFalse(deferred.ok)
            self.assertEqual("turn_slot_unavailable", deferred.code)
            thread_id = UUID(str(deferred.payload["thread_id"]))
            turn_id = UUID(str(deferred.payload["turn_id"]))
            # 推迟发生在任何工具执行之前:计划流还是空的。
            journal = PlanDurableJournal(app.assembled.store, thread_id)
            self.assertEqual(-1, journal.current_version())
        model_b = _PlanThenTextModel(0)
        with AppRuntime(config, model_client=model_b) as app:
            resumed = app.resume(turn_id)
            self.assertTrue(resumed.ok)
            self.assertEqual("completed", resumed.payload["status"])
            # 直达 resume 的回合同样要在首次工具执行前绑定:计划落进线程流。
            journal = PlanDurableJournal(app.assembled.store, thread_id)
            self.assertEqual(0, journal.current_version())
            self.assertEqual(
                ((1, "P1 step", "pending"),), _shape(journal.load()),
            )
            self.assertIsNone(resumed.payload.get("plan_session"))

    def test_resume_carries_plan_binding_degradation_code(self) -> None:
        config = dataclasses.replace(
            _runtime_config(self.repo), max_in_flight_turns=1,
        )
        model_a = _PlanThenTextModel(0)
        with AppRuntime(config, model_client=model_a) as app:
            execution = app._ensure_execution_plane()
            delegation = execution.delegation
            lease = delegation.slots.try_acquire("external-turn")
            self.assertIsNotNone(lease)
            try:
                deferred = app.chat(
                    "plan the work", history=SessionHistory(provider="test"),
                )
            finally:
                delegation.slots.release("external-turn")
            thread_id = UUID(str(deferred.payload["thread_id"]))
            turn_id = UUID(str(deferred.payload["turn_id"]))
            # 破坏该线程计划流的最新快照:续跑时的绑定必须显式退化。
            journal = PlanDurableJournal(app.assembled.store, thread_id)
            command = uuid4()
            bad = NewEvent(
                uuid4(),
                PLAN_EVENT_TYPE,
                1,
                datetime.now(timezone.utc),
                {"items": "not-a-list"},
                EventMetadata(
                    command, command, thread_id=thread_id, actor="runtime",
                ),
            )
            app.assembled.store.append_batch(
                (StreamWrite(
                    stream_id=journal.stream(),
                    expected_version=-1,
                    events=(bad,),
                ),),
                idempotency_key=command,
            )
        model_b = _PlanThenTextModel(0)
        with AppRuntime(config, model_client=model_b) as app:
            resumed = app.resume(turn_id)
            # 退化不吞掉续跑,但稳定错误码必须随续跑结果可见。
            self.assertTrue(resumed.ok)
            self.assertEqual(
                {"ok": False, "code": "plan_stream_corrupt"},
                resumed.payload.get("plan_session"),
            )
            # 退化后 update_plan 仍可用但仅内存:线程流不再前进。
            self.assertEqual(
                ((1, "P1 step", "pending"),), _shape(app.plan_board().snapshot()),
            )
            reloaded = PlanDurableJournal(app.assembled.store, thread_id)
            self.assertEqual(0, reloaded.current_version())


if __name__ == "__main__":
    unittest.main()
