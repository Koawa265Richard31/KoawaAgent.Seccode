"""交互会话与执行面计划板的绑定(#25):journal 快照、上下文投影与重启恢复。

回归路径全部走真实 ``_interactive_main`` / ``chat`` + ``AppRuntime``:计划
归属跟随线程,恢复发生在回合首次工具执行前(app.bind_plan_session),测试不
手工补齐绑定。夹具复用 D16 交互会话测试的既有构造。
"""

from __future__ import annotations

import io
import json
import tempfile
import unittest
from contextlib import redirect_stdout
from datetime import datetime, timezone
from pathlib import Path
from unittest.mock import patch
from uuid import UUID, uuid4

from seccode.control.event_store import EventMetadata, NewEvent, StreamWrite
from seccode.model.protocol import AssistantTextItem, FinishReason, UserMessage
from seccode.plan import PLAN_EVENT_TYPE, PlanDurableJournal, PlanItem
from seccode.runtime.app import AppRuntime
from seccode.runtime.cli import _ThinkingDisplay, _interactive_main

from tests.test_d16_interactive_session import (
    _call,
    _init_repo,
    _runtime_config,
    _stream,
)


class _PlanModel:
    """首回合以给定步骤 update_plan;之后每回合文本回答并记录全部请求。"""

    def __init__(self, texts: tuple[str, ...] = ("inspect file",)) -> None:
        self.requests: list = []
        self._texts = texts

    def stream(self, request):
        self.requests.append(request)
        if len(self.requests) == 1:
            item = _call(
                "update_plan",
                {"texts": list(self._texts), "statuses": ["pending"] * len(self._texts)},
                "plan-1",
            )
            return _stream(request, item, FinishReason.TOOL_CALLS, "plan-response")
        text = AssistantTextItem(
            0, f"answer-{len(self.requests)}", "Plan recorded.",
        )
        return _stream(
            request, text, FinishReason.STOP, f"response-{len(self.requests)}",
        )


class _TextModel:
    """每回合文本回答并记录全部请求。"""

    def __init__(self) -> None:
        self.requests: list = []

    def stream(self, request):
        self.requests.append(request)
        text = AssistantTextItem(0, "chat-text", "continued.")
        return _stream(
            request, text, FinishReason.STOP, f"response-{len(self.requests)}",
        )


class _SwitchPlanModel:
    """线程 A 首回合建计划 A;切到线程 B 后把计划全量替换为 B 的两步。"""

    def __init__(self) -> None:
        self.requests: list = []

    def stream(self, request):
        self.requests.append(request)
        if len(self.requests) == 1:
            item = _call(
                "update_plan",
                {"texts": ["thread A step"], "statuses": ["pending"]},
                "plan-a",
            )
            return _stream(request, item, FinishReason.TOOL_CALLS, "plan-a-response")
        if len(self.requests) == 3:
            item = _call(
                "update_plan",
                {"texts": ["thread B step", "thread B second"],
                 "statuses": ["pending", "pending"]},
                "plan-b",
            )
            return _stream(request, item, FinishReason.TOOL_CALLS, "plan-b-response")
        text = AssistantTextItem(
            0, f"answer-{len(self.requests)}", "Plan recorded.",
        )
        return _stream(
            request, text, FinishReason.STOP, f"response-{len(self.requests)}",
        )


def _drive(app, commands) -> int:
    output = io.StringIO()
    with (
        patch("builtins.input", side_effect=list(commands)),
        redirect_stdout(output),
    ):
        return _interactive_main(app, thinking=_ThinkingDisplay())


def _marker_thread(app) -> UUID:
    marker = Path(str(app.config.db) + ".session.json")
    return UUID(json.loads(marker.read_text(encoding="utf-8"))["thread_id"])


def _plan_messages(request) -> list[str]:
    return [
        item.content
        for item in request.input_items
        if isinstance(item, UserMessage) and item.input_id == "session:plan"
    ]


def _shape(items) -> tuple:
    return tuple((i.item_id, i.text, i.status) for i in items)


class InteractivePlanBindingTest(unittest.TestCase):
    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory(prefix="seccode-plan-binding-")
        repo = Path(self._tmp.name) / "repo"
        repo.mkdir()
        _init_repo(repo)
        self.repo = repo

    def tearDown(self) -> None:
        self._tmp.cleanup()

    def _config(self):
        return _runtime_config(self.repo)

    def test_update_plan_journals_snapshot_and_next_request_carries_plan(self) -> None:
        model = _PlanModel()
        with AppRuntime(self._config(), model_client=model) as app:
            self.assertEqual(0, _drive(app, ["make a plan", "show plan", "/exit"]))
            board = app.plan_board()
            self.assertEqual(((1, "inspect file", "pending"),), _shape(board.snapshot()))
            thread_id = _marker_thread(app)
            journal = PlanDurableJournal(app.assembled.store, thread_id)
            # 计划快照以 typed 事件写入当前会话的线程流。
            self.assertEqual(((1, "inspect file", "pending"),), _shape(journal.load()))
            self.assertEqual(0, journal.current_version())
            # 同一次运行内:计划建立前的请求没有 session:plan,之后的会话
            # 请求自动带上与板面投影内容一致的计划消息。
            self.assertEqual([], _plan_messages(model.requests[0]))
            self.assertEqual(
                [board.authoritative_projection()], _plan_messages(model.requests[-1]),
            )

    def test_restart_restores_board_and_projection_from_journal(self) -> None:
        model_first = _PlanModel()
        with AppRuntime(self._config(), model_client=model_first) as app:
            self.assertEqual(0, _drive(app, ["make a plan", "/exit"]))
            thread_id = _marker_thread(app)
            projection_before = app.plan_board().authoritative_projection()
            board_before = _shape(app.plan_board().snapshot())
        # 新建运行时(新进程语义),同一 db 与 session marker 恢复同一线程。
        model_restart = _TextModel()
        with AppRuntime(self._config(), model_client=model_restart) as app:
            self.assertEqual(0, _drive(app, ["continue", "/exit"]))
            self.assertEqual(board_before, _shape(app.plan_board().snapshot()))
            # 重启后的第一条会话请求带着与重启前板面一致的投影。
            self.assertEqual(
                [projection_before], _plan_messages(model_restart.requests[0]),
            )
            reloaded = PlanDurableJournal(app.assembled.store, thread_id).load()
            self.assertEqual(board_before, _shape(reloaded))

    def test_thread_switch_moves_board_journal_and_projection(self) -> None:
        model = _SwitchPlanModel()
        with AppRuntime(self._config(), model_client=model) as app:
            store = app.assembled.store
            # 线程 B 是先前会话留下的既存线程,自带一份持久计划。
            thread_b = app.assembled.runtime.create_thread("chat-plan-binding")
            seeded = PlanDurableJournal(store, thread_b.thread_id)
            seeded.append((PlanItem(1, "thread B step", "pending"),))
            self.assertEqual(0, _drive(app, [
                "make a plan",
                f"/thread {thread_b.thread_id}",
                "continue in B",
                "/exit",
            ]))
            # 板面与投影此刻归属线程 B:切换后的请求只带 B 的计划。
            board = app.plan_board()
            self.assertEqual(
                ((1, "thread B step", "pending"), (2, "thread B second", "pending")),
                _shape(board.snapshot()),
            )
            carried = _plan_messages(model.requests[2])
            self.assertEqual(1, len(carried))
            self.assertIn("thread B step", carried[0])
            self.assertNotIn("thread A step", carried[0])
            # journal 写入目标跟随线程:B 收到全量替换,A 的流保持不变。
            self.assertEqual(
                ((1, "thread B step", "pending"), (2, "thread B second", "pending")),
                _shape(seeded.load()),
            )
            self.assertEqual(1, seeded.current_version())
            plan_threads = set()
            cursor = 0
            while True:
                page = store.read_all(after_position=cursor, limit=500)
                for event in page:
                    if event.event_type == PLAN_EVENT_TYPE:
                        plan_threads.add(event.metadata.thread_id)
                if len(page) < 500:
                    break
                cursor = page[-1].global_position
            thread_a = (plan_threads - {thread_b.thread_id}).pop()
            journal_a = PlanDurableJournal(store, thread_a)
            self.assertEqual(0, journal_a.current_version())
            self.assertEqual(((1, "thread A step", "pending"),), _shape(journal_a.load()))

    def test_corrupt_plan_stream_degrades_visibly_and_stops_journaling(self) -> None:
        model_first = _PlanModel()
        with AppRuntime(self._config(), model_client=model_first) as app:
            self.assertEqual(0, _drive(app, ["make a plan", "/exit"]))
            thread_id = _marker_thread(app)
            journal = PlanDurableJournal(app.assembled.store, thread_id)
            self.assertEqual(0, journal.current_version())
            # 破坏该线程计划流的最新快照:重启后的绑定必须显式退化。
            command = uuid4()
            bad = NewEvent(
                uuid4(),
                PLAN_EVENT_TYPE,
                1,
                datetime.now(timezone.utc),
                {"items": "not-a-list"},
                EventMetadata(command, command, thread_id=thread_id, actor="runtime"),
            )
            app.assembled.store.append_batch(
                (StreamWrite(
                    stream_id=journal.stream(), expected_version=0, events=(bad,),
                ),),
                idempotency_key=command,
            )
        # 重启后同一线程:退化码随回合结果可观察,板面清空。
        model = _PlanModel(texts=("fresh step",))
        with AppRuntime(self._config(), model_client=model) as app:
            outcome = app.chat("continue", thread_id=thread_id)
            self.assertEqual(
                {"ok": False, "code": "plan_stream_corrupt"},
                outcome.payload.get("plan_session"),
            )
            # 退化后 update_plan 仍可用但仅内存:板面更新,线程流不再前进。
            self.assertEqual(((1, "fresh step", "pending"),), _shape(app.plan_board().snapshot()))
            reloaded = PlanDurableJournal(app.assembled.store, thread_id)
            self.assertEqual(1, reloaded.current_version())


if __name__ == "__main__":
    unittest.main()
