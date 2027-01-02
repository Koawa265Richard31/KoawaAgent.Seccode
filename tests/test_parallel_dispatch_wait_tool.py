"""#72 模型面的并行派单与整集等待。

覆盖 issue #72 的三条验收:

- ``dispatch_child_task`` 的 ``wait=false`` 立即返回入队回执、不登记等待
  集合、父回合不暂停(对照:同一调用默认 ``wait=true`` 仍然持久等待);
- ``wait_child_tasks`` 让父回合等待全部未决子任务,没有未决子任务时返回
  明确回执、绝不进入永久等待;
- 等待集合在模型路径可达后的行为:集合扩展(唤醒后补派并入同一集合)、
  单条结果到达即唤醒、按持久化投递时间排序交付,且每条结果只投递一次。

产品路径(真实 Loop + 账本 + 暂停/恢复)由 ``_ParallelWaitModel`` 走通:
父回合先并行派两个 ``wait=false`` 子任务,然后 ``wait_child_tasks``
直到 complete;两个子回合的结论都恰好出现一次在父回合上下文里。
"""

from __future__ import annotations

import json
import tempfile
import unittest
from datetime import datetime, timedelta, timezone
from pathlib import Path
from uuid import UUID, uuid4

from seccode.agents.control import AgentBudgetLimits, AgentControlPlane
from seccode.agents.messages import MessageKind, MessageStatus
from seccode.agents.scheduler import ChildTurnOutcome
from seccode.agents.turn_wait import WAIT_REGISTERED
from seccode.control.models import TURN_PAUSED, TurnStatus
from seccode.control.runtime import ThreadRuntime
from seccode.control.sqlite_store import SqliteEventStore
from seccode.execution.loop import ToolExecutionContext
from seccode.model.protocol import (
    FinishReason,
    ItemCompleted,
    ItemStarted,
    ModelCallRef,
    ModelRequest,
    ModelStreamEvent,
    ModelTurn,
    OutputKind,
    ToolCallItem,
    ToolResultMessage,
    TurnCompleted,
    TurnStarted,
)
from seccode.runtime.app import AppRuntime
from seccode.runtime.delegation import (
    DelegationArguments,
    DelegationTool,
    DelegationWaiting,
    ThreadDelegationRuntime,
)
from tests.test_lane_f_wiring import (
    _CHILD_FINDING,
    _DelegatingModel,
    _READ_FILE_CALL,
    _config,
    _header,
    _init_repo,
    _is_child_request,
    _text_stream,
    _tool_call_stream,
)


class MutableClock:
    def __init__(self, start: datetime) -> None:
        self.value = start

    def __call__(self) -> datetime:
        return self.value


class RecordingTurnExecutor:
    """Deterministic executor double: records every request it is asked to run."""

    starts_turn = False

    def __init__(self) -> None:
        self.requests = []

    def execute(self, request) -> ChildTurnOutcome:
        self.requests.append(request)
        return ChildTurnOutcome(status="completed", result="child done")


class ScriptedParentExecutor:
    """父回合替身:第 N 次父调用跑第 N 个脚本,脚本给出本轮收场方式。

    ``wait`` 拿到等待回执就记录:complete=true 才作为本轮回执(父回合
    收场),complete=false 记录后继续等(等价于模型收到部分回执后再调一次
    等待);抛出 DelegationWaiting 时本轮以 waiting 收场,父回合随后持久
    暂停。真实 Loop 的重放语义(重放的是同一次等待调用)由产品路径测试
    覆盖,这里只驱动运行时 API。
    """

    starts_turn = False

    def __init__(self, delegation: ThreadDelegationRuntime, rounds) -> None:
        self.delegation = delegation
        self.rounds = list(rounds)
        self.parent_calls = 0
        self.child_requests = []
        self.receipts: list[dict] = []
        self.complete_flags: list[bool] = []

    def execute(self, request) -> ChildTurnOutcome:
        if request.parent_agent_id is not None:
            self.child_requests.append(request)
            return ChildTurnOutcome(status="completed", result="child done")
        index = min(self.parent_calls, len(self.rounds) - 1)
        self.parent_calls += 1
        outcome = self.rounds[index](self, request.turn_id)
        if outcome is None:
            return ChildTurnOutcome(status="waiting", wait_ref=None)
        return ChildTurnOutcome(status="completed", result="parent done")

    def wait(self, turn_id):
        """整集等待:抛 DelegationWaiting 返回 None(本轮转为等待);

        拿到回执就记录,complete=false 继续调用等待(与模型收到部分回执
        后再次调用 wait_child_tasks 一致),complete=true 返回回执收场。
        """

        for _ in range(8):
            receipt = self.wait_once(turn_id)
            if receipt is None:
                return None
            if receipt.get("complete"):
                return receipt
        raise AssertionError("wait_child_tasks did not settle within 8 passes")

    def wait_once(self, turn_id):
        """单次整集等待调用;回执记录后原样返回,暂停返回 None。"""

        try:
            receipt = self.delegation.wait_child_tasks(turn_id=turn_id)
        except DelegationWaiting:
            return None
        self.receipts.append(receipt)
        self.complete_flags.append(bool(receipt.get("complete")))
        return receipt

    def dispatch(self, turn_id, task):
        return self.delegation.dispatch_delegation(
            turn_id=turn_id, task=task,
        )


class ParallelDispatchHarness(unittest.TestCase):
    """与 test_async_dispatch 同一套进程内装配:控制面 + 调度器替身。"""

    def setUp(self) -> None:
        temporary = tempfile.TemporaryDirectory(prefix="seccode-wait-tool-")
        self.addCleanup(temporary.cleanup)
        self.database = Path(temporary.name) / "wait-tool.sqlite3"
        self.store = SqliteEventStore(self.database)
        self.clock = MutableClock(
            datetime(2026, 12, 24, 8, 0, tzinfo=timezone.utc)
        )
        self.limits = AgentBudgetLimits(
            max_depth=4, max_total_agents=16, max_concurrent_children=8,
        )
        self.control = AgentControlPlane(
            self.store, limits=self.limits, clock=self.clock, owner_id="operator-72",
        )
        self.runtime = ThreadRuntime(
            self.store, actor="wait-tool", owner_id="operator-72",
        )
        self.thread = self.runtime.create_thread("wait-tool-repo")
        self.turn = self.runtime.create_turn(
            self.thread.thread_id,
            "delegate in parallel",
            expected_thread_version=self.thread.version,
        )

    def _delegation(self, executor, *, max_in_flight=2):
        delegation = ThreadDelegationRuntime(
            self.control,
            self.runtime,
            client=object(),
            provider="wait-tool",
            model="wait-tool-model",
            max_in_flight=max_in_flight,
            turn_executor=executor,
        )
        self.addCleanup(delegation.scheduler.close)
        return delegation

    def _root(self, delegation):
        return delegation._root_for_thread(self.thread.thread_id)

    def _parent_task(self, root) -> None:
        self.control.send_message(
            root.agent_id,
            from_agent_id=None,
            kind=MessageKind.TASK,
            body_ref="parent task",
            idempotency_key="parent-task-72",
        )

    def _events_of_type(self, event_type: str):
        return [
            event
            for event in self.store.read_all(after_position=0, limit=10_000)
            if event.event_type == event_type
        ]


class WaitWithoutOutstandingChildrenTest(ParallelDispatchHarness):
    """没有未决子任务时必须给出明确回执,绝不进入永久等待。"""

    def test_wait_without_any_child_returns_receipt_without_events(self) -> None:
        executor = RecordingTurnExecutor()
        delegation = self._delegation(executor)

        receipt = delegation.wait_child_tasks(turn_id=self.turn.turn_id)

        self.assertTrue(receipt["complete"])
        self.assertEqual(0, receipt["pending"])
        self.assertEqual([], receipt["results"])
        self.assertTrue(receipt["note"])
        # 只读发现:连会话根都不签发,更没有等待集合与暂停。
        self.assertEqual([], self._events_of_type("agent.spawned.v2"))
        self.assertEqual([], self._events_of_type(WAIT_REGISTERED))
        self.assertEqual(
            TurnStatus.QUEUED, self.runtime.get_turn(self.turn.turn_id).status,
        )

    def test_settled_child_result_is_delivered_by_first_wait(self) -> None:
        """派单后、首次等待前就收场的子任务,结果不丢。"""

        executor = RecordingTurnExecutor()
        delegation = self._delegation(executor)
        receipt = delegation.dispatch_delegation(
            turn_id=self.turn.turn_id, task="inspect src.py",
        )
        child_id = UUID(receipt["child_agent_id"])
        self.assertEqual("completed", delegation.scheduler.run_turn(child_id).state)

        waited = delegation.wait_child_tasks(turn_id=self.turn.turn_id)

        self.assertTrue(waited["complete"])
        self.assertEqual(0, waited["pending"])
        self.assertEqual(1, len(waited["results"]))
        self.assertEqual(str(child_id), waited["results"][0]["child_agent_id"])
        self.assertEqual("child done", waited["results"][0]["result"])
        # 已收场子任务的结果交回过一次后有了 waiter 记录,不会重复投递。
        again = delegation.wait_child_tasks(turn_id=self.turn.turn_id)
        self.assertTrue(again["complete"])
        self.assertEqual([], again["results"])


class DispatchWithoutWaitTest(ParallelDispatchHarness):
    """``dispatch_child_task`` 的 wait=false:回执即返,不等待。"""

    def _tool_context(self, *, call_id: str):
        call_ref = ModelCallRef(uuid4(), call_id)
        return ToolExecutionContext(
            run_id=uuid4(),
            model_turn_id=call_ref.model_turn_id,
            model_round=1,
            call_ref=call_ref,
            turn_id=self.turn.turn_id,
            turn_version=self.turn.version,
            execution_id=uuid4(),
        )

    def test_wait_false_returns_queued_receipt_without_parking(self) -> None:
        executor = RecordingTurnExecutor()
        delegation = self._delegation(executor)
        tool = DelegationTool(delegation)

        result = tool(
            DelegationArguments(task="inspect src.py", wait=False),
            context=self._tool_context(call_id="call-1"),
        )

        self.assertFalse(result.is_error)
        payload = json.loads(result.content)
        self.assertEqual("queued", payload["child_state"])
        self.assertEqual("", payload["result"])
        self.assertTrue(payload["message_id"])
        self.assertIn("wait_child_tasks", payload["note"])
        child_id = UUID(payload["child_agent_id"])
        self.assertEqual(
            [MessageKind.TASK],
            [message.kind for message in self.control.mailbox.load(child_id)],
        )
        self.assertEqual(
            MessageStatus.QUEUED, self.control.mailbox.load(child_id)[0].status,
        )
        # 立即回执:子回合没执行,没有等待集合,父回合没有暂停。
        self.assertEqual([], executor.requests)
        self.assertEqual([], self._events_of_type(WAIT_REGISTERED))
        self.assertEqual(
            TurnStatus.QUEUED, self.runtime.get_turn(self.turn.turn_id).status,
        )
        # 子任务照常可被调度执行。
        self.assertEqual("completed", delegation.scheduler.run_turn(child_id).state)
        self.assertEqual(1, len(executor.requests))

    def test_default_wait_still_parks_on_durable_set(self) -> None:
        """对照:同一调用不传 wait(默认 true)仍走持久等待。"""

        executor = RecordingTurnExecutor()
        delegation = self._delegation(executor)
        tool = DelegationTool(delegation)

        with self.assertRaises(DelegationWaiting):
            tool(
                DelegationArguments(task="inspect src.py"),
                context=self._tool_context(call_id="call-1"),
            )

        registered = self._events_of_type(WAIT_REGISTERED)
        self.assertEqual(1, len(registered))
        self.assertEqual(1, len(registered[0].payload["entries"]))


class WholeSetWaitTest(ParallelDispatchHarness):
    """整集等待:暂停/唤醒/排序/一次投递。"""

    def test_parks_whole_set_wakes_on_each_result_and_orders_delivery(self) -> None:
        rounds = [
            # r1:并行派 A、B(wait=false),然后整集等待 → 持久暂停。
            lambda executor, turn_id: (
                executor.dispatch(turn_id, "task-a"),
                executor.dispatch(turn_id, "task-b"),
                executor.wait(turn_id),
            )[-1],
            # r2:被 A 的单条结果唤醒 → 交回 A(complete=false)→ 继续等待。
            lambda executor, turn_id: executor.wait(turn_id),
            # r3:B 到达后集合完整 → 交回 B(complete=true),父回合收场。
            lambda executor, turn_id: executor.wait(turn_id),
        ]
        executor = ScriptedParentExecutor(None, rounds)  # type: ignore[arg-type]
        delegation = self._delegation(executor, max_in_flight=2)
        executor.delegation = delegation
        root, _run = self._root(delegation)
        self._parent_task(root)

        parked = delegation.scheduler.run_turn(root.agent_id)
        self.assertEqual("waiting", parked.state)
        parent_turn_id = parked.turn_id
        self.assertIsNotNone(parent_turn_id)
        self.assertEqual(
            TurnStatus.PAUSED, self.runtime.get_turn(parent_turn_id).status,
        )
        self.assertEqual(0, delegation.slots.in_flight)
        registered = self._events_of_type(WAIT_REGISTERED)
        paused = self._events_of_type(TURN_PAUSED)
        self.assertEqual(1, len(registered))
        self.assertEqual(2, len(registered[0].payload["entries"]))
        self.assertLess(registered[0].global_position, paused[0].global_position)
        self.assertEqual("waiting_for_child", paused[0].payload["reason"])
        dispatches = delegation.child_wait_document(parent_turn_id)["entries"]
        for item in dispatches:
            message = self.control.mailbox.load(UUID(item["child_agent_id"]))[0]
            self.assertEqual(MessageStatus.QUEUED, message.status)
            self.assertEqual(MessageKind.TASK, message.kind)
        child_a = UUID(dispatches[0]["child_agent_id"])
        child_b = UUID(dispatches[1]["child_agent_id"])

        # A 先收场:单条结果到达即唤醒父回合(QUEUED),集合未完整。
        self.assertEqual("completed", delegation.scheduler.run_turn(child_a).state)
        self.assertEqual(
            TurnStatus.QUEUED, self.runtime.get_turn(parent_turn_id).status,
        )
        self.assertEqual(
            0, len(self._events_of_type("delegation.wait-ready.v1")),
        )

        # 唤醒的重放交回 A(complete=false,pending=1),再次等待后回到 PAUSED。
        rewait = delegation.scheduler.run_turn(root.agent_id)
        self.assertEqual("waiting", rewait.state)
        self.assertEqual(2, executor.parent_calls)
        self.assertFalse(executor.complete_flags[-1])
        self.assertEqual(1, len(executor.receipts[-1]["results"]))
        self.assertEqual(str(child_a), executor.receipts[-1]["results"][0]["child_agent_id"])
        self.assertEqual(1, executor.receipts[-1]["pending"])
        self.assertEqual(
            TurnStatus.PAUSED, self.runtime.get_turn(parent_turn_id).status,
        )
        self.assertEqual(0, delegation.slots.in_flight)

        # B 后收场,但持久化投递时间更早(时钟回拨):排序按持久化时间。
        self.clock.value -= timedelta(seconds=30)
        self.assertEqual("completed", delegation.scheduler.run_turn(child_b).state)
        self.assertEqual(
            TurnStatus.QUEUED, self.runtime.get_turn(parent_turn_id).status,
        )

        done = delegation.scheduler.run_turn(root.agent_id)
        self.assertEqual("completed", done.state)
        self.assertEqual(3, executor.parent_calls)
        self.assertTrue(executor.complete_flags[-1])
        # 每条结果只投递一次:A 在唤醒回执里,B 在完整回执里。
        delivered = [
            item["child_agent_id"]
            for receipt in executor.receipts
            for item in receipt["results"]
        ]
        self.assertEqual([str(child_a), str(child_b)], delivered)
        self.assertEqual(
            0, delegation.slots.in_flight,
        )
        # 持久化投递时间排序的文档视图:B 更早但仍按时间在前,序号更大。
        document = delegation.child_wait_document(parent_turn_id)
        self.assertTrue(document["complete"])
        ordered = [entry["child_agent_id"] for entry in document["results"]]
        self.assertEqual([str(child_b), str(child_a)], ordered)
        self.assertGreater(document["results"][0]["sequence"], document["results"][1]["sequence"])
        self.assertLess(
            document["results"][0]["delivered_at"],
            document["results"][1]["delivered_at"],
        )

    def test_rewaking_after_partial_does_not_redeliver_earlier_results(self) -> None:
        """唤醒后的再次等待不得把已交回的结果再交一遍(空转唤醒防护)。"""

        rounds = [
            lambda executor, turn_id: (
                executor.dispatch(turn_id, "task-a"),
                executor.dispatch(turn_id, "task-b"),
                executor.wait(turn_id),
            )[-1],
            lambda executor, turn_id: executor.wait(turn_id),
            lambda executor, turn_id: executor.wait(turn_id),
        ]
        executor = ScriptedParentExecutor(None, rounds)  # type: ignore[arg-type]
        delegation = self._delegation(executor, max_in_flight=2)
        executor.delegation = delegation
        root, _run = self._root(delegation)
        self._parent_task(root)
        parked = delegation.scheduler.run_turn(root.agent_id)
        parent_turn_id = parked.turn_id
        dispatches = executor.delegation.child_wait_document(parent_turn_id)[
            "entries"
        ]
        child_a = UUID(dispatches[0]["child_agent_id"])
        child_b = UUID(dispatches[1]["child_agent_id"])

        self.assertEqual("completed", delegation.scheduler.run_turn(child_a).state)
        delegation.scheduler.run_turn(root.agent_id)
        # r2 交回 A 后再次等待:此刻没有任何新结果,必须回到等待而不是
        # 把 A 再交一遍(否则模型会被空转唤醒循环套住)。
        self.assertEqual(1, len(executor.receipts))
        self.assertEqual([str(child_a)], [
            item["child_agent_id"] for item in executor.receipts[0]["results"]
        ])

        self.assertEqual("completed", delegation.scheduler.run_turn(child_b).state)
        delegation.scheduler.run_turn(root.agent_id)
        delivered = [
            item["child_agent_id"]
            for receipt in executor.receipts
            for item in receipt["results"]
        ]
        self.assertEqual([str(child_a), str(child_b)], delivered)
        self.assertTrue(executor.complete_flags[-1])

    def test_dispatching_after_partial_wake_extends_the_open_set(self) -> None:
        """集合扩展:唤醒后补派的子任务并入同一个等待集合。"""

        def wake_dispatch_and_rewait(executor, turn_id):
            receipt = executor.wait_once(turn_id)  # A 的部分回执(complete=false)
            if receipt is None:
                return None
            executor.dispatch(turn_id, "task-c")  # 唤醒后补派 → 并入等待集合
            return executor.wait(turn_id)  # B、C 仍未决 → 再次持久暂停

        rounds = [
            lambda executor, turn_id: (
                executor.dispatch(turn_id, "task-a"),
                executor.dispatch(turn_id, "task-b"),
                executor.wait(turn_id),
            )[-1],
            wake_dispatch_and_rewait,
            lambda executor, turn_id: executor.wait(turn_id),
            lambda executor, turn_id: executor.wait(turn_id),
        ]
        executor = ScriptedParentExecutor(None, rounds)  # type: ignore[arg-type]
        delegation = self._delegation(executor, max_in_flight=2)
        executor.delegation = delegation
        root, _run = self._root(delegation)
        self._parent_task(root)
        parked = delegation.scheduler.run_turn(root.agent_id)
        parent_turn_id = parked.turn_id
        dispatches = delegation.child_wait_document(parent_turn_id)["entries"]
        child_a = UUID(dispatches[0]["child_agent_id"])
        child_b = UUID(dispatches[1]["child_agent_id"])

        self.assertEqual("completed", delegation.scheduler.run_turn(child_a).state)
        delegation.scheduler.run_turn(root.agent_id)
        # 唤醒后补派的 C 并入了等待集合:集合现在覆盖 A、B、C。
        document = delegation.child_wait_document(parent_turn_id)
        entry_ids = {UUID(item["child_agent_id"]) for item in document["entries"]}
        self.assertEqual(3, len(document["entries"]))
        self.assertEqual({child_a, child_b} | entry_ids - {child_a, child_b}, entry_ids)
        child_c = next(iter(entry_ids - {child_a, child_b}))

        self.assertEqual("completed", delegation.scheduler.run_turn(child_b).state)
        delegation.scheduler.run_turn(root.agent_id)
        self.assertEqual("completed", delegation.scheduler.run_turn(child_c).state)
        done = delegation.scheduler.run_turn(root.agent_id)
        self.assertEqual("completed", done.state)
        delivered = [
            item["child_agent_id"]
            for receipt in executor.receipts
            for item in receipt["results"]
        ]
        self.assertEqual(
            {str(child_a), str(child_b), str(child_c)}, set(delivered),
        )
        self.assertEqual(3, len(delivered))
        self.assertTrue(executor.complete_flags[-1])


class _ParallelWaitModel:
    """产品路径模型:父回合并行派两个 wait=false 子任务再整集等待。

    父回合先发两个 ``wait=false`` 派单,看到派单回执后调 ``wait_child_tasks``;
    之后每轮看最近一条工具回执:等待回执 complete=false → 再等;
    complete=true → 交最终答复。子回合第一轮读 src.py,第二轮交结论——
    按本请求有没有工具结果分轮,与两个子回合的调度先后无关。
    """

    def __init__(self) -> None:
        self.requests: list[tuple[str, ModelRequest]] = []
        self.labels: list[str] = []
        self.wait_receipts: list[dict] = []

    def stream(self, request: ModelRequest):
        label = "child" if _is_child_request(request) else "parent"
        number = 1 + sum(item.startswith(label) for item in self.labels)
        self.labels.append(f"{label}#{number}")
        self.requests.append((label, request))
        results = [
            item
            for item in request.input_items
            if isinstance(item, ToolResultMessage)
        ]
        if label == "child":
            if results:
                return _text_stream(request, _CHILD_FINDING)
            return _tool_call_stream(request, "read_file", _READ_FILE_CALL)
        if not results:
            return _two_tool_calls_stream(
                request,
                (
                    (
                        "dispatch_child_task",
                        json.dumps({"task": "find where VALUE is defined", "wait": False}),
                    ),
                    (
                        "dispatch_child_task",
                        json.dumps({"task": "summarize src.py", "wait": False}),
                    ),
                ),
            )
        last = results[-1]
        payload = json.loads(last.content)
        if last.call_ref.call_id.startswith("call-dispatch_child_task"):
            assert payload.get("message_id"), payload
            return _tool_call_stream(request, "wait_child_tasks", "{}")
        self.wait_receipts.append(payload)
        if payload.get("complete"):
            return _text_stream(request, "done")
        return _tool_call_stream(request, "wait_child_tasks", "{}")


def _two_tool_calls_stream(
    request: ModelRequest, calls: tuple[tuple[str, str], ...],
) -> tuple[ModelStreamEvent, ...]:
    items = tuple(
        ToolCallItem(
            index, f"item-{name}-{index}", f"call-{name}-{index}", name, arguments,
        )
        for index, (name, arguments) in enumerate(calls)
    )
    events: list[ModelStreamEvent] = [
        TurnStarted(_header(request, "r-tools", 0), request.model),
    ]
    for index, item in enumerate(items):
        events.append(ItemStarted(
            _header(request, "r-tools", 1 + index * 2),
            item.canonical_index, item.item_id, OutputKind.TOOL_CALL,
            item.call_id, item.name,
        ))
        events.append(ItemCompleted(
            _header(request, "r-tools", 2 + index * 2), item,
        ))
    events.append(TurnCompleted(
        _header(request, "r-tools", 1 + len(items) * 2),
        ModelTurn(
            request.model_turn_id, request.provider, request.model, "r-tools",
            items, FinishReason.TOOL_CALLS,
        ),
    ))
    return tuple(events)


class ModelFaceParallelDispatchTest(unittest.TestCase):
    """产品路径:真实 Loop + 账本 + 暂停/恢复走通并行派单与整集等待。"""

    def test_parallel_dispatch_parks_once_per_wait_and_collects_both(self) -> None:
        temporary = tempfile.TemporaryDirectory(prefix="seccode-wait-model-")
        self.addCleanup(temporary.cleanup)
        repo = Path(temporary.name) / "repo"
        repo.mkdir()
        _init_repo(repo)
        config = _config(repo, max_in_flight_turns=1)
        model = _ParallelWaitModel()
        app = AppRuntime(config, model_client=model)
        self.addCleanup(app.close)

        outcome = app.run("delegate two readings in parallel")

        # 任务回合按既有完成门收场(纯文字结论不产验证证据,与单派单路径
        # 的收场口径一致):关键在回合走完了并行派单 → 整集等待 → 逐条唤醒。
        self.assertEqual((False, "turn_failed"), (outcome.ok, outcome.code))
        self.assertEqual("d2:verification_required", outcome.payload["error"])
        # parent#1 发出两个 wait=false 派单;parent#2 调 wait_child_tasks
        # → 登记两个子任务并持久暂停。之后每个子回合先被推进收场,父回合
        # 按唤醒分轮:parent#3 是 A 的单条唤醒(部分回执),parent#4 收到
        # 完整回执后交最终答复。
        self.assertEqual(
            [
                "parent#1",
                "parent#2",
                "child#1", "child#2",
                "parent#3",
                "child#3", "child#4",
                "parent#4",
            ],
            model.labels,
        )
        self.assertEqual(2, len(model.wait_receipts))
        self.assertFalse(model.wait_receipts[0]["complete"])
        self.assertEqual(1, model.wait_receipts[0]["pending"])
        self.assertTrue(model.wait_receipts[1]["complete"])
        self.assertEqual(0, model.wait_receipts[1]["pending"])

        execution = app._execution_plane
        delegation = execution.delegation
        self.assertEqual(0, delegation.slots.in_flight)
        parent_turn_id = UUID(outcome.payload["turn_id"])
        turn_events = execution.store.read_stream(
            __import__(
                "seccode.control.event_store", fromlist=["StreamId"],
            ).StreamId("turn", parent_turn_id),
        )
        types = [event.event_type for event in turn_events]
        # 一个父回合,暂停与恢复都发生在同一个 Turn 上。
        self.assertEqual(1, types.count("turn.created.v1"))
        paused = next(
            event for event in turn_events if event.event_type == TURN_PAUSED
        )
        self.assertEqual("waiting_for_child", paused.payload["reason"])
        registered = [
            event
            for event in execution.store.read_all(after_position=0, limit=10_000)
            if event.event_type == WAIT_REGISTERED
        ]
        # 首次登记覆盖两个并行子任务;每次唤醒后的重放/再等待按水位推进。
        self.assertGreaterEqual(len(registered), 3)
        self.assertEqual(2, len(registered[0].payload["entries"]))
        self.assertLess(registered[0].global_position, paused.global_position)
        child_completions = [
            event
            for event in execution.store.read_all(after_position=0, limit=10_000)
            if event.event_type == "turn.completed.v1"
            and event.stream_id.aggregate_id != parent_turn_id
        ]
        self.assertEqual(2, len(child_completions))

        # 两条子结论恰好各出现一次:父回合上下文里有 wait=false 的入队回执
        # ×2、部分回执 ×1、完整回执 ×1,结论文本只由等待回执携带。
        final_request = model.requests[-1][1]
        receipts = [
            json.loads(item.content)
            for item in final_request.input_items
            if isinstance(item, ToolResultMessage)
            and not item.is_error
        ]
        self.assertEqual(4, len(receipts))
        conclusions = [
            item["result"]
            for receipt in receipts
            for item in receipt.get("results", [])
        ]
        self.assertEqual([_CHILD_FINDING, _CHILD_FINDING], conclusions)
        queued = [
            receipt
            for receipt in receipts
            if receipt.get("child_state") == "queued"
        ]
        self.assertEqual(2, len(queued))
        for receipt in queued:
            self.assertTrue(receipt["message_id"])

    def test_waiting_payload_next_guidance_matches_wait_tool_contract(self) -> None:
        """暂停回执的 next 续跑指引与新工具的契约一致(#70 第六轮)。"""

        temporary = tempfile.TemporaryDirectory(prefix="seccode-wait-note-")
        self.addCleanup(temporary.cleanup)
        repo = Path(temporary.name) / "repo"
        repo.mkdir()
        _init_repo(repo)
        config = _config(repo, max_in_flight_turns=2)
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
        try:
            outcome = app.run("delegate the reading")
        finally:
            execution.delegation.scheduler.run_ready = original_run_ready
            app.close()
        self.assertFalse(outcome.ok)
        self.assertEqual("turn_waiting_for_child", outcome.code)
        guidance = outcome.payload["next"]
        self.assertEqual("resume", guidance["action"])
        self.assertIn(outcome.payload["turn_id"], guidance["command"])
        # 与 wait_child_tasks 的契约同一口径:父回合等子任务收场并自动续跑,
        # 名额不足只是推迟;手动 resume 是兜底入口。
        self.assertIn("自动续跑", guidance["note"])
        self.assertIn("子任务收场", guidance["note"])


if __name__ == "__main__":
    unittest.main()
