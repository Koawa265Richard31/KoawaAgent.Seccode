"""#75:派单的 scopes 参数只认父级已有的能力名,猜错的名字不算越权。

覆盖 issue 的三条验收:

1. 传不存在的能力名(例如 ``["read"]``)以独立的 ``delegation_scope_invalid``
   拒绝,回执列出父级已有的权限名,且不签发任何子 Agent。
2. 传父权限的子集:照常派单,子 Agent 的持久 scopes 就是声明的子集。
3. 传超集(权限名真实存在、只是父级没有):仍是 ``child_scope_escalation``。

被拒即零写入对冷线程也成立:scopes 校验发生在任何写入之前——冷线程连
会话根都不签发,校验对照的是会话根固定会持有的那组能力名
(``SESSION_ROOT_SCOPES``,与签发共用同一份常量)。测试不预先签发会话根来
绕开这条路径。能力名的判定按运行时实际的合法集合(装配配置的根主体权限
∪ 父级已持有的权限名),测试同时钉住:配置清单比父级权限窄时,父级已有
的名字照样能传。
"""

from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest import mock
from uuid import UUID, uuid4

from seccode.agents.control import AgentBudgetLimits, AgentControlPlane
from seccode.agents.graph import AgentError, ContextMode
from seccode.agents.messages import MessageKind
from seccode.agents.scheduler import ChildTurnOutcome
from seccode.control.runtime import ThreadRuntime
from seccode.control.sqlite_store import SqliteEventStore
from seccode.model.protocol import (
    AssistantTextItem,
    FinishReason,
    ItemCompleted,
    ItemStarted,
    ModelCallRef,
    ModelRequest,
    ModelStreamEvent,
    ModelTurn,
    OutputKind,
    StreamHeader,
    TurnCompleted,
    TurnStarted,
)
from seccode.runtime.config import PolicyConfig
from seccode.runtime.delegation import (
    SESSION_ROOT_SCOPES,
    DelegationArguments,
    DelegationScopeInvalid,
    DelegationTool,
    ThreadDelegationRuntime,
    _session_root_key,
)


def _header(request: ModelRequest, response_id: str, sequence: int) -> StreamHeader:
    return StreamHeader(
        ModelCallRef(
            request.provider, request.model, request.model_turn_id, response_id,
            sequence, sequence,
        ),
        response_id,
        sequence,
        sequence,
    )


def _text_stream(request: ModelRequest, text: str) -> tuple[ModelStreamEvent, ...]:
    item = AssistantTextItem(0, "scope-final", text)
    turn = ModelTurn(
        request.model_turn_id,
        request.provider,
        request.model,
        "r1",
        (item,),
        FinishReason.STOP,
    )
    return (
        TurnStarted(_header(request, "r1", 0), request.model),
        ItemStarted(
            _header(request, "r1", 1), 0, item.item_id, OutputKind.ASSISTANT_TEXT,
        ),
        ItemCompleted(_header(request, "r1", 2), item),
        TurnCompleted(_header(request, "r1", 3), turn),
    )


class _TextModel:
    """Deterministic text-only model: one assistant answer per turn."""

    def stream(self, request: ModelRequest) -> tuple[ModelStreamEvent, ...]:
        return _text_stream(request, "ok")


class _StubTurnExecutor:
    """执行适配桩:子回合直接按完成收场,回执只取结果文本。"""

    def __init__(self) -> None:
        self.last_final_text = None
        self.requests = []

    def execute(self, request) -> ChildTurnOutcome:
        self.requests.append(request)
        self.last_final_text = "stub-done"
        return ChildTurnOutcome(status="completed", result="stub-done")


class DispatchScopeRefusalTest(unittest.TestCase):
    """派单 scopes 的三条验收:未知名字、子集、超集。"""

    def setUp(self) -> None:
        temporary = tempfile.TemporaryDirectory(prefix="seccode-dispatch-scopes-")
        self.addCleanup(temporary.cleanup)
        self.store = SqliteEventStore(Path(temporary.name) / "delegation.sqlite3")
        self.control = AgentControlPlane(
            self.store,
            limits=AgentBudgetLimits(
                max_depth=4, max_total_agents=16, max_concurrent_children=8,
            ),
            owner_id="operator-7",
        )
        self.runtime = ThreadRuntime(self.store, actor="scopes", owner_id="operator-7")
        delegation = ThreadDelegationRuntime(
            self.control, self.runtime, client=_TextModel(),
            provider="scopes", model="scopes-model",
            turn_executor=_StubTurnExecutor(),
        )
        self.delegation = delegation
        self.addCleanup(delegation.scheduler.close)
        thread = self.runtime.create_thread("repo")
        self.turn = self.runtime.create_turn(
            thread.thread_id, "delegate", expected_thread_version=thread.version,
        )
        # 不预签发会话根:被拒派单的零写入断言必须覆盖"冷线程连根都不签发"
        # 这条路径(#75 审查意见),根要么由被测派单自己签发,要么不存在。

    def _events(self) -> int:
        return len(self.store.read_all(after_position=0, limit=10_000))

    def _session_root_in_store(self):
        return self.control.find_spawned(
            parent_agent_id=None,
            semantic_idempotency_key=_session_root_key(self.turn.thread_id),
        )

    def _warm_thread_with_a_successful_dispatch(self):
        """用一次放行的派单把会话根真实签发出来(而不是测试里手工预签发)。"""

        outcome = self.delegation.run_delegation(
            turn_id=self.turn.turn_id, task="inspect", scopes=["workspace.read"],
        )
        return self.control.graph.load(UUID(outcome["child_agent_id"]))

    def test_a_rejected_dispatch_on_a_cold_thread_writes_nothing(self) -> None:
        # 冷线程上的第一次派单就被拒:零事件写入,会话根也不签发——校验在
        # 任何写入之前,对照的是会话根固定会持有的那组能力名。修复前这次
        # 派单先签发根(spawn + attempt 两条事件)才被拒。
        before = self._events()

        with self.assertRaises(AgentError) as failure:
            self.delegation.run_delegation(
                turn_id=self.turn.turn_id, task="inspect", scopes=["read"],
            )

        self.assertEqual("delegation_scope_invalid", failure.exception.code)
        self.assertEqual(
            tuple(sorted(SESSION_ROOT_SCOPES)),
            getattr(failure.exception, "valid_scopes", None),
        )
        self.assertEqual(before, self._events())
        self.assertIsNone(self._session_root_in_store())
        self.assertEqual({}, self.delegation._roots)

    def test_an_unknown_scope_name_is_refused_and_issues_no_child(self) -> None:
        # 验收 1:不存在的权限名不是越权,是猜错的名字;错误码独立且回执
        # 列出父级已有的权限名。修复前这一请求报 child_scope_escalation。
        # 父级已存在(由一次放行的派单签发),校验读它的持久 scopes。
        self._warm_thread_with_a_successful_dispatch()
        root = self._session_root_in_store()
        self.assertIsNotNone(root)
        children_before = [
            child.agent_id for child in self.control.graph.children(root.agent_id)
        ]
        before = self._events()

        with self.assertRaises(AgentError) as failure:
            self.delegation.run_delegation(
                turn_id=self.turn.turn_id, task="inspect", scopes=["read"],
            )

        self.assertEqual("delegation_scope_invalid", failure.exception.code)
        self.assertEqual(
            tuple(sorted(root.scopes)),
            getattr(failure.exception, "valid_scopes", None),
        )
        # 不签发任何子 Agent:事件零新增,根下的子 Agent 一个不多。
        self.assertEqual(before, self._events())
        self.assertEqual(
            children_before,
            [child.agent_id for child in self.control.graph.children(root.agent_id)],
        )

    def test_an_unknown_name_is_refused_against_the_attached_vocabulary(self) -> None:
        # 同一判定接上装配后照旧:词汇来自配置的根主体权限 ∪ 父级权限,
        # 不是说明文本里的手写清单。
        self.delegation.attach(SimpleNamespace(
            config=SimpleNamespace(policy=PolicyConfig()),
        ))
        before = self._events()

        with self.assertRaises(AgentError) as failure:
            self.delegation.run_delegation(
                turn_id=self.turn.turn_id, task="inspect", scopes=["read"],
            )

        self.assertEqual("delegation_scope_invalid", failure.exception.code)
        self.assertEqual(
            tuple(sorted(SESSION_ROOT_SCOPES)),
            getattr(failure.exception, "valid_scopes", None),
        )
        self.assertEqual(before, self._events())
        self.assertIsNone(self._session_root_in_store())

    def test_a_subset_of_the_parent_scopes_is_accepted(self) -> None:
        # 验收 2:子集照常派单,持久事实就是声明的子集。
        outcome = self.delegation.run_delegation(
            turn_id=self.turn.turn_id, task="inspect",
            scopes=["workspace.read"],
        )

        child = self.control.graph.load(UUID(outcome["child_agent_id"]))
        self.assertEqual(("workspace.read",), child.scopes)
        self.assertEqual("stub-done", outcome["result"])

    def test_a_superset_of_real_capabilities_is_still_escalation(self) -> None:
        # 验收 3:权限名真实存在、只是父级没有,仍是既有 child_scope_escalation。
        # 父级用一个权限收窄的根 Agent(调度器管理的父回合路径),装配里挂着
        # 默认权限词汇,让"真实存在"与"父级没有"可以同时成立。
        self.delegation.attach(SimpleNamespace(
            config=SimpleNamespace(policy=PolicyConfig()),
        ))
        narrowed = self.control.spawn_agent(
            parent_agent_id=None,
            task_id="narrow-root",
            principal_id="root",
            scopes=("workspace.read",),
            context_mode=ContextMode.FRESH,
            thread_id=self.turn.thread_id,
        )
        running = self.control.start_attempt(
            narrowed.agent_id, expected_version=narrowed.version, lease_seconds=3600,
        )
        message = self.control.send_message(
            narrowed.agent_id,
            from_agent_id=None,
            kind=MessageKind.TASK,
            body_ref="dispatch",
            idempotency_key="task:narrow-root-1",
        )
        _, turn = self.delegation.scheduler._bind_turn(narrowed.agent_id, message)
        before = self._events()

        with self.assertRaises(AgentError) as failure:
            self.delegation.run_delegation(
                turn_id=turn.turn_id, task="inspect",
                scopes=["workspace.read", "sandbox.test"],
            )

        self.assertEqual("child_scope_escalation", failure.exception.code)
        # 拒绝即零写入:收窄的根下没有派生出任何子 Agent。
        self.assertEqual(before, self._events())
        self.assertEqual([], self.control.graph.children(narrowed.agent_id))
        # 真越权沿用既有错误类型:回执不带合法取值列表。
        self.assertIsNone(getattr(failure.exception, "valid_scopes", None))
        self.assertIsNotNone(running.run_id)

    def test_a_scope_the_parent_holds_passes_even_when_config_lists_fewer(self) -> None:
        # 词汇 = 配置的根主体权限 ∪ 父级已持有的权限:配置清单比父级窄时,
        # 父级已有的名字不因配置缺项而被当成不存在的名字(既有放行不变)。
        self.delegation.attach(SimpleNamespace(
            config=SimpleNamespace(
                policy=SimpleNamespace(principal_scopes=("workspace.read",)),
            ),
        ))

        outcome = self.delegation.run_delegation(
            turn_id=self.turn.turn_id, task="inspect", scopes=["workspace.write"],
        )

        child = self.control.graph.load(UUID(outcome["child_agent_id"]))
        self.assertEqual(("workspace.write",), child.scopes)


class DispatchScopeReceiptTest(unittest.TestCase):
    """``dispatch_child_task`` 的错误回执:未知名字给出合法取值,其余形状不变。"""

    def test_the_receipt_lists_the_parent_scopes_for_unknown_names(self) -> None:
        delegation = SimpleNamespace(
            run_delegation=mock.Mock(
                side_effect=DelegationScopeInvalid(
                    valid_scopes=(
                        "mcp.use", "sandbox.test", "workspace.read", "workspace.write",
                    ),
                ),
            ),
        )

        result = DelegationTool(delegation)(
            DelegationArguments(task="inspect src.py", scopes=("read",)),
            context=SimpleNamespace(turn_id=uuid4()),
        )

        self.assertTrue(result.is_error)
        self.assertEqual(
            {
                "error": {
                    "code": "delegation_scope_invalid",
                    "valid_scopes": [
                        "mcp.use", "sandbox.test", "workspace.read", "workspace.write",
                    ],
                },
            },
            json.loads(result.content),
        )

    def test_other_error_codes_keep_the_plain_receipt_shape(self) -> None:
        delegation = SimpleNamespace(
            run_delegation=mock.Mock(
                side_effect=AgentError("delegation_mode_invalid"),
            ),
        )

        result = DelegationTool(delegation)(
            DelegationArguments(task="inspect src.py", mode="review"),
            context=SimpleNamespace(turn_id=uuid4()),
        )

        self.assertTrue(result.is_error)
        self.assertEqual(
            {"error": {"code": "delegation_mode_invalid"}},
            json.loads(result.content),
        )


if __name__ == "__main__":
    unittest.main()
