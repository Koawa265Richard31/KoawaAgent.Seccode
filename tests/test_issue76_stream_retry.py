"""#76 回归：retryable 流中断在「响应未被消费」时做有界自动重试。

验收对应：
1. 本地假模型第一次缺结束标记、第二次正常 → 回合自动完成，工具调用只执行一次；
2. 连续缺结束标记 → 固定次数重试后按现状失败（d2:openai.missing_done），
   动作不重复，应用层上报 turn_final_reply_failed 稳定码；
3. 不可重试的流错误不重试；
4. Loop 纪律失败（如空 final）即使主体已完成也不进回复失败标记。

审查返工补充：response identity 建立前的 retryable 流中断（适配器以普通
``ModelError(retryable=True)`` 冒出，无 typed terminal）同样进入重试边界，
并有端到端用例覆盖；重试退避期间持续检查取消与 ownership，不再是裸 sleep。

重试边界的安全性：失败发生在模型请求阶段，此时本轮没有任何工具执行、没有
落任何 model/tool 事实（两者都在完整校验的 ModelTurn 之后），重试只重发同
一个模型请求；响应里出现过 ItemCompleted 即视为已消费，不再重试。
"""
from __future__ import annotations

import tempfile
import threading
import unittest
from collections.abc import Iterable
from contextlib import redirect_stdout
from io import StringIO
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch
from uuid import UUID, uuid4

from seccode.control.event_store import StreamId
from seccode.control.models import TurnStatus
from seccode.control.runtime import ThreadRuntime
from seccode.control.sqlite_store import SqliteEventStore
from seccode.execution.loop import (
    AgentLoop,
    AgentLoopCancelled,
    AgentLoopError,
    CancellationToken,
    _STREAM_RETRY_LIMIT,
)
from seccode.execution.worker import TurnWorker
from seccode.ledger import READ_ONLY_PROFILE, LedgerExecutor, ToolLedgerStore
from seccode.model.openai_client import (
    OpenAICompatibleChatClient,
    OpenAICompatibleClientError,
)
from seccode.model.protocol import (
    AssistantTextItem,
    ContentDelta,
    ContentKind,
    FinishReason,
    ItemCompleted,
    ItemStarted,
    ModelRequest,
    ModelStreamEvent,
    ModelStreamFailure,
    OutputKind,
    StreamFailed,
    StreamFailureKind,
    ToolCallItem,
    TurnStarted,
    StreamHeader,
    UserMessage,
)
from seccode.recovery import CheckpointStore
from seccode.telemetry.trace import TraceProbe
from tests.test_agent_loop import (
    READ_FILE,
    RecordingToolExecutor,
    ScriptedClient,
    ToolExecutionResult,
    _final_script,
    _header,
    _tool_script,
)
from tests.test_d22_stream_retry import (
    _FakeResponse,
    _RecordingUrlOpen,
    _request,
    _sse,
    _chunk,
)


def _truncated_script(
    text: str,
    response_id: str,
    *,
    code: str = "openai.missing_done",
    retryable: bool = True,
    kind: StreamFailureKind = StreamFailureKind.STREAM_INTERRUPTED,
    completed: bool = False,
):
    """模拟 Provider 在 EOF 处没有 [DONE] 的流：deltas 之后 typed 失败。

    与 openai_client 对缺结束标记的真实产出一致（TurnStarted + ItemStarted +
    ContentDelta 后接 StreamFailed）。``completed`` 再补一个 ItemCompleted，
    用于构造「响应已被消费」的流。
    """

    def script(request: ModelRequest) -> tuple[ModelStreamEvent, ...]:
        sequence = 0

        def header() -> StreamHeader:
            nonlocal sequence
            value = _header(request, response_id, sequence)
            sequence += 1
            return value

        events = [
            TurnStarted(header(), request.model),
            ItemStarted(
                header(),
                0,
                f"item-{response_id}",
                OutputKind.ASSISTANT_TEXT,
            ),
            ContentDelta(
                header(),
                0,
                f"item-{response_id}",
                ContentKind.ASSISTANT_TEXT,
                text,
            ),
        ]
        if completed:
            events.append(
                ItemCompleted(
                    header(),
                    AssistantTextItem(0, f"item-{response_id}", text),
                ),
            )
        events.append(StreamFailed(header(), kind, code, retryable))
        return tuple(events)

    return script


class _RecordingTraceSink:
    """收集 TraceProbe，验证每次重试都有可见记录。"""

    def __init__(self) -> None:
        self.probes: list[TraceProbe] = []

    def emit(self, probe: TraceProbe) -> None:
        self.probes.append(probe)


class LoopStreamRetryTest(unittest.TestCase):
    """Loop 层：未消费的 retryable 流中断自动重试，已消费/不可重试不重试。"""

    def _run(self, client, executor=None, *, trace_sink=None):
        loop = AgentLoop(
            client,
            tool_executor=executor,
            trace_sink=trace_sink,
            stream_retry_backoff_seconds=0,
        )
        return loop.run(
            run_id=uuid4(),
            input_items=(UserMessage("input-1", "修复失败测试"),),
            provider="test-provider",
            model="test-model",
        )

    def test_missing_done_once_in_final_reply_is_retried_and_turn_completes(self):
        """验收 1：第一次缺结束标记、第二次正常 → 自动完成，工具只执行一次。"""
        sink = _RecordingTraceSink()
        client = ScriptedClient(
            _tool_script(
                (("call-read", "read_file", '{"path":"README.md"}'),),
                "response-tools",
            ),
            _truncated_script("半截回复", "truncated-1"),
            _final_script("修改完成，测试通过", "response-final"),
        )
        executor = RecordingToolExecutor(
            ToolExecutionResult("README content"),
            definitions=(READ_FILE,),
        )

        result = self._run(client, executor, trace_sink=sink)

        self.assertEqual("修改完成，测试通过", result.final_text)
        self.assertEqual(2, result.model_rounds)
        self.assertEqual(1, result.tool_calls)
        self.assertEqual(
            ["read_file"], [call.name for call, _ in executor.calls],
        )
        # 缺结束标记的那轮被原样重发了一次：共 3 次模型请求。
        self.assertEqual(3, len(client.requests))
        self.assertEqual(0, client.remaining_scripts)
        # 每次重试都有可见记录。
        retries = [probe for probe in sink.probes if probe.kind == "round_retry"]
        self.assertEqual(1, len(retries))
        self.assertEqual(1, retries[0].fields["attempt"])
        self.assertEqual("openai.missing_done", retries[0].fields["result_code"])

    def test_retryable_adapter_error_before_identity_is_retried(self):
        """identity 建立前的 retryable 适配器错误也要重试（审查返工 #76）。

        与 openai_client 对「零内容即被截断的流」的真实产出一致：以普通
        OpenAICompatibleClientError(retryable=True) 冒出，没有 typed
        terminal；它与 typed 流失败同码、同标记，重试边界必须同样覆盖。
        """
        sink = _RecordingTraceSink()
        client = ScriptedClient(
            _tool_script(
                (("call-read", "read_file", '{"path":"README.md"}'),),
                "response-tools",
            ),
            OpenAICompatibleClientError("openai.missing_done", retryable=True),
            _final_script("修改完成，测试通过", "response-final"),
        )
        executor = RecordingToolExecutor(
            ToolExecutionResult("README content"),
            definitions=(READ_FILE,),
        )

        result = self._run(client, executor, trace_sink=sink)

        self.assertEqual("修改完成，测试通过", result.final_text)
        self.assertEqual(2, result.model_rounds)
        self.assertEqual(1, result.tool_calls)
        self.assertEqual(
            ["read_file"], [call.name for call, _ in executor.calls],
        )
        # 同一支流被原样重发了一次：共 3 次模型请求。
        self.assertEqual(3, len(client.requests))
        self.assertEqual(0, client.remaining_scripts)
        retries = [probe for probe in sink.probes if probe.kind == "round_retry"]
        self.assertEqual(1, len(retries))
        self.assertEqual("openai.missing_done", retries[0].fields["result_code"])

    def test_non_retryable_adapter_error_is_not_retried(self):
        """identity 前的不可重试适配器错误原样失败，不重发模型请求。"""
        client = ScriptedClient(
            OpenAICompatibleClientError("openai.http_error"),
            _final_script("不应到达", "response-never"),
        )
        executor = RecordingToolExecutor(definitions=(READ_FILE,))

        with self.assertRaises(OpenAICompatibleClientError) as raised:
            self._run(client, executor)

        self.assertEqual("openai.http_error", raised.exception.code)
        self.assertFalse(raised.exception.retryable)
        self.assertEqual(1, len(client.requests))
        self.assertEqual([], executor.calls)

    def test_persistent_missing_done_fails_after_bounded_retries(self):
        """验收 2：连续缺结束标记 → 固定次数重试后按现状失败，工具不重复。"""
        client = ScriptedClient(
            _tool_script(
                (("call-read", "read_file", '{"path":"README.md"}'),),
                "response-tools",
            ),
            *(
                _truncated_script(f"半截{n}", f"truncated-{n}")
                for n in range(1 + _STREAM_RETRY_LIMIT)
            ),
        )
        executor = RecordingToolExecutor(
            ToolExecutionResult("README content"),
            definitions=(READ_FILE,),
        )

        with self.assertRaises(ModelStreamFailure) as raised:
            self._run(client, executor)

        self.assertEqual("openai.missing_done", raised.exception.code)
        self.assertTrue(raised.exception.retryable)
        # 工具轮 + 1 次初始尝试 + 固定上限次重试，之后不再发请求。
        self.assertEqual(2 + _STREAM_RETRY_LIMIT, len(client.requests))
        self.assertEqual(
            ["read_file"], [call.name for call, _ in executor.calls],
        )

    def test_non_retryable_stream_failure_is_not_retried(self):
        """验收 3：不可重试的流错误原样失败，不重发模型请求。"""
        client = ScriptedClient(
            _truncated_script(
                "正文",
                "provider-error",
                code="openai.provider_error",
                retryable=False,
                kind=StreamFailureKind.PROVIDER_ERROR,
            ),
            _final_script("不应到达", "response-never"),
        )
        executor = RecordingToolExecutor(definitions=(READ_FILE,))

        with self.assertRaises(ModelStreamFailure) as raised:
            self._run(client, executor)

        self.assertEqual("openai.provider_error", raised.exception.code)
        self.assertFalse(raised.exception.retryable)
        self.assertEqual(1, len(client.requests))
        self.assertEqual([], executor.calls)

    def test_consumed_response_is_never_retried(self):
        """响应里已有 ItemCompleted 即视为已消费：即使 retryable 也不重试。"""
        client = ScriptedClient(
            _truncated_script("已完成一段", "consumed-1", completed=True),
            _final_script("不应到达", "response-never"),
        )
        executor = RecordingToolExecutor(definitions=(READ_FILE,))

        with self.assertRaises(ModelStreamFailure) as raised:
            self._run(client, executor)

        self.assertEqual("openai.missing_done", raised.exception.code)
        self.assertEqual(1, len(client.requests))
        self.assertEqual([], executor.calls)

    def test_cancelled_stream_failure_is_not_retried(self):
        client = ScriptedClient(
            _truncated_script(
                "正文",
                "cancelled-1",
                code="provider_cancelled",
                retryable=False,
                kind=StreamFailureKind.CANCELLED,
            ),
            _final_script("不应到达", "response-never"),
        )

        with self.assertRaises(ModelStreamFailure) as raised:
            self._run(client, None)

        self.assertIs(StreamFailureKind.CANCELLED, raised.exception.kind)
        self.assertEqual(1, len(client.requests))

    def test_invalid_backoff_seconds_is_rejected(self):
        with self.assertRaises(ValueError):
            AgentLoop(
                ScriptedClient(),
                stream_retry_backoff_seconds=-0.5,
            )
        with self.assertRaises(ValueError):
            AgentLoop(
                ScriptedClient(),
                stream_retry_backoff_seconds=float("nan"),
            )

    def test_retry_backoff_honors_cancellation(self):
        """退避不是裸 sleep：期间取消立即上抛，不再发起下一次模型请求。"""
        client = ScriptedClient(
            _truncated_script("半截", "truncated-1"),
            _final_script("不应到达", "response-never"),
        )
        cancellation = CancellationToken()
        timer = threading.Timer(0.05, cancellation.cancel)
        timer.start()
        # 默认 0.5s 退避按固定粒度轮询取消；取消在 ~0.05s 生效，重试不发生。
        loop = AgentLoop(client)
        try:
            with self.assertRaises(AgentLoopCancelled):
                loop.run(
                    run_id=uuid4(),
                    input_items=(UserMessage("input-1", "取消测试"),),
                    provider="test-provider",
                    model="test-model",
                    cancellation=cancellation,
                )
        finally:
            timer.join()
        self.assertEqual(1, len(client.requests))

    def test_retry_backoff_honors_ownership(self):
        """退避期间 ownership 变更立即上抛，不再发起下一次模型请求。"""
        client = ScriptedClient(
            _truncated_script("半截", "truncated-1"),
            _final_script("不应到达", "response-never"),
        )
        lost = threading.Event()
        timer = threading.Timer(0.05, lost.set)
        timer.start()

        def ownership_lost() -> None:
            if lost.is_set():
                raise AgentLoopError("ownership_lost")

        loop = AgentLoop(client)
        try:
            with self.assertRaises(AgentLoopError) as raised:
                loop.run(
                    run_id=uuid4(),
                    input_items=(UserMessage("input-1", "所有权测试"),),
                    provider="test-provider",
                    model="test-model",
                    ownership_guard=ownership_lost,
                )
        finally:
            timer.join()
        self.assertEqual("ownership_lost", raised.exception.code)
        self.assertEqual(1, len(client.requests))


class AdapterRetryableFlagTest(unittest.TestCase):
    """适配器层：缺结束标记时 retryable 分类不丢，上层才能按 retryable 重试。"""

    def test_missing_done_with_content_publishes_retryable_typed_failure(self):
        """有内容的流在 [DONE] 前被截断 → typed StreamFailed(retryable=True)。"""
        body = _sse(
            _chunk(
                choices=[
                    {"index": 0, "delta": {"content": "部分"}, "finish_reason": None}
                ]
            ),
            done=False,
        )
        recorder = _RecordingUrlOpen(_FakeResponse(body))
        client = OpenAICompatibleChatClient(
            "https://api.example.test/v1",
            provider="test_provider",
            urlopen=recorder,
        )

        events = list(client.stream(_request()))

        self.assertEqual(1, recorder.calls)
        self.assertIsInstance(events[-1], StreamFailed)
        self.assertEqual("openai.missing_done", events[-1].stable_code)
        self.assertIs(True, events[-1].retryable)

    def test_missing_done_without_content_keeps_retryable_flag(self):
        """响应体一开始就被截断（零内容）→ 稳定码 retryable 不丢（#76）。"""
        recorder = _RecordingUrlOpen(_FakeResponse(b""))
        client = OpenAICompatibleChatClient(
            "https://api.example.test/v1",
            provider="test_provider",
            urlopen=recorder,
        )

        with self.assertRaises(OpenAICompatibleClientError) as raised:
            list(client.stream(_request()))

        self.assertEqual("openai.missing_done", raised.exception.code)
        self.assertIs(True, raised.exception.retryable)
        self.assertEqual(1, recorder.calls)


class FinalReplyMarkerTest(unittest.TestCase):
    """Worker 层：模型请求阶段失败且主体已持久化 → final_reply_failed 标记。"""

    def setUp(self) -> None:
        from tests.test_turn_worker import _final_script, _tool_script

        self._tool_script = _tool_script
        self._final_script = _final_script
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.store = SqliteEventStore(Path(temporary.name) / "issue76.sqlite3")
        self.runtime = ThreadRuntime(self.store, actor="issue76")
        self.checkpoints = CheckpointStore(self.store)

    def _queued(self, text: str = "investigate the failing test"):
        thread = self.runtime.create_thread("D:/work/repository")
        return self.runtime.create_turn(
            thread.thread_id,
            text,
            expected_thread_version=thread.version,
        )

    def _worker(self, client, *, with_tools: bool):
        if with_tools:
            raw = RecordingToolExecutor(
                ToolExecutionResult("README content"),
                definitions=(READ_FILE,),
            )
            executor = LedgerExecutor(
                raw,
                ToolLedgerStore(self.store),
                {"read_file": READ_ONLY_PROFILE},
            )
        else:
            raw = RecordingToolExecutor(definitions=())
            executor = raw
        loop = AgentLoop(
            client,
            tool_executor=executor if with_tools else None,
            stream_retry_backoff_seconds=0,
        )
        worker = TurnWorker(
            self.runtime,
            loop,
            provider="test-provider",
            model="test-model",
            checkpoint_store=self.checkpoints,
            owner_id="issue76-worker",
            lease_seconds=10,
        )
        return worker, raw

    def _tool_facts(self, turn_id: UUID) -> int:
        events = self.store.read_stream(
            StreamId("run-execution", turn_id), after_version=-1, limit=500,
        )
        return len(
            [e for e in events if e.event_type == "tool.result-recorded.v1"]
        )

    def test_stream_failure_after_durable_tools_marks_final_reply_failed(self):
        """重试耗尽后按现状失败；工具动作只落一次，标记为回复未生成。"""
        queued = self._queued()
        client = ScriptedClient(
            self._tool_script("response-tool"),
            *(
                _truncated_script(f"半截{n}", f"truncated-{n}")
                for n in range(1 + _STREAM_RETRY_LIMIT)
            ),
        )
        worker, raw = self._worker(client, with_tools=True)

        result = worker.execute(queued.turn_id, queued.version)

        self.assertEqual(TurnStatus.FAILED, result.turn.status)
        self.assertEqual("d2:openai.missing_done", result.turn.error)
        self.assertIs(True, result.final_reply_failed)
        self.assertEqual(1, len(raw.calls))
        self.assertEqual(1, self._tool_facts(queued.turn_id))

    def test_loop_discipline_failure_after_tools_keeps_plain_marker(self):
        """Loop 纪律失败（空 final）不是「回复生成失败」：标记保持 False。"""
        queued = self._queued()
        client = ScriptedClient(
            self._tool_script("response-tool"),
            self._final_script("   ", "empty-final"),
        )
        worker, raw = self._worker(client, with_tools=True)

        result = worker.execute(queued.turn_id, queued.version)

        self.assertEqual(TurnStatus.FAILED, result.turn.status)
        self.assertEqual("d2:empty_final_answer", result.turn.error)
        self.assertIs(False, result.final_reply_failed)
        self.assertEqual(1, len(raw.calls))

    def test_model_failure_without_tools_keeps_plain_marker(self):
        """第一轮模型请求就失败（无工具动作）：普通执行失败，不是回复失败。"""
        queued = self._queued()
        client = ScriptedClient(
            *(
                _truncated_script(f"半截{n}", f"truncated-{n}")
                for n in range(1 + _STREAM_RETRY_LIMIT)
            ),
        )
        worker, raw = self._worker(client, with_tools=False)

        result = worker.execute(queued.turn_id, queued.version)

        self.assertEqual(TurnStatus.FAILED, result.turn.status)
        self.assertEqual("d2:openai.missing_done", result.turn.error)
        self.assertIs(False, result.final_reply_failed)
        self.assertEqual([], raw.calls)


# ---------------------------------------------------------------------------
# 应用层（AppRuntime + 真 CLI REPL）：稳定状态码与 /resume 文案
# ---------------------------------------------------------------------------


class _RecoveringFinalReplyModel:
    """round1 读文件；round2 缺结束标记；round3（重试）正常 final。"""

    def __init__(self) -> None:
        self.round = 0

    def stream(self, request: ModelRequest) -> Iterable[ModelStreamEvent]:
        self.round += 1
        if self.round == 1:
            from tests.test_runtime_assembly import _call, _stream

            return _stream(
                request,
                _call(
                    "read_file",
                    {"path": "app.py", "start_line": 1, "max_lines": 50},
                    "read",
                ),
                FinishReason.TOOL_CALLS,
                "r1",
            )
        if self.round == 2:
            return _truncated_stream(request, "半截", "truncated-1")
        from tests.test_runtime_assembly import _stream

        return _stream(
            request,
            AssistantTextItem(0, "item-final", "读取完成"),
            FinishReason.STOP,
            "r-final",
        )


class _ZeroContentOnceModel:
    """round1 读文件；round2 适配器在 identity 建立前抛 retryable missing_done
    （零内容即被截断的流没有 typed terminal，以普通适配器错误冒出）；round3 正常。"""

    def __init__(self) -> None:
        self.round = 0

    def stream(self, request: ModelRequest) -> Iterable[ModelStreamEvent]:
        self.round += 1
        if self.round == 1:
            from tests.test_runtime_assembly import _call, _stream

            return _stream(
                request,
                _call(
                    "read_file",
                    {"path": "app.py", "start_line": 1, "max_lines": 50},
                    "read",
                ),
                FinishReason.TOOL_CALLS,
                "r1",
            )
        if self.round == 2:
            raise OpenAICompatibleClientError(
                "openai.missing_done", retryable=True,
            )
        from tests.test_runtime_assembly import _stream

        return _stream(
            request,
            AssistantTextItem(0, "item-final", "读取完成"),
            FinishReason.STOP,
            "r-final",
        )


class _AlwaysTruncatedModel:
    """round1 读文件；之后的每一轮模型流都在 EOF 处缺结束标记。"""

    def __init__(self) -> None:
        self.round = 0

    def stream(self, request: ModelRequest) -> Iterable[ModelStreamEvent]:
        self.round += 1
        if self.round == 1:
            from tests.test_runtime_assembly import _call, _stream

            return _stream(
                request,
                _call(
                    "read_file",
                    {"path": "app.py", "start_line": 1, "max_lines": 50},
                    "read",
                ),
                FinishReason.TOOL_CALLS,
                "r1",
            )
        return _truncated_stream(request, f"半截{self.round}", f"truncated-{self.round}")


class _NonRetryableModel:
    """第一轮就命中不可重试的流错误：普通执行失败的对照。"""

    def __init__(self) -> None:
        self.round = 0

    def stream(self, request: ModelRequest) -> Iterable[ModelStreamEvent]:
        self.round += 1
        from tests.test_runtime_assembly import _header

        return (
            TurnStarted(_header(request, "provider-error", 0), request.model),
            StreamFailed(
                _header(request, "provider-error", 1),
                StreamFailureKind.PROVIDER_ERROR,
                "openai.provider_error",
                False,
            ),
        )


def _truncated_stream(
    request: ModelRequest, text: str, response_id: str,
) -> tuple[ModelStreamEvent, ...]:
    from tests.test_runtime_assembly import _header

    return (
        TurnStarted(_header(request, response_id, 0), request.model),
        ItemStarted(
            _header(request, response_id, 1),
            0,
            f"item-{response_id}",
            OutputKind.ASSISTANT_TEXT,
        ),
        ContentDelta(
            _header(request, response_id, 2),
            0,
            f"item-{response_id}",
            ContentKind.ASSISTANT_TEXT,
            text,
        ),
        StreamFailed(
            _header(request, response_id, 3),
            StreamFailureKind.STREAM_INTERRUPTED,
            "openai.missing_done",
            True,
        ),
    )


def _execution_facts(app, turn_id: UUID):
    return app.assembled.store.read_stream(
        StreamId("run-execution", turn_id), after_version=-1, limit=500,
    )


class AppStreamRetryOutcomeTest(unittest.TestCase):
    """应用层验收：自动恢复完成；重试耗尽 → turn_final_reply_failed。"""

    def _app(self, model):
        from seccode.runtime.app import AppRuntime
        from tests.test_wp_d_projection import _assembly_config, _fixture_repo

        self._tmp = TemporaryDirectory(prefix="seccode-issue76-")
        self.addCleanup(self._tmp.cleanup)
        base = Path(self._tmp.name)
        root = _fixture_repo(base)
        app = AppRuntime(_assembly_config(base, root), model_client=model)
        self.addCleanup(app.close)
        return app

    def _tool_result_count(self, app, turn_id: UUID) -> int:
        return len(
            [
                event
                for event in _execution_facts(app, turn_id)
                if event.event_type == "tool.result-recorded.v1"
            ]
        )

    def test_interrupted_final_reply_recovers_and_tool_runs_once(self):
        """验收 1（端到端）：第一次缺结束标记、第二次正常 → 回合自动完成。"""
        model = _RecoveringFinalReplyModel()
        app = self._app(model)

        outcome = app.chat("read app.py and report")

        self.assertTrue(outcome.ok, outcome.payload)
        self.assertEqual("completed", outcome.payload["status"])
        turn_id = UUID(outcome.payload["turn_id"])
        # 工具调用只执行了一次：durable 结果恰好一条。
        self.assertEqual(1, self._tool_result_count(app, turn_id))
        # 模型轮次：工具轮 + 最终回复轮（重试不占新轮次）。
        model_turns = [
            event
            for event in _execution_facts(app, turn_id)
            if event.event_type == "model.turn-completed.v1"
        ]
        self.assertEqual(2, len(model_turns))
        self.assertEqual(3, model.round)
        # 每次重试都有可见的 trace 记录。
        cursor = 0
        retry_records = 0
        while True:
            page = app.assembled.store.read_all(after_position=cursor, limit=500)
            if not page:
                break
            for event in page:
                if event.event_type == "trace.model.v1" and (
                    event.payload.get("kind") == "round_retry"
                ):
                    retry_records += 1
            cursor = page[-1].global_position
        self.assertGreaterEqual(retry_records, 1)

    def test_adapter_error_before_identity_recovers_and_tool_runs_once(self):
        """审查返工（端到端）：identity 前抛 retryable missing_done 一次、
        然后正常 → 回合完成，工具只执行一次。原实现把这条普通适配器错误
        直接上抛，整回合失败且一次都不重试。"""
        model = _ZeroContentOnceModel()
        app = self._app(model)

        outcome = app.chat("read app.py and report")

        self.assertTrue(outcome.ok, outcome.payload)
        self.assertEqual("completed", outcome.payload["status"])
        turn_id = UUID(outcome.payload["turn_id"])
        # 工具调用只执行了一次：durable 结果恰好一条。
        self.assertEqual(1, self._tool_result_count(app, turn_id))
        # 模型轮次：工具轮 + 最终回复轮（重试不占新轮次）。
        model_turns = [
            event
            for event in _execution_facts(app, turn_id)
            if event.event_type == "model.turn-completed.v1"
        ]
        self.assertEqual(2, len(model_turns))
        # 工具轮 + 失败的那次 + 重试成功的那次。
        self.assertEqual(3, model.round)

    def test_persistent_missing_done_reports_final_reply_failed_code(self):
        """验收 2（应用层）：连续缺结束标记 → 稳定码 + 动作不重复。"""
        model = _AlwaysTruncatedModel()
        app = self._app(model)

        outcome = app.chat("read app.py and report")

        self.assertFalse(outcome.ok)
        self.assertEqual("turn_final_reply_failed", outcome.code)
        self.assertEqual("failed", outcome.payload["status"])
        self.assertEqual("d2:openai.missing_done", outcome.payload["error"])
        turn_id = UUID(outcome.payload["turn_id"])
        # 重试只重发模型请求：工具动作仍然只有一次。
        self.assertEqual(1, self._tool_result_count(app, turn_id))
        # 固定次数：工具轮之后 1 次初始尝试 + 上限次重试。
        self.assertEqual(2 + _STREAM_RETRY_LIMIT, model.round)

    def test_non_retryable_failure_without_tools_keeps_turn_failed(self):
        """对照：不涉及「主体已完成、回复未生成」的失败仍上报 turn_failed。"""
        app = self._app(_NonRetryableModel())

        outcome = app.chat("just answer")

        self.assertFalse(outcome.ok)
        self.assertEqual("turn_failed", outcome.code)
        self.assertEqual("d2:openai.provider_error", outcome.payload["error"])


class InteractiveCliWordingTest(unittest.TestCase):
    """CLI 文案与稳定状态码一致：回复失败提示 /resume；普通失败不提示。"""

    def _run_repl(self, model, commands):
        from seccode.runtime.app import AppRuntime
        from seccode.runtime.cli import _ThinkingDisplay, _interactive_main
        from tests.test_wp_d_projection import _assembly_config, _fixture_repo

        tmp = TemporaryDirectory(prefix="seccode-issue76-cli-")
        self.addCleanup(tmp.cleanup)
        base = Path(tmp.name)
        root = _fixture_repo(base)
        app = AppRuntime(_assembly_config(base, root), model_client=model)
        self.addCleanup(app.close)

        def reply(prompt=""):
            return commands.pop(0)

        output = StringIO()
        with patch("builtins.input", side_effect=reply), redirect_stdout(output):
            _interactive_main(app, thinking=_ThinkingDisplay())
        return output.getvalue()

    def test_final_reply_failure_shows_distinct_code_and_resume_hint(self):
        """现象复现：稳定码 + 收尾摘要 + /resume 提示；工具只打印一次。"""
        text = self._run_repl(
            _AlwaysTruncatedModel(),
            ["read app.py and report", "/exit"],
        )
        self.assertIn(
            "agent> [turn_final_reply_failed] d2:openai.missing_done", text,
        )
        self.assertIn("[turn failed: turn_final_reply_failed]", text)
        self.assertIn("【回合主体已完成，最终回复生成失败】", text)
        self.assertIn("输入 /resume 可重试生成回复", text)
        self.assertEqual(1, text.count("→ read_file"))

    def test_plain_failure_keeps_turn_failed_without_resume_hint(self):
        text = self._run_repl(
            _NonRetryableModel(),
            ["just answer", "/exit"],
        )
        self.assertIn("agent> [turn_failed] d2:openai.provider_error", text)
        self.assertIn("[turn failed: turn_failed]", text)
        self.assertNotIn("turn_final_reply_failed", text)
        self.assertNotIn("【回合主体已完成，最终回复生成失败】", text)
        self.assertNotIn("输入 /resume 可重试生成回复", text)


if __name__ == "__main__":
    unittest.main()
