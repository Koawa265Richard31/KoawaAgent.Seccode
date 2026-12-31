"""#73 工作区快照清理:捕获排除快照根、引用同流登记、终态与重启回收、关闭拒绝。

覆盖:
- 捕获排除快照根目录:``config.db`` 落在仓库目录内时,后续捕获不再把已有
  快照复制进新快照(Git 目录与非 Git 目录两条列举路径都验)。
- ``close()`` 之后存储对所有读写一律拒绝,磁盘上的快照与元数据原样保留。
- 派单在 spawn 之前把引用登记进属主会话的快照流(与回收同一条流的精确
  版本写入):登记过且引用者未终态的快照回收被拒;回收赢下竞争后,迟到的
  登记得到明确的已回收错误,不产生半个派单。
- 引用某份快照的子 Agent 全部进入终态后,落定回调把它回收;进程重启后的
  首次派单回收该会话不再被引用的活跃快照;仍被引用的绝不回收。
"""

from __future__ import annotations

import shutil
import subprocess
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from uuid import UUID, uuid4

from seccode.agents.control import AgentBudgetLimits, AgentControlPlane
from seccode.agents.graph import AgentError
from seccode.control.runtime import ThreadRuntime
from seccode.control.sqlite_store import SqliteEventStore
from seccode.runtime.config import PolicyConfig
from seccode.runtime.delegation import MODE_PATCH, ThreadDelegationRuntime
from seccode.runtime.workspace_snapshots import WorkspaceSnapshotStore

# 事件名在测试里持有,不从实现导入:没有修复时这些断言照样跑得到行为,
# 证伪才成立。
_CAPTURED_EVENT = "workspace.snapshot.captured.v1"
_RECLAIMED_EVENT = "workspace.snapshot.reclaimed.v1"
_REFERENCED_EVENT = "workspace.snapshot.referenced.v1"


def _tree_files(root: Path) -> set[str]:
    return {
        path.relative_to(root).as_posix()
        for path in sorted(root.rglob("*")) if path.is_file()
    }


class _RecordingEventStore:
    """包一层事件库,记下每次 append_batch 的期望流版本与事件类型。"""

    def __init__(self, inner) -> None:
        self.inner = inner
        self.writes: list[tuple] = []

    def __getattr__(self, name):
        return getattr(self.inner, name)

    def append_batch(self, writes, **kwargs):
        for write in writes:
            self.writes.append((
                write.stream_id,
                write.expected_version,
                [event.event_type for event in write.events],
            ))
        return self.inner.append_batch(writes, **kwargs)


class _InterceptingEventStore:
    """在某个事件类型的 append 落库之前插入一次外部写入,模拟并发竞争。

    只武装一次:注入自己触发的后续 append 原样放行,不递归。
    """

    def __init__(self, inner, trigger_event_type: str, injection) -> None:
        self._inner = inner
        self._trigger = trigger_event_type
        self._injection = injection
        self._armed = True

    def __getattr__(self, name):
        return getattr(self._inner, name)

    def append_batch(self, writes, **kwargs):
        if self._armed:
            for write in writes:
                if any(
                    event.event_type == self._trigger for event in write.events
                ):
                    self._armed = False
                    self._injection()
                    break
        return self._inner.append_batch(writes, **kwargs)


class CaptureExcludesSnapshotRootTest(unittest.TestCase):
    """快照根目录落在被捕获目录内时,捕获必须排除它自己。"""

    def setUp(self) -> None:
        temporary = tempfile.TemporaryDirectory(prefix="seccode-snap-exclude-")
        self.addCleanup(temporary.cleanup)
        self.base = Path(temporary.name)

    def _git(self, cwd: Path, *args: str) -> None:
        executable = shutil.which("git")
        if executable is None:
            raise unittest.SkipTest("git is not installed")
        subprocess.run(
            [executable, "-C", str(cwd), *args],
            check=True,
            stdin=subprocess.DEVNULL,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
        )

    def test_a_git_capture_does_not_swallow_the_snapshot_directory(self) -> None:
        # config.db 与快照根都在仓库目录内:下一次捕获不能把已有快照复制进
        # 新快照,否则内容逐次膨胀,别的会话的快照还进了子回合副本。
        repo = self.base / "repo"
        repo.mkdir()
        self._git(repo, "init", "-q", "-b", "main")
        self._git(repo, "config", "user.email", "cleanup@example.invalid")
        self._git(repo, "config", "user.name", "Cleanup")
        (repo / "src.txt").write_bytes(b"one\n")
        self._git(repo, "add", "--all")
        self._git(repo, "commit", "-qm", "A")
        store = WorkspaceSnapshotStore(
            repo / "workspace-snapshots",
            event_store=SqliteEventStore(repo / "state.sqlite3"),
        )
        self.addCleanup(store.close)

        first = store.capture(repo, owner="session-a")
        self.assertTrue((store.root / first.snapshot_id).is_dir())
        second = store.capture(repo, owner="session-a")

        self.assertFalse(
            (store.root / second.snapshot_id / "workspace-snapshots").exists(),
        )
        workspace = store.open(second.snapshot_id, owner="session-a")
        self.addCleanup(workspace.close)
        self.assertFalse(
            [name for name in workspace.manifest
             if name.startswith("workspace-snapshots")],
        )
        self.assertIn("src.txt", workspace.manifest)

    def test_a_plain_directory_capture_does_not_swallow_the_snapshot_directory(self) -> None:
        source = self.base / "source"
        (source / "b").mkdir(parents=True)
        (source / "a.txt").write_bytes(b"one\n")
        (source / "b" / "c.txt").write_bytes(b"two\n")
        store = WorkspaceSnapshotStore(
            source / "workspace-snapshots",
            event_store=SqliteEventStore(self.base / "events.sqlite3"),
        )
        self.addCleanup(store.close)

        store.capture(source, owner="session-a")
        second = store.capture(source, owner="session-a")

        self.assertEqual(
            {"a.txt", "b/c.txt"},
            _tree_files(store.root / second.snapshot_id),
        )


class ClosedStoreRejectsEverythingTest(unittest.TestCase):
    """close() 之后 open/require/reclaim/acquire 一律拒绝,磁盘原样保留。"""

    def setUp(self) -> None:
        temporary = tempfile.TemporaryDirectory(prefix="seccode-snap-closed-")
        self.addCleanup(temporary.cleanup)
        self.base = Path(temporary.name)
        self.source = self.base / "source"
        self.source.mkdir()
        (self.source / "a.txt").write_bytes(b"one\n")
        self.store = WorkspaceSnapshotStore(
            self.base / "snapshots",
            event_store=SqliteEventStore(self.base / "events.sqlite3"),
        )
        self.addCleanup(self.store.close)
        self.record = self.store.capture(self.source, owner="session-a")

    def test_every_read_and_write_is_refused_after_close(self) -> None:
        record = self.record
        self.store.close()
        owner = "session-a"
        cases = {
            "capture": lambda: self.store.capture(self.source, owner=owner),
            "require": lambda: self.store.require(record.snapshot_id, owner=owner),
            "open": lambda: self.store.open(record.snapshot_id, owner=owner),
            "reclaim": lambda: self.store.reclaim(record.snapshot_id, owner=owner),
            "acquire": lambda: self.store.acquire(
                record.snapshot_id, owner=owner, agent_id=str(uuid4()),
            ),
            "reclaim_idle": lambda: self.store.reclaim_idle(owner),
            "reclaim_if_idle": lambda: self.store.reclaim_if_idle(
                record.snapshot_id, owner=owner,
            ),
        }
        for name, refused in cases.items():
            with self.subTest(call=name):
                with self.assertRaises(AgentError) as failure:
                    refused()
                self.assertEqual(
                    "delegation_start_unavailable", failure.exception.code,
                )
        # close 不删除:磁盘上的快照与身份元数据供重启后重新加载。
        self.assertTrue(
            (self.store.root / record.snapshot_id).is_dir(),
        )
        self.assertTrue(
            (self.store.root / f"{record.snapshot_id}.json").exists(),
        )


class ReferenceRegistrationTest(unittest.TestCase):
    """派单引用登记是快照流上的类型化事件,登记过的引用挡住回收。"""

    def setUp(self) -> None:
        temporary = tempfile.TemporaryDirectory(prefix="seccode-snap-acquire-")
        self.addCleanup(temporary.cleanup)
        self.base = Path(temporary.name)
        self.source = self.base / "source"
        self.source.mkdir()
        (self.source / "a.txt").write_bytes(b"one\n")
        self.events = SqliteEventStore(self.base / "events.sqlite3")

    def _store(self, name: str, *, event_store=None) -> WorkspaceSnapshotStore:
        store = WorkspaceSnapshotStore(
            self.base / name,
            event_store=event_store or self.events,
        )
        self.addCleanup(store.close)
        return store

    def test_an_acquired_reference_blocks_reclaim_before_the_child_exists(self) -> None:
        # 引用登记先于 spawn:登记时子 Agent 还没有记录,按失败闭合处理,
        # 宁可不回收——绝不能删一个刚派单还没起身的快照。
        store = self._store("acquire")
        record = store.capture(self.source, owner="session-a")
        store.acquire(
            record.snapshot_id, owner="session-a", agent_id=str(uuid4()),
        )

        with self.assertRaises(AgentError) as failure:
            store.reclaim(record.snapshot_id, owner="session-a")
        self.assertEqual("delegation_start_snapshot_in_use", failure.exception.code)
        self.assertTrue((store.root / record.snapshot_id).is_dir())
        self.assertEqual(
            "active",
            store.require(record.snapshot_id, owner="session-a").state,
        )

    def test_a_reference_cannot_be_registered_on_a_reclaimed_snapshot(self) -> None:
        store = self._store("late")
        record = store.capture(self.source, owner="session-a")
        store.reclaim(record.snapshot_id, owner="session-a")

        with self.assertRaises(AgentError) as failure:
            store.acquire(
                record.snapshot_id, owner="session-a", agent_id=str(uuid4()),
            )
        self.assertEqual(
            "delegation_start_snapshot_reclaimed", failure.exception.code,
        )
        self.assertNotIn(
            _REFERENCED_EVENT,
            [event.event_type for event in self.events.read_all(
                after_position=0, limit=10_000,
            )],
        )

    def test_acquire_is_a_typed_event_with_exact_expected_version(self) -> None:
        recorder = _RecordingEventStore(self.events)
        store = self._store("typed", event_store=recorder)
        record = store.capture(self.source, owner="session-a")
        agent_id = str(uuid4())
        store.acquire(
            record.snapshot_id, owner="session-a", agent_id=agent_id,
        )

        self.assertEqual(
            [(-1, [_CAPTURED_EVENT]), (0, [_REFERENCED_EVENT])],
            [(expected, types) for _stream, expected, types in recorder.writes],
        )
        written = [
            event for event in self.events.read_all(after_position=0, limit=10_000)
            if event.event_type == _REFERENCED_EVENT
        ]
        self.assertEqual(1, len(written))
        payload = written[0].payload
        self.assertEqual(record.snapshot_id, payload["snapshot_id"])
        self.assertEqual("session-a", payload["owner"])
        self.assertEqual(agent_id, payload["agent_id"])
        UUID(payload["agent_id"])  # 引用者是可解析的 agent id。

    def test_reclaim_idle_reclaims_only_unreferenced_active_snapshots(self) -> None:
        store = self._store("idle")
        kept = store.capture(self.source, owner="session-a")
        dropped = store.capture(self.source, owner="session-a")
        # 无记录的引用按失败闭合:kept 留下,dropped 没有引用者,回收。
        store.acquire(kept.snapshot_id, owner="session-a", agent_id=str(uuid4()))

        self.assertEqual(
            (dropped.snapshot_id,), store.reclaim_idle("session-a"),
        )
        self.assertTrue((store.root / kept.snapshot_id).is_dir())
        self.assertEqual(
            "active", store.require(kept.snapshot_id, owner="session-a").state,
        )
        with self.assertRaises(AgentError) as failure:
            store.require(dropped.snapshot_id, owner="session-a")
        self.assertEqual(
            "delegation_start_snapshot_reclaimed", failure.exception.code,
        )


class ReclaimReferenceRaceTest(unittest.TestCase):
    """回收与引用登记在同一流上做精确版本写入:竞争只会有一个赢家。"""

    def setUp(self) -> None:
        temporary = tempfile.TemporaryDirectory(prefix="seccode-snap-race-")
        self.addCleanup(temporary.cleanup)
        self.base = Path(temporary.name)
        self.source = self.base / "source"
        self.source.mkdir()
        (self.source / "a.txt").write_bytes(b"one\n")
        self.events = SqliteEventStore(self.base / "events.sqlite3")

    def _all_types(self) -> list[str]:
        return [
            event.event_type
            for event in self.events.read_all(after_position=0, limit=10_000)
        ]

    def test_a_reference_landing_mid_reclaim_blocks_the_reclaim(self) -> None:
        store = WorkspaceSnapshotStore(
            self.base / "race", event_store=self.events,
        )
        self.addCleanup(store.close)
        record = store.capture(self.source, owner="session-a")
        rival = WorkspaceSnapshotStore(
            self.base / "race", event_store=self.events,
        )
        self.addCleanup(rival.close)
        intercepting = _InterceptingEventStore(
            self.events,
            _RECLAIMED_EVENT,
            lambda: rival.acquire(
                record.snapshot_id, owner="session-a", agent_id=str(uuid4()),
            ),
        )
        racer = WorkspaceSnapshotStore(
            self.base / "race", event_store=intercepting,
        )
        self.addCleanup(racer.close)

        # 回收读到"无引用"之后、事件落库之前,并发派单把引用登记了进去:
        # 回收的精确版本写入必然冲突,重读后按仍被引用拒绝,目录原样保留。
        with self.assertRaises(AgentError) as failure:
            racer.reclaim(record.snapshot_id, owner="session-a")
        self.assertEqual("delegation_start_snapshot_in_use", failure.exception.code)
        self.assertEqual(
            [_CAPTURED_EVENT, _REFERENCED_EVENT], self._all_types(),
        )
        self.assertTrue((store.root / record.snapshot_id).is_dir())
        self.assertEqual(
            "active",
            store.require(record.snapshot_id, owner="session-a").state,
        )

    def test_a_reclaim_that_wins_the_race_refuses_the_late_reference(self) -> None:
        store = WorkspaceSnapshotStore(
            self.base / "race", event_store=self.events,
        )
        self.addCleanup(store.close)
        record = store.capture(self.source, owner="session-a")
        rival = WorkspaceSnapshotStore(
            self.base / "race", event_store=self.events,
        )
        self.addCleanup(rival.close)
        intercepting = _InterceptingEventStore(
            self.events,
            _REFERENCED_EVENT,
            lambda: rival.reclaim(record.snapshot_id, owner="session-a"),
        )
        racer = WorkspaceSnapshotStore(
            self.base / "race", event_store=intercepting,
        )
        self.addCleanup(racer.close)

        # 引用登记读到"active"之后、事件落库之前,并发回收抢先落库:
        # 登记的精确版本写入冲突,重读得到已回收,派单被拒且不产生半份派单。
        with self.assertRaises(AgentError) as failure:
            racer.acquire(
                record.snapshot_id, owner="session-a", agent_id=str(uuid4()),
            )
        self.assertEqual(
            "delegation_start_snapshot_reclaimed", failure.exception.code,
        )
        self.assertEqual(
            [_CAPTURED_EVENT, _RECLAIMED_EVENT], self._all_types(),
        )
        self.assertFalse((store.root / record.snapshot_id).exists())


def _stub_executor():
    class _Executor:
        last_final_text = "stub-done"

        def execute(self, request):
            from seccode.agents.scheduler import ChildTurnOutcome

            return ChildTurnOutcome(status="completed", result="stub-done")

    return _Executor()


class SettleAndRestartReclaimTest(unittest.TestCase):
    """子 Agent 落定后回收它的快照;重启后首次派单回收无人引用的快照。"""

    def setUp(self) -> None:
        temporary = tempfile.TemporaryDirectory(prefix="seccode-snap-settle-")
        self.addCleanup(temporary.cleanup)
        self.base = Path(temporary.name)
        self.repo = self.base / "repo"
        self.repo.mkdir()
        (self.repo / "src.txt").write_bytes(b"one\n")
        self.snapshots = self.base / "workspace-snapshots"
        self.events = SqliteEventStore(self.base / "state.sqlite3")
        self.control = AgentControlPlane(
            self.events,
            limits=AgentBudgetLimits(
                max_depth=4, max_total_agents=16, max_concurrent_children=8,
            ),
            owner_id="cleanup-73",
        )
        self.runtime = ThreadRuntime(
            self.events, actor="cleanup-test", owner_id="cleanup-73",
        )
        self.delegation = self._runtime_for(self.control, self.runtime)
        self.addCleanup(self.delegation.scheduler.close)
        self.addCleanup(self.delegation.close)
        self.thread = self.runtime.create_thread("repo")
        self.turn = self.runtime.create_turn(
            self.thread.thread_id, "delegate",
            expected_thread_version=self.thread.version,
        )

    def _runtime_for(self, control, runtime) -> ThreadDelegationRuntime:
        delegation = ThreadDelegationRuntime(
            control, runtime, client=object(),
            provider="cleanup", model="cleanup-model",
            turn_executor=_stub_executor(),
            snapshot_root=self.snapshots,
        )
        delegation.attach(SimpleNamespace(
            config=SimpleNamespace(repo=self.repo, policy=PolicyConfig()),
        ))
        return delegation

    def _owner_event_payloads(self, event_type: str) -> list[dict]:
        return [
            event.payload
            for event in self.events.read_all(after_position=0, limit=10_000)
            if event.event_type == event_type
        ]

    def test_a_settled_child_lets_its_snapshot_be_reclaimed(self) -> None:
        ref = self.delegation.capture_workspace_snapshot(turn_id=self.turn.turn_id)
        snapshot_id = ref[len("snapshot:"):]
        self.assertTrue((self.snapshots / snapshot_id).is_dir())

        outcome = self.delegation.run_delegation(
            turn_id=self.turn.turn_id, task="fix", mode=MODE_PATCH, start=ref,
        )
        self.assertEqual("completed", outcome["child_state"], outcome)

        # 引用它的子 Agent 终态落定后,快照不再留在磁盘上等会话目录删除。
        self.assertFalse((self.snapshots / snapshot_id).exists())
        with self.assertRaises(AgentError) as failure:
            self.delegation._snapshots.require(
                snapshot_id, owner=str(self.thread.thread_id),
            )
        self.assertEqual(
            "delegation_start_snapshot_reclaimed", failure.exception.code,
        )
        self.assertEqual(
            [snapshot_id],
            [payload["snapshot_id"]
             for payload in self._owner_event_payloads(_RECLAIMED_EVENT)],
        )
        self.assertEqual("settled", self._owner_event_payloads(_RECLAIMED_EVENT)[0]["reason"])

    def test_the_first_dispatch_after_a_restart_reclaims_idle_snapshots(self) -> None:
        first = self.delegation.capture_workspace_snapshot(
            turn_id=self.turn.turn_id,
        )
        second = self.delegation.capture_workspace_snapshot(
            turn_id=self.turn.turn_id,
        )
        snapshot_ids = [
            ref[len("snapshot:"):] for ref in (first, second)
        ]
        for snapshot_id in snapshot_ids:
            self.assertTrue((self.snapshots / snapshot_id).is_dir())
        self.delegation.close()

        restarted = self._runtime_for(self.control, self.runtime)
        self.addCleanup(restarted.scheduler.close)
        self.addCleanup(restarted.close)
        receipt = restarted.dispatch_delegation(
            turn_id=self.turn.turn_id, task="inspect",
        )
        self.assertIsNotNone(receipt)

        for snapshot_id in snapshot_ids:
            self.assertFalse((self.snapshots / snapshot_id).exists())
            with self.assertRaises(AgentError) as failure:
                restarted._snapshots.require(
                    snapshot_id, owner=str(self.thread.thread_id),
                )
            self.assertEqual(
                "delegation_start_snapshot_reclaimed", failure.exception.code,
            )
        self.assertEqual(
            sorted(snapshot_ids),
            sorted(payload["snapshot_id"]
                   for payload in self._owner_event_payloads(_RECLAIMED_EVENT)),
        )
        self.assertEqual(
            {"idle"},
            {payload["reason"]
             for payload in self._owner_event_payloads(_RECLAIMED_EVENT)},
        )


if __name__ == "__main__":
    unittest.main()
