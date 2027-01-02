"""#73 工作区快照清理:捕获排除快照根、引用同流登记与解除、恢复点回收、关闭拒绝。

覆盖:
- 捕获排除快照根目录:``config.db`` 落在仓库目录内时,后续捕获不再把已有
  快照复制进新快照(Git 目录与非 Git 目录两条列举路径都验)。
- ``close()`` 之后存储对所有读写一律拒绝,磁盘上的快照与元数据原样保留。
- 派单在 spawn 之前把引用登记进属主会话的快照流(与回收同一条流的精确
  版本写入):登记过且引用者未终态的快照回收被拒;回收赢下竞争后,迟到的
  登记得到明确的已回收错误,不产生半个派单。
- 幽灵引用可解除:引用登记之后进程崩溃(或 spawn 抛错),引用者不可能再
  出现,解除事件(``workspace.snapshot.reference-released.v1``,与登记同一条
  流、精确期望版本)在恢复点(reclaim_idle)或派单失败当下写入;本进程
  在途的 acquire→spawn 引用按失败闭合保留。解除后的快照回收不再被挡,
  会话照常捕获与派单。
- 回收范围:被引用过的快照在引用它的子 Agent 全部终态后回收(落定回调,
  恢复时的补查走同一条路);从未被引用过的快照只在本进程对该线程的首次
  恢复时回收(restart 后的首次恢复/派单/捕获都是首次恢复点),进程内的
  resume 与之后的派单不再回收它们——上一回合刚捕获、下一回合再引用的
  快照必须还活着。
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
from seccode.agents.graph import AgentError, ContextMode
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
_RELEASED_EVENT = "workspace.snapshot.reference-released.v1"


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


class _ContendingEventStore:
    """每次引用登记落库之前都抢先并发写一条,制造用不尽的版本竞争。

    注入走的是另一家 store 实例(裸事件库),不会递归;竞争者每轮都把流头
    推进,登记方的精确期望版本重试用尽。
    """

    def __init__(self, inner, rival, snapshot_id: str, owner: str) -> None:
        self._inner = inner
        self._rival = rival
        self._snapshot_id = snapshot_id
        self._owner = owner

    def __getattr__(self, name):
        return getattr(self._inner, name)

    def append_batch(self, writes, **kwargs):
        for write in writes:
            if any(
                event.event_type == _REFERENCED_EVENT for event in write.events
            ):
                self._rival.acquire(
                    self._snapshot_id, owner=self._owner, agent_id=str(uuid4()),
                )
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
    """派单引用登记是快照流上的类型化事件;登记可解除,幽灵引用不锁死快照。"""

    def setUp(self) -> None:
        temporary = tempfile.TemporaryDirectory(prefix="seccode-snap-acquire-")
        self.addCleanup(temporary.cleanup)
        self.base = Path(temporary.name)
        self.source = self.base / "source"
        self.source.mkdir()
        (self.source / "a.txt").write_bytes(b"one\n")
        self.events = SqliteEventStore(self.base / "events.sqlite3")
        # 一个真实存在、未终态的引用者(spawn 已落库的根 Agent),供
        # 「活引用」与「幽灵引用」对照。
        self.control = AgentControlPlane(
            self.events,
            limits=AgentBudgetLimits(
                max_depth=3, max_total_agents=16, max_concurrent_children=8,
            ),
        )
        self.root = self.control.spawn_agent(
            parent_agent_id=None,
            task_id="refs-root",
            principal_id="root",
            scopes=("workspace.read",),
            context_mode=ContextMode.FRESH,
        )

    def _store(self, name: str, *, event_store=None) -> WorkspaceSnapshotStore:
        store = WorkspaceSnapshotStore(
            self.base / name,
            event_store=event_store or self.events,
        )
        self.addCleanup(store.close)
        return store

    def _event_payloads(self, event_type: str) -> list[dict]:
        return [
            event.payload
            for event in self.events.read_all(after_position=0, limit=10_000)
            if event.event_type == event_type
        ]

    def test_an_acquired_reference_blocks_reclaim_before_the_child_exists(self) -> None:
        # 引用登记先于 spawn:在本进程的恢复点之前,登记时子 Agent 还没有
        # 记录的引用按失败闭合处理,宁可不回收——绝不能删一个刚派单还没
        # 起身的快照(恢复点解除幽灵引用,见下面的恢复点用例)。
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

    def test_the_recovery_pass_keeps_live_references_and_reclaims_ghosts(self) -> None:
        # 恢复点(reclaim_idle)的引用判定:真实存在且未终态的引用者挡住
        # 回收;本进程在途的登记(acquire 之后 spawn 还没来)按失败闭合保留,
        # 同一进程的恢复点不碰它;从未被引用的快照照常回收。重启之后,
        # 引用者不可能再出现的幽灵引用(登记之后进程崩溃,spawn 永远没落库)
        # 才由首次恢复解除,对应快照一并回收。
        store = self._store("idle")
        kept = store.capture(self.source, owner="session-a")
        ghost = store.capture(self.source, owner="session-a")
        dropped = store.capture(self.source, owner="session-a")
        store.acquire(
            kept.snapshot_id, owner="session-a", agent_id=str(self.root.agent_id),
        )
        store.acquire(
            ghost.snapshot_id, owner="session-a", agent_id=str(uuid4()),
        )

        self.assertEqual(
            (dropped.snapshot_id,), store.reclaim_idle("session-a"),
        )
        self.assertTrue((store.root / kept.snapshot_id).is_dir())
        self.assertTrue((store.root / ghost.snapshot_id).is_dir())
        store.close()

        reopened = WorkspaceSnapshotStore(
            self.base / "idle", event_store=self.events,
        )
        self.addCleanup(reopened.close)
        self.assertEqual(
            (ghost.snapshot_id,), reopened.reclaim_idle("session-a"),
        )
        self.assertTrue((reopened.root / kept.snapshot_id).is_dir())
        self.assertEqual(
            "active", reopened.require(kept.snapshot_id, owner="session-a").state,
        )
        with self.assertRaises(AgentError) as failure:
            reopened.require(ghost.snapshot_id, owner="session-a")
        self.assertEqual(
            "delegation_start_snapshot_reclaimed", failure.exception.code,
        )
        released = self._event_payloads(_RELEASED_EVENT)
        self.assertEqual(1, len(released))
        self.assertEqual(ghost.snapshot_id, released[0]["snapshot_id"])
        self.assertEqual("session-a", released[0]["owner"])
        UUID(released[0]["agent_id"])

    def test_a_ghost_reference_is_released_at_the_first_recovery_after_a_restart(self) -> None:
        # acquire 之后进程崩溃(spawn 永远没来):重开 store 后的首次恢复
        # 解除幽灵引用并回收快照;之后这个会话捕获照常可用。
        store = self._store("ghost")
        record = store.capture(self.source, owner="session-a")
        store.acquire(
            record.snapshot_id, owner="session-a", agent_id=str(uuid4()),
        )
        store.close()

        reopened = WorkspaceSnapshotStore(
            self.base / "ghost", event_store=self.events,
        )
        self.addCleanup(reopened.close)
        self.assertEqual(
            (record.snapshot_id,), reopened.reclaim_idle("session-a"),
        )
        with self.assertRaises(AgentError) as failure:
            reopened.require(record.snapshot_id, owner="session-a")
        self.assertEqual(
            "delegation_start_snapshot_reclaimed", failure.exception.code,
        )
        fresh = reopened.capture(self.source, owner="session-a")
        self.assertTrue((reopened.root / fresh.snapshot_id).is_dir())
        self.assertEqual(
            "active", reopened.require(fresh.snapshot_id, owner="session-a").state,
        )

    def test_an_in_flight_reference_survives_the_recovery_point_in_the_same_process(self) -> None:
        # acquire 之后 spawn 还没来:本进程可能有并发派单正处在这个窗口,
        # 同一进程的恢复点按失败闭合保留这类引用,快照不回收;重启后的
        # 首次恢复才解除(上一个用例)。
        store = self._store("in-flight")
        record = store.capture(self.source, owner="session-a")
        store.acquire(
            record.snapshot_id, owner="session-a", agent_id=str(uuid4()),
        )

        self.assertEqual((), store.reclaim_idle("session-a"))
        self.assertTrue((store.root / record.snapshot_id).is_dir())
        self.assertEqual(
            "active", store.require(record.snapshot_id, owner="session-a").state,
        )

    def test_the_release_is_a_typed_event_with_exact_expected_version(self) -> None:
        recorder = _RecordingEventStore(self.events)
        store = self._store("release-typed", event_store=recorder)
        record = store.capture(self.source, owner="session-a")
        agent_id = str(uuid4())
        store.acquire(record.snapshot_id, owner="session-a", agent_id=agent_id)
        self.assertTrue(
            store.release_reference(
                record.snapshot_id, owner="session-a", agent_id=agent_id,
            )
        )

        self.assertEqual(
            [
                (-1, [_CAPTURED_EVENT]),
                (0, [_REFERENCED_EVENT]),
                (1, [_RELEASED_EVENT]),
            ],
            [(expected, types) for _stream, expected, types in recorder.writes],
        )
        written = self._event_payloads(_RELEASED_EVENT)
        self.assertEqual(
            {
                "snapshot_id": record.snapshot_id,
                "owner": "session-a",
                "agent_id": agent_id,
            },
            written[0],
        )
        # 解除之后引用不再挡回收:显式回收成功,后续引用得到已回收错误。
        store.reclaim(record.snapshot_id, owner="session-a")
        with self.assertRaises(AgentError) as failure:
            store.require(record.snapshot_id, owner="session-a")
        self.assertEqual(
            "delegation_start_snapshot_reclaimed", failure.exception.code,
        )

    def test_a_release_without_a_live_reference_is_a_no_op(self) -> None:
        store = self._store("no-op")
        record = store.capture(self.source, owner="session-a")
        agent_id = str(uuid4())

        # 没登记过、登记过但已解除,都不再写解除事件。
        self.assertFalse(
            store.release_reference(
                record.snapshot_id, owner="session-a", agent_id=agent_id,
            )
        )
        store.acquire(record.snapshot_id, owner="session-a", agent_id=agent_id)
        self.assertTrue(
            store.release_reference(
                record.snapshot_id, owner="session-a", agent_id=agent_id,
            )
        )
        self.assertFalse(
            store.release_reference(
                record.snapshot_id, owner="session-a", agent_id=agent_id,
            )
        )
        self.assertEqual(1, len(self._event_payloads(_RELEASED_EVENT)))

    def test_a_reference_whose_agent_spawned_is_not_released(self) -> None:
        # 引用者已经 spawn:起点事实已由 spawn 事件持久,它不是幽灵,解除
        # 按「没东西可解除」处理,引用照旧挡住回收(直到引用者终态)。
        store = self._store("spawned")
        record = store.capture(self.source, owner="session-a")
        store.acquire(
            record.snapshot_id, owner="session-a", agent_id=str(self.root.agent_id),
        )

        self.assertFalse(
            store.release_reference(
                record.snapshot_id, owner="session-a",
                agent_id=str(self.root.agent_id),
            )
        )
        self.assertEqual([], self._event_payloads(_RELEASED_EVENT))
        with self.assertRaises(AgentError) as failure:
            store.reclaim(record.snapshot_id, owner="session-a")
        self.assertEqual("delegation_start_snapshot_in_use", failure.exception.code)

    def test_exhausted_contention_reports_a_transient_code(self) -> None:
        # 版本竞争重试用尽:重读之后快照仍活跃,说明只是持续的并发竞争,
        # 报独立的瞬态码,不冒充「快照被占用」——重试整单可能成功。
        rival = WorkspaceSnapshotStore(
            self.base / "contended", event_store=self.events,
        )
        self.addCleanup(rival.close)
        record = rival.capture(self.source, owner="session-a")
        contending = _ContendingEventStore(
            self.events, rival, record.snapshot_id, "session-a",
        )
        store = WorkspaceSnapshotStore(
            self.base / "contended", event_store=contending,
        )
        self.addCleanup(store.close)

        with self.assertRaises(AgentError) as failure:
            store.acquire(
                record.snapshot_id, owner="session-a", agent_id=str(uuid4()),
            )
        self.assertEqual(
            "delegation_start_snapshot_contended", failure.exception.code,
        )
        self.assertEqual(
            "active", store.require(record.snapshot_id, owner="session-a").state,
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
    """子 Agent 落定后回收它的快照;从未被引用的快照只在本进程的首次恢复时
    回收(进程内 resume 不碰它们),重启后首次恢复/派单回收遗留快照;
    acquire 与 spawn 之间失败的派单当场解除登记的引用。"""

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

    def test_an_in_process_resume_does_not_reclaim_unreferenced_snapshots(self) -> None:
        # 新规则:从未被引用过的快照只在本进程对该线程的首次恢复时回收
        # (捕获本身就是首次恢复点,先清遗留再落新份);之后的进程内 resume
        # (resume → recover_child_turns → recover_thread)与派单都不再回收
        # 它们——上一回合刚捕获、审批后 resume 再引用的快照必须还活着。
        ref = self.delegation.capture_workspace_snapshot(turn_id=self.turn.turn_id)
        snapshot_id = ref[len("snapshot:"):]
        self.delegation.recover_thread(self.thread.thread_id)
        self.assertTrue((self.snapshots / snapshot_id).is_dir())
        self.assertEqual(
            "active",
            self.delegation._snapshots.require(
                snapshot_id, owner=str(self.thread.thread_id),
            ).state,
        )

        # resume 之后引用它:派单照常可用,不被已回收拒绝。
        outcome = self.delegation.run_delegation(
            turn_id=self.turn.turn_id, task="fix", mode=MODE_PATCH, start=ref,
        )
        self.assertEqual("completed", outcome["child_state"], outcome)

        # 再捕获一份,随后的 resume 同样不回收;显式回收才动它。
        second = self.delegation.capture_workspace_snapshot(
            turn_id=self.turn.turn_id,
        )
        second_id = second[len("snapshot:"):]
        self.delegation.recover_thread(self.thread.thread_id)
        self.assertTrue((self.snapshots / second_id).is_dir())
        self.delegation.reclaim_workspace_snapshot(
            turn_id=self.turn.turn_id, start=second,
        )
        self.assertFalse((self.snapshots / second_id).is_dir())

    def test_the_first_recovery_after_a_restart_reclaims_unreferenced_snapshots(self) -> None:
        # 重启之后该线程的首次恢复(resume 走的 recover_thread)回收上次
        # 进程遗留、无人引用的活跃快照。
        ref = self.delegation.capture_workspace_snapshot(turn_id=self.turn.turn_id)
        snapshot_id = ref[len("snapshot:"):]
        # 本进程先派一单(不引用快照):根 Agent 就位,快照保持无人引用。
        outcome = self.delegation.run_delegation(
            turn_id=self.turn.turn_id, task="inspect",
        )
        self.assertEqual("completed", outcome["child_state"], outcome)
        self.assertTrue((self.snapshots / snapshot_id).is_dir())
        self.delegation.close()

        restarted = self._runtime_for(self.control, self.runtime)
        self.addCleanup(restarted.scheduler.close)
        self.addCleanup(restarted.close)
        restarted.recover_thread(self.thread.thread_id)

        self.assertFalse((self.snapshots / snapshot_id).is_dir())
        with self.assertRaises(AgentError) as failure:
            restarted._snapshots.require(
                snapshot_id, owner=str(self.thread.thread_id),
            )
        self.assertEqual(
            "delegation_start_snapshot_reclaimed", failure.exception.code,
        )

    def test_a_dispatch_that_fails_after_acquire_releases_the_reference(self) -> None:
        # 派单在 acquire 与 spawn 之间失败(spawn 校验抛错):刚登记的引用
        # 在失败当下解除,快照不被幽灵引用锁死——显式回收可行,会话照常
        # 捕获与派单。
        ref = self.delegation.capture_workspace_snapshot(turn_id=self.turn.turn_id)
        snapshot_id = ref[len("snapshot:"):]
        with self.assertRaises(AgentError) as failure:
            self.delegation.run_delegation(
                turn_id=self.turn.turn_id, task="fix", mode=MODE_PATCH,
                start=ref, scopes=("mcp.not-a-scope",),
            )
        self.assertEqual("child_scope_escalation", failure.exception.code)

        released = self._owner_event_payloads(_RELEASED_EVENT)
        self.assertEqual(1, len(released))
        self.assertEqual(snapshot_id, released[0]["snapshot_id"])
        self.assertEqual(str(self.thread.thread_id), released[0]["owner"])
        UUID(released[0]["agent_id"])
        # 引用确实解除了:显式回收不再被拒。
        self.delegation.reclaim_workspace_snapshot(
            turn_id=self.turn.turn_id, start=ref,
        )
        with self.assertRaises(AgentError) as failure:
            self.delegation._snapshots.require(
                snapshot_id, owner=str(self.thread.thread_id),
            )
        self.assertEqual(
            "delegation_start_snapshot_reclaimed", failure.exception.code,
        )
        # 会话照常:再捕获一份并从它派单。
        fresh = self.delegation.capture_workspace_snapshot(
            turn_id=self.turn.turn_id,
        )
        outcome = self.delegation.run_delegation(
            turn_id=self.turn.turn_id, task="fix", mode=MODE_PATCH, start=fresh,
        )
        self.assertEqual("completed", outcome["child_state"], outcome)

    def test_a_same_key_replay_keeps_the_stable_invalid_code(self) -> None:
        # 同键重放(子 Agent 已存在)跳过快照现况核对,但引用格式仍按新派单
        # 一样校验:格式非法保持修复前的 delegation_start_invalid,不折算成
        # agent_spawn_idempotency_conflict;同键带原引用照常取回执(子 Agent
        # 落定后快照已被回收也不影响)。
        ref = self.delegation.capture_workspace_snapshot(turn_id=self.turn.turn_id)
        outcome = self.delegation.run_delegation(
            turn_id=self.turn.turn_id, task="fix", mode=MODE_PATCH, start=ref,
            idempotency_key="replay:1",
        )
        self.assertEqual("completed", outcome["child_state"], outcome)

        with self.assertRaises(AgentError) as failure:
            self.delegation.run_delegation(
                turn_id=self.turn.turn_id, task="fix", mode=MODE_PATCH,
                start="snapshot:malformed", idempotency_key="replay:1",
            )
        self.assertEqual(
            "delegation_start_invalid", failure.exception.code,
        )
        replay = self.delegation.run_delegation(
            turn_id=self.turn.turn_id, task="fix", mode=MODE_PATCH, start=ref,
            idempotency_key="replay:1",
        )
        self.assertEqual("completed", replay["child_state"], replay)


if __name__ == "__main__":
    unittest.main()
