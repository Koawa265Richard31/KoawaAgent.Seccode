"""会话级工作区快照(#47):含父级未提交改动的可引用起点。

默认的编码子回合从派单那一刻父级工作目录拍副本;父级也可以先把当前目录
(含未提交改动)捕获成本会话的快照,再在派单时引用它。快照内容用
:func:`open_child_workspace` 的同一套列举/复制/清单机制落地,不另起一套
文件快照格式;捕获时排除快照根目录自己,``config.db`` 落在仓库目录内也
不会把已有快照复制进新快照。

快照属于捕获它的会话(线程);引用解析分三种不可用情形:不存在/已回收/
不属于本会话。捕获、引用登记与回收都写成带类型的事件(按会话线程一条流,
带精确的期望流版本):派单在 spawn 之前先登记引用,引用与回收同流竞争时
必有一方版本冲突后重读——回收不可能删掉已登记且引用者未终态的快照,引用
也不可能登记到已回收的快照上。登记过的引用也有带类型的解除事件(与登记
同一条快照流、精确期望版本),只在「引用者不可能再出现」的时点写入:该
线程的恢复点(:meth:`reclaim_idle`,由运行时按"本进程对该线程的首次恢复"
调用)解除上次进程崩溃留下的幽灵引用(acquire 之后 spawn 没落库),派单在
acquire 与 spawn 之间失败的当下由运行时显式解除;本进程在途的并发派单
(acquire 与 spawn 之间)按失败闭合不解除。生命周期状态(active/reclaimed)
由事件流派生,磁盘上的 ``<id>.json`` 只保留不可变的身份与属主信息。回收只
删快照目录,保留元数据身份,以便后续引用得到明确的"已回收"错误。「仍被
引用」的判定读快照流里登记过且未解除的引用者,加上账本里带快照起点的
spawn 事件(进程内增量索引,替代逐候选全库扫描);引用者找不到记录或未到
终态,一律按仍被引用处理(失败闭合)。子 Agent 全部终态后由落定回调回收,
恢复点回收属主会话不再被引用的活跃快照。存储关闭后所有读写一律拒绝;快照
根目录由装配层放在会话账本同目录,``close()`` 不删,重启后新 store 从事件
与磁盘身份重新加载。
"""

from __future__ import annotations

import hashlib
import json
import re
import shutil
import threading
from collections.abc import Mapping
from dataclasses import dataclass, replace
from datetime import datetime, timezone
from pathlib import Path
from uuid import NAMESPACE_URL, UUID, uuid4, uuid5

from ..agents.graph import TERMINAL_AGENT_STATES, AgentError, AgentGraph
from ..control.event_store import (
    EventMetadata,
    NewEvent,
    StreamId,
    StreamWrite,
    WrongExpectedVersion,
)
from .child_workspace import (
    DEFAULT_MAX_SNAPSHOT_BYTES,
    DEFAULT_MAX_SNAPSHOT_FILE_BYTES,
    DEFAULT_MAX_SNAPSHOT_FILES,
    ChildWorkspace,
    open_child_workspace,
)

_SNAPSHOT_ID = re.compile(r"[0-9a-f]{32}\Z")
_AGENT_ID = re.compile(
    r"[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12}\Z",
)
_OWNER = re.compile(r"[0-9A-Za-z][0-9A-Za-z_.-]{0,127}\Z")
_DEFAULT_MAX_PER_SESSION = 16
#: 检查与精确版本写入冲突后的重读次数;竞争方每冲突一次都已有事件在前。
_CAS_ATTEMPTS = 5

#: 会话快照事件流类别与生命周期事件名。
_SNAPSHOT_STREAM_CATEGORY = "workspace-snapshot"
_CAPTURED_EVENT = "workspace.snapshot.captured.v1"
_RECLAIMED_EVENT = "workspace.snapshot.reclaimed.v1"
_REFERENCED_EVENT = "workspace.snapshot.referenced.v1"
_RELEASED_EVENT = "workspace.snapshot.reference-released.v1"


@dataclass(frozen=True, slots=True)
class SnapshotRecord:
    snapshot_id: str
    owner: str
    state: str
    manifest_digest: str


class WorkspaceSnapshotStore:
    """快照文件目录 + 不可变身份元数据 + 事件流派生的生命周期状态。

    捕获、引用登记与回收各追加一条事件到属主会话的快照事件流
    (``expected_version`` 取当时流头,精确匹配);``active``/``reclaimed``
    只在重放事件流时决定,磁盘元数据不承载可变状态。
    """

    def __init__(
        self,
        root,
        *,
        event_store,
        max_per_session: int = _DEFAULT_MAX_PER_SESSION,
    ) -> None:
        if root is None:
            raise ValueError("root must be a path")
        for method in ("read_stream", "read_all", "append_batch"):
            if not callable(getattr(event_store, method, None)):
                raise TypeError("event_store must implement the EventStore boundary")
        if (
            not isinstance(max_per_session, int)
            or isinstance(max_per_session, bool)
            or max_per_session < 1
        ):
            raise ValueError("max_per_session must be a positive integer")
        self._root = Path(root)
        self._event_store = event_store
        self._max_per_session = max_per_session
        self._lock = threading.RLock()
        self._closed = False
        # 账本里带快照起点的 spawn 事件,按全局位点的进程内增量索引:
        # 「仍被引用」不再逐候选重扫整个事件库。
        self._spawn_index: dict[str, set[UUID]] = {}
        self._spawn_unparsed: set[str] = set()
        self._spawn_scan_position = 0
        # 本进程在途的 acquire→spawn 引用者计数:登记已落库、spawn 还没来,
        # 引用者仍可能出现,恢复点的幽灵解除不碰这类引用(失败闭合)。
        self._pending: dict[str, int] = {}

    @property
    def root(self) -> Path:
        return self._root

    def _reject_closed(self) -> None:
        """关闭后的存储对所有读写一律拒绝;磁盘内容留给重启后的新 store。"""

        if self._closed:
            raise AgentError("delegation_start_unavailable")

    def _ensure_root(self) -> Path:
        self._reject_closed()
        self._root.mkdir(parents=True, exist_ok=True)
        return self._root

    def _meta_path(self, snapshot_id: str) -> Path:
        return self._root / f"{snapshot_id}.json"

    @staticmethod
    def _validate_id(snapshot_id: object) -> str:
        if not isinstance(snapshot_id, str) or _SNAPSHOT_ID.fullmatch(snapshot_id) is None:
            raise AgentError("delegation_start_invalid")
        return snapshot_id

    @staticmethod
    def _validate_agent(agent_id: object) -> UUID:
        """引用登记的引用者必须是可解析的 agent id,否则按无效起点拒绝。"""

        try:
            resolved = UUID(str(agent_id))
        except ValueError:
            raise AgentError("delegation_start_invalid") from None
        return resolved

    @staticmethod
    def _validate_owner(owner: object) -> str:
        if not isinstance(owner, str) or _OWNER.fullmatch(owner) is None:
            raise TypeError("owner must be a non-empty stable identifier")
        return owner

    @staticmethod
    def _owner_stream(owner: str) -> StreamId:
        try:
            aggregate_id = UUID(owner)
        except ValueError:
            aggregate_id = uuid5(
                NAMESPACE_URL, "koawa-v2:workspace-snapshot:" + owner,
            )
        return StreamId(_SNAPSHOT_STREAM_CATEGORY, aggregate_id)

    def _now(self) -> datetime:
        clock = getattr(self._event_store, "database_time", None)
        value = clock() if callable(clock) else datetime.now(timezone.utc)
        if value.tzinfo is None or value.utcoffset() is None:
            value = value.replace(tzinfo=timezone.utc)
        return value.astimezone(timezone.utc)

    def _owner_events(self, owner: str) -> tuple:
        stream = self._owner_stream(owner)
        values = []
        cursor = -1
        while True:
            page = self._event_store.read_stream(
                stream, after_version=cursor, limit=500,
            )
            values.extend(page)
            if page:
                cursor = page[-1].stream_version
            if len(page) < 500:
                return tuple(values)

    def _stream_head(self, owner: str) -> int:
        events = self._owner_events(owner)
        return events[-1].stream_version if events else -1

    def _append(
        self,
        owner: str,
        event_type: str,
        payload: dict,
        *,
        expected_version: int,
    ) -> None:
        command_id = uuid4()
        try:
            thread_id: UUID | None = UUID(owner)
        except ValueError:
            thread_id = None
        try:
            event = NewEvent(
                event_id=uuid4(),
                event_type=event_type,
                schema_version=int(event_type.rsplit(".v", 1)[1]),
                occurred_at=self._now(),
                payload=payload,
                metadata=EventMetadata(
                    command_id=command_id,
                    correlation_id=uuid5(command_id, "correlation"),
                    thread_id=thread_id,
                    actor="workspace-snapshot",
                ),
            )
            self._event_store.append_batch(
                (
                    StreamWrite(
                        self._owner_stream(owner), expected_version, (event,),
                    ),
                ),
                idempotency_key=command_id,
            )
        except AgentError:
            raise
        except WrongExpectedVersion:
            # 乐观锁冲突是命令协议的一部分:调用方重读后再决定,不折算成
            # 统一的不可用错误。
            raise
        except Exception:
            raise AgentError("delegation_start_unavailable") from None

    def _write_meta(self, snapshot_id: str, owner: str) -> None:
        root = self._ensure_root()
        target = self._meta_path(snapshot_id)
        document = {
            "schema_version": 1,
            "snapshot_id": snapshot_id,
            "owner": owner,
        }
        temporary = root / f".{snapshot_id}.json.tmp"
        try:
            temporary.write_text(
                json.dumps(document, ensure_ascii=False, sort_keys=True, separators=(",", ":")),
                encoding="utf-8",
            )
            temporary.replace(target)
        except OSError:
            temporary.unlink(missing_ok=True)
            raise AgentError("delegation_start_unavailable") from None

    def _read_meta(self, snapshot_id: str) -> tuple[str, str] | None:
        """读不可变身份元数据;返回 ``(snapshot_id, owner)``,坏文件返回 None。"""

        path = self._meta_path(snapshot_id)
        try:
            raw = path.read_text(encoding="utf-8")
        except OSError:
            return None
        try:
            document = json.loads(raw)
        except (TypeError, ValueError):
            return None
        if not isinstance(document, dict) or document.get("schema_version") != 1:
            return None
        if document.get("snapshot_id") != snapshot_id:
            return None
        owner = document.get("owner")
        if not isinstance(owner, str) or _OWNER.fullmatch(owner) is None:
            return None
        return snapshot_id, owner

    def _records(self, owner: str) -> dict[str, SnapshotRecord]:
        """从属主事件流重放出快照记录(status 顺序即捕获顺序)。"""

        records: dict[str, SnapshotRecord] = {}
        for event in self._owner_events(owner):
            payload = event.payload
            snapshot_id = payload.get("snapshot_id")
            if not isinstance(snapshot_id, str) or _SNAPSHOT_ID.fullmatch(snapshot_id) is None:
                raise AgentError("delegation_start_unavailable")
            if payload.get("owner") != owner:
                raise AgentError("delegation_start_unavailable")
            if event.event_type == _CAPTURED_EVENT:
                digest = payload.get("manifest_digest")
                if not isinstance(digest, str) or not digest:
                    raise AgentError("delegation_start_unavailable")
                records[snapshot_id] = SnapshotRecord(
                    snapshot_id, owner, "active", digest,
                )
            elif event.event_type == _RECLAIMED_EVENT:
                previous = records.get(snapshot_id)
                if previous is not None:
                    records[snapshot_id] = replace(previous, state="reclaimed")
            elif event.event_type in (_REFERENCED_EVENT, _RELEASED_EVENT):
                # 引用登记与解除是派单侧的事实,不改变快照记录;归属与身份在
                # 读取时校验,存活判定按引用者去重(见 _registered_agents)。
                self._referenced_agent_id(payload)
            else:
                raise AgentError("delegation_start_unavailable")
        return records

    @staticmethod
    def _referenced_agent_id(payload: Mapping) -> UUID:
        """引用事件里的引用者 id;形状不对按流损坏处理。"""

        raw = payload.get("agent_id")
        if not isinstance(raw, str) or _AGENT_ID.fullmatch(raw) is None:
            raise AgentError("delegation_start_unavailable")
        return UUID(raw)

    @staticmethod
    def _manifest_digest(manifest: dict[str, str]) -> str:
        return hashlib.sha256(
            json.dumps(manifest, sort_keys=True, separators=(",", ":")).encode("utf-8")
        ).hexdigest()

    def _registered_agents(self, snapshot_id: str, owner: str) -> set[UUID]:
        """快照流里仍然生效的登记引用(referenced 减 released,按流序)。

        解除之后同一引用者再登记,引用重新生效:解除只覆盖它之前的那次登记。
        """

        live: dict[UUID, bool] = {}
        for event in self._owner_events(owner):
            if event.event_type not in (_REFERENCED_EVENT, _RELEASED_EVENT):
                continue
            payload = event.payload
            if payload.get("snapshot_id") != snapshot_id:
                continue
            agent = self._referenced_agent_id(payload)
            live[agent] = event.event_type == _REFERENCED_EVENT
        return {agent for agent, is_live in live.items() if is_live}

    def _advance_spawn_index(self) -> None:
        """把带快照起点的 spawn 事件增量并入进程内索引;游标只前进。"""

        cursor = self._spawn_scan_position
        while True:
            page = self._event_store.read_all(after_position=cursor, limit=500)
            for event in page:
                if event.event_type != "agent.spawned.v2":
                    continue
                start = event.payload.get("workspace_start")
                if (
                    not isinstance(start, Mapping)
                    or start.get("kind") != "snapshot"
                ):
                    continue
                reference = start.get("ref")
                if not isinstance(reference, str):
                    continue
                try:
                    agent_id = UUID(event.payload.get("agent_id"))
                except (TypeError, ValueError):
                    # 解析不出引用者的起点按仍被引用处理(失败闭合)。
                    self._spawn_unparsed.add(reference)
                    continue
                self._spawn_index.setdefault(reference, set()).add(agent_id)
            if page:
                cursor = page[-1].global_position
            if len(page) < 500:
                break
        self._spawn_scan_position = cursor

    def _is_referenced(self, snapshot_id: str, *, owner: str) -> bool:
        """是否仍被未终态子 Agent 的持久起点引用。

        引用者来自两处:派单在 spawn 之前登记进快照流、尚未解除的事件(与
        回收同流、精确版本写入),以及账本里带快照起点的 spawn 事件(进程内
        增量索引,替代逐候选全库扫描)。引用者找不到记录或未到终态,一律按
        仍被引用处理(失败闭合),宁可不回收;幽灵引用由恢复点解除
        (见 ``_release_ghost_references``),解除前回收照旧被挡。
        """

        with self._lock:
            self._advance_spawn_index()
            registered = self._registered_agents(snapshot_id, owner)
            indexed = set(self._spawn_index.get(snapshot_id, ()))
            fail_closed = snapshot_id in self._spawn_unparsed
        if fail_closed:
            return True
        graph = AgentGraph(self._event_store)
        for agent_id in registered | indexed:
            record = graph.load(agent_id)
            if record is None or record.state not in TERMINAL_AGENT_STATES:
                return True
        return False

    def _agent_record(self, agent_id: UUID):
        """引用者在账本里的 Agent 记录;spawn 从未落库时返回 None。"""

        return AgentGraph(self._event_store).load(agent_id)

    def _enter_pending(self, agent_key: str) -> None:
        with self._lock:
            self._pending[agent_key] = self._pending.get(agent_key, 0) + 1

    def _leave_pending(self, agent_key: str) -> None:
        with self._lock:
            count = self._pending.get(agent_key, 0) - 1
            if count > 0:
                self._pending[agent_key] = count
            else:
                self._pending.pop(agent_key, None)

    def _append_released(self, snapshot_id: str, owner: str, agent_id: UUID) -> bool:
        """把一条解除事件带精确期望版本写进属主快照流。

        并发登记/解除同流竞争时重读再判定:引用已被并发解除(或从未落库)
        就按没东西可解除返回 False;竞争重试用尽同样返回 False,这条引用
        留给下一个恢复点,绝不带着不确定的版本硬写。
        """

        agent_key = str(agent_id)
        for _ in range(_CAS_ATTEMPTS):
            if agent_id not in self._registered_agents(snapshot_id, owner):
                return False
            try:
                self._append(
                    owner,
                    _RELEASED_EVENT,
                    {
                        "snapshot_id": snapshot_id,
                        "owner": owner,
                        "agent_id": agent_key,
                    },
                    expected_version=self._stream_head(owner),
                )
                return True
            except WrongExpectedVersion:
                continue
        return False

    def _release_ghost_references(self, owner: str) -> int:
        """解除属主会话里「引用者不可能再出现」的登记引用,返回解除条数。

        引用登记先于 spawn:进程在 acquire 与 spawn 之间崩溃,引用者就永远
        不会出现在账本里——这样的幽灵引用不解除,对应快照永远回收不掉。
        引用者已有 spawn 记录(哪怕还没终态)的不是幽灵,原样保留;本进程
        在途的并发派单(acquire 与 spawn 之间)由 ``_pending`` 挡住,失败
        闭合不解除。恢复点调用(:meth:`reclaim_idle` 的入口)。
        """

        released = 0
        graph = AgentGraph(self._event_store)
        with self._lock:
            live: dict[str, list[UUID]] = {}
            for event in self._owner_events(owner):
                if event.event_type not in (_REFERENCED_EVENT, _RELEASED_EVENT):
                    continue
                payload = event.payload
                snapshot_id = payload.get("snapshot_id")
                if not isinstance(snapshot_id, str):
                    continue
                agent = self._referenced_agent_id(payload)
                if event.event_type == _REFERENCED_EVENT:
                    live.setdefault(snapshot_id, []).append(agent)
                elif agent in live.get(snapshot_id, ()):
                    live[snapshot_id].remove(agent)
            for snapshot_id, agents in sorted(live.items()):
                for agent in sorted(agents, key=str):
                    agent_key = str(agent)
                    if agent_key in self._pending:
                        continue
                    if graph.load(agent) is not None:
                        # 引用者已经 spawn:登记窗口关闭,在途标记可以清掉。
                        self._pending.pop(agent_key, None)
                        continue
                    if self._append_released(snapshot_id, owner, agent):
                        released += 1
        return released

    def capture(
        self,
        source_root,
        *,
        owner: str,
        max_files: int = DEFAULT_MAX_SNAPSHOT_FILES,
        max_total_bytes: int = DEFAULT_MAX_SNAPSHOT_BYTES,
        max_file_bytes: int = DEFAULT_MAX_SNAPSHOT_FILE_BYTES,
    ) -> SnapshotRecord:
        """把父级当前目录(含未提交改动)拍成快照并返回记录。"""

        owner = self._validate_owner(owner)
        with self._lock:
            self._reject_closed()
            _ = self._ensure_root()
            active = [
                record
                for record in self._records(owner).values()
                if record.state == "active"
            ]
            if len(active) >= self._max_per_session:
                needed = len(active) + 1 - self._max_per_session
                candidates = [
                    record
                    for record in active
                    if not self._is_referenced(record.snapshot_id, owner=owner)
                ]
                if len(candidates) < needed:
                    raise AgentError("delegation_start_snapshot_in_use")
                for record in candidates[:needed]:
                    self._reclaim_locked(
                        record.snapshot_id, owner=owner, reason="capacity",
                    )
            records = self._records(owner)
            snapshot_id = uuid4().hex
            root = self._root
            while (
                snapshot_id in records
                or (root / snapshot_id).exists()
                or self._meta_path(snapshot_id).exists()
            ):
                snapshot_id = uuid4().hex
            captured = open_child_workspace(
                source_root,
                max_files=max_files,
                max_total_bytes=max_total_bytes,
                max_file_bytes=max_file_bytes,
                parent_dir=root,
                check_parent_conflicts=False,
                # 快照根落在被捕获目录内时(config.db 在仓库里)排除自己:
                # 已有快照不进新快照,其他会话的内容也不进子回合副本。
                exclude_under=self._root,
            )
            target = root / snapshot_id
            try:
                captured.root.rename(target)
            except BaseException:
                captured.close()
                raise
            captured.root = target
            captured.closed = True
            digest = self._manifest_digest(captured.manifest)
            try:
                self._write_meta(snapshot_id, owner)
                self._append(
                    owner,
                    _CAPTURED_EVENT,
                    {
                        "snapshot_id": snapshot_id,
                        "owner": owner,
                        "manifest_digest": digest,
                    },
                    expected_version=self._stream_head(owner),
                )
            except BaseException:
                shutil.rmtree(target, ignore_errors=True)
                self._meta_path(snapshot_id).unlink(missing_ok=True)
                raise
            return SnapshotRecord(snapshot_id, owner, "active", digest)

    def _require_locked(self, snapshot_id: str, *, owner: str) -> SnapshotRecord:
        records = self._records(owner)
        record = records.get(snapshot_id)
        if record is None:
            meta = self._read_meta(snapshot_id)
            if meta is not None and meta[1] != owner:
                raise AgentError("delegation_start_snapshot_foreign_session")
            raise AgentError("delegation_start_snapshot_missing")
        if record.state == "reclaimed":
            raise AgentError("delegation_start_snapshot_reclaimed")
        if not (self._root / snapshot_id).is_dir():
            raise AgentError("delegation_start_snapshot_missing")
        return record

    def require(self, snapshot_id: object, *, owner: str) -> SnapshotRecord:
        """校验引用可用且属于 ``owner``;返回记录,不可用时抛稳定码。"""

        owner = self._validate_owner(owner)
        with self._lock:
            self._reject_closed()
            return self._require_locked(self._validate_id(snapshot_id), owner=owner)

    def open(
        self,
        snapshot_id: object,
        *,
        owner: str,
        parent_dir=None,
        max_files: int = DEFAULT_MAX_SNAPSHOT_FILES,
        max_total_bytes: int = DEFAULT_MAX_SNAPSHOT_BYTES,
        max_file_bytes: int = DEFAULT_MAX_SNAPSHOT_FILE_BYTES,
    ) -> ChildWorkspace:
        """从快照建立子回合副本;副本不按父级当前目录核对冲突。

        打开时核对快照目录内容派生出的清单摘要与捕获时记录的一致,内容被
        改动过就拒绝。引用必须属于 ``owner`` 会话。
        """

        owner = self._validate_owner(owner)
        with self._lock:
            self._reject_closed()
            record = self._require_locked(self._validate_id(snapshot_id), owner=owner)
            source = self._root / record.snapshot_id
            workspace = open_child_workspace(
                source,
                max_files=max_files,
                max_total_bytes=max_total_bytes,
                max_file_bytes=max_file_bytes,
                parent_dir=parent_dir,
                check_parent_conflicts=False,
            )
            try:
                if self._manifest_digest(workspace.manifest) != record.manifest_digest:
                    raise AgentError("delegation_start_snapshot_corrupt")
            except BaseException:
                workspace.close()
                raise
            return workspace

    def _reclaim_locked(self, snapshot_id: str, *, owner: str, reason: str) -> None:
        """回收决策与事件落库在同一临界区、同一条流上带精确版本完成。

        「仍被引用」检查与 ``reclaimed`` 事件之间窗口里落进来的并发引用登记
        会让本次写入版本冲突,重读后再决定;重试用尽仍不确定时按仍被引用
        拒绝(失败闭合),绝不删一个可能正被使用的快照。
        """

        for _ in range(_CAS_ATTEMPTS):
            records = self._records(owner)
            record = records.get(snapshot_id)
            if record is None:
                raise AgentError("delegation_start_snapshot_missing")
            if record.state == "reclaimed":
                return
            if self._is_referenced(snapshot_id, owner=owner):
                raise AgentError("delegation_start_snapshot_in_use")
            try:
                self._append(
                    owner,
                    _RECLAIMED_EVENT,
                    {"snapshot_id": snapshot_id, "owner": owner, "reason": reason},
                    expected_version=self._stream_head(owner),
                )
            except WrongExpectedVersion:
                continue
            shutil.rmtree(self._root / snapshot_id, ignore_errors=True)
            return
        records = self._records(owner)
        record = records.get(snapshot_id)
        if record is not None and record.state == "reclaimed":
            return
        raise AgentError("delegation_start_snapshot_in_use")

    def acquire(self, snapshot_id: object, *, owner: str, agent_id) -> None:
        """派单在 spawn 之前把引用登记进属主会话的快照流。

        ``agent_id`` 是这次派单确定性派生的子 Agent id(spawn 之前即可算出);
        引用登记与回收写在同一条快照流上,都带精确期望版本:并发时必有一方
        冲突后重读——已回收的快照在这里得到明确的拒绝,活跃的快照不会在
        require 与 spawn 之间被回收删掉。同一引用重复登记是幂等事实,存活
        判定按引用者去重。

        登记期间引用者记入本进程的在途集合,恢复点的幽灵解除不碰它;登记
        没能落库时在途记录随之撤销。竞争重试用尽时重读再判定:真的已回收
        或缺失报原码,仍在活跃就是持续的并发竞争,报独立的瞬态码
        ``delegation_start_snapshot_contended``——快照本身可用,稍后重试
        登记(整个派单)可能成功,不冒充「快照被占用」。
        """

        owner = self._validate_owner(owner)
        validated = self._validate_id(snapshot_id)
        resolved = self._validate_agent(agent_id)
        agent_key = str(resolved)
        with self._lock:
            self._reject_closed()
            self._enter_pending(agent_key)
            try:
                for _ in range(_CAS_ATTEMPTS):
                    self._require_locked(validated, owner=owner)
                    try:
                        self._append(
                            owner,
                            _REFERENCED_EVENT,
                            {
                                "snapshot_id": validated,
                                "owner": owner,
                                "agent_id": agent_key,
                            },
                            expected_version=self._stream_head(owner),
                        )
                        return
                    except WrongExpectedVersion:
                        continue
                self._require_locked(validated, owner=owner)
                raise AgentError("delegation_start_snapshot_contended")
            except BaseException:
                self._leave_pending(agent_key)
                raise

    def release_reference(
        self, snapshot_id: object, *, owner: str, agent_id,
    ) -> bool:
        """解除一条登记过的引用,返回是否解除了。

        解除是带类型的事件(``workspace.snapshot.reference-released.v1``),
        与登记同一条快照流、精确期望版本;引用者之后再登记会重新生效。只在
        「引用者不可能再出现」时解除:账本里没有它的 spawn 记录——引用者
        已经 spawn 的,起点事实已由 spawn 事件持久,这里按没东西可解除处理
        (返回 False)。派单在 acquire 与 spawn 之间失败的当下由运行时调用;
        解除不了的(并发竞争重试用尽)同样返回 False,留给下一个恢复点。
        """

        owner = self._validate_owner(owner)
        validated = self._validate_id(snapshot_id)
        resolved = self._validate_agent(agent_id)
        with self._lock:
            self._reject_closed()
            self._leave_pending(str(resolved))
            if self._agent_record(resolved) is not None:
                return False
            return self._append_released(validated, owner, resolved)

    def validate_reference(self, snapshot_id: object) -> str:
        """只校验快照引用的格式,不核对现况;返回引用 id。

        同键派单重放(#51)不能按现况拒绝——子 Agent 落定后快照可能已按
        终态回收——但格式仍按新派单一样校验,保持 ``delegation_start_invalid``
        的稳定码。
        """

        return self._validate_id(snapshot_id)

    def reclaim(self, snapshot_id: object, *, owner: str) -> None:
        """回收快照:删掉快照目录、保留身份元数据;重复回收是空操作。

        仍被未终态子 Agent 引用的快照不能回收,返回稳定错误码。
        """

        owner = self._validate_owner(owner)
        with self._lock:
            self._reject_closed()
            validated = self._validate_id(snapshot_id)
            records = self._records(owner)
            record = records.get(validated)
            if record is None:
                meta = self._read_meta(validated)
                if meta is not None and meta[1] != owner:
                    raise AgentError("delegation_start_snapshot_foreign_session")
                raise AgentError("delegation_start_snapshot_missing")
            if record.state == "reclaimed":
                return
            self._reclaim_locked(validated, owner=owner, reason="explicit")

    def reclaim_if_idle(self, snapshot_id: object, *, owner: str) -> bool:
        """回收一条快照,仅当它不再被未终态子 Agent 引用;返回是否回收了。

        引用它的子 Agent 全部进入终态后的落定回调走这里;快照不存在、已
        回收或仍被引用都不算错误,原样返回 False。
        """

        owner = self._validate_owner(owner)
        validated = self._validate_id(snapshot_id)
        with self._lock:
            self._reject_closed()
            record = self._records(owner).get(validated)
            if record is None or record.state != "active":
                return False
            try:
                self._reclaim_locked(validated, owner=owner, reason="settled")
            except AgentError as error:
                if error.code != "delegation_start_snapshot_in_use":
                    raise
                return False
            return True

    def reclaim_idle(self, owner: str) -> tuple[str, ...]:
        """回收属主会话里所有不再被引用的活跃快照,返回回收的快照 id。

        线程的恢复点调用:运行时按"本进程对该线程的首次恢复"(重启之后,
        或本进程首次碰到这个线程)调用它——上次进程遗留的活跃快照,凡是
        不再被未终态子 Agent 引用的,这次恢复连带回收;仍被引用的原样保留。
        先解除上次进程崩溃留下的幽灵引用(acquire 之后 spawn 没落库,引用者
        不可能再出现),被解除的快照随后一并回收。
        """

        owner = self._validate_owner(owner)
        with self._lock:
            self._reject_closed()
            self._release_ghost_references(owner)
            reclaimed: list[str] = []
            for record in self._records(owner).values():
                if record.state != "active":
                    continue
                try:
                    self._reclaim_locked(
                        record.snapshot_id, owner=owner, reason="idle",
                    )
                except AgentError as error:
                    if error.code != "delegation_start_snapshot_in_use":
                        raise
                    continue
                reclaimed.append(record.snapshot_id)
            return tuple(reclaimed)

    def close(self) -> None:
        """标记存储关闭;磁盘上的快照与元数据保留,供重启后重新加载。"""

        with self._lock:
            self._closed = True


__all__ = ["SnapshotRecord", "WorkspaceSnapshotStore"]
