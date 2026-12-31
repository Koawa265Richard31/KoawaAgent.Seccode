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
也不可能登记到已回收的快照上。生命周期状态(active/reclaimed)由事件流派
生,磁盘上的 ``<id>.json`` 只保留不可变的身份与属主信息。回收只删快照目录,
保留元数据身份,以便后续引用得到明确的"已回收"错误。「仍被引用」的判定读
快照流里登记过的引用者,加上账本里带快照起点的 spawn 事件(进程内增量
索引,替代逐候选全库扫描);引用者找不到记录或未到终态,一律按仍被引用
处理(失败闭合)。子 Agent 全部终态后由落定回调回收,重启恢复时回收属主
会话不再被引用的活跃快照。存储关闭后所有读写一律拒绝;快照根目录由装配
层放在会话账本同目录,``close()`` 不删,重启后新 store 从事件与磁盘身份
重新加载。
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
            elif event.event_type == _REFERENCED_EVENT:
                # 引用登记是派单侧的事实,不改变快照记录;归属与身份在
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
        """快照流里登记过的引用者(referenced 事件,按 agent 去重)。"""

        agents: set[UUID] = set()
        for event in self._owner_events(owner):
            if event.event_type != _REFERENCED_EVENT:
                continue
            payload = event.payload
            if payload.get("snapshot_id") != snapshot_id:
                continue
            agents.add(self._referenced_agent_id(payload))
        return agents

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

        引用者来自两处:派单在 spawn 之前登记进快照流的事件(与回收同流、
        精确版本写入),以及账本里带快照起点的 spawn 事件(进程内增量索引,
        替代逐候选全库扫描)。引用者找不到记录或未到终态,一律按仍被引用
        处理(失败闭合),宁可不回收。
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
        """

        owner = self._validate_owner(owner)
        validated = self._validate_id(snapshot_id)
        resolved = self._validate_agent(agent_id)
        with self._lock:
            self._reject_closed()
            for _ in range(_CAS_ATTEMPTS):
                self._require_locked(validated, owner=owner)
                try:
                    self._append(
                        owner,
                        _REFERENCED_EVENT,
                        {
                            "snapshot_id": validated,
                            "owner": owner,
                            "agent_id": str(resolved),
                        },
                        expected_version=self._stream_head(owner),
                    )
                    return
                except WrongExpectedVersion:
                    continue
            raise AgentError("delegation_start_snapshot_in_use")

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

        重启恢复入口调用:上次进程遗留的活跃快照,凡是不再被未终态子 Agent
        引用的,这次恢复连带回收;仍被引用的原样保留。
        """

        owner = self._validate_owner(owner)
        with self._lock:
            self._reject_closed()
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
