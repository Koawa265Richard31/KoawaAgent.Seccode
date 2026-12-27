"""当前线程的计划会话：一块 PlanBoard 与线程键控 journal 的归属绑定。

D24 W1 的交互会话绑定：板面的写前钩子只在首次 attach 时一次性绑到本会话的
分发钩子，之后 attach 只切换恢复来源与写入目标——线程切换因此不需要反复
bind_journal（板面只允许绑定一次）。载入失败时显式退化为仅内存计划并返回
稳定错误码，由调用方上报；退化期间计划变更不再写入任何线程流。
"""

from __future__ import annotations

from collections.abc import Sequence
from uuid import UUID

from .board import PlanBoard, PlanError, PlanItem
from .durable import PlanDurableJournal


class ThreadPlanSession:
    """拥有"当前线程"的计划绑定：handler、journal 与投影共用同一块板面。"""

    def __init__(self, event_store: object, board: PlanBoard) -> None:
        if not isinstance(board, PlanBoard):
            raise PlanError("plan_board_invalid")
        self._store = event_store
        self._board = board
        self._journal: PlanDurableJournal | None = None
        self._thread_id: UUID | None = None
        self._bound = False

    @property
    def board(self) -> PlanBoard:
        return self._board

    @property
    def thread_id(self) -> UUID | None:
        return self._thread_id

    def attach(self, thread_id: UUID) -> str | None:
        """恢复 thread 的计划并把写入目标切到该线程。

        返回 None 表示绑定成功；否则返回稳定 PlanError 码。同一线程重复
        attach 是无操作，保持板面内容与 journal 归属不变；切换线程时先载入
        目标线程的快照再切换写入目标。
        """
        if not isinstance(thread_id, UUID):
            raise PlanError("plan_journal_thread_invalid")
        if thread_id == self._thread_id:
            return None
        error: str | None = None
        journal: PlanDurableJournal | None = None
        persisted: tuple[PlanItem, ...] = ()
        try:
            journal = PlanDurableJournal(self._store, thread_id)
            persisted = journal.load()
        except PlanError as plan_error:
            error = plan_error.code
            journal = None
            persisted = ()
        self._board.restore(persisted)
        if not self._bound:
            try:
                self._board.bind_journal(self._append)
            except PlanError as plan_error:
                error = error or plan_error.code
            else:
                self._bound = True
        if error is not None:
            # 明确退化：板面清空、写入目标脱离所有线程流（仅内存计划），
            # 错误码交由调用方上报；不把仅内存更新描述为持久化成功。
            self._board.restore(())
            self._journal = None
            self._thread_id = None
            return error
        self._journal = journal
        self._thread_id = thread_id
        return None

    def projection(self) -> str:
        """会话上下文投影：无计划时返回空串，不向请求注入"(none)"占位。"""
        if not self._board.snapshot():
            return ""
        return self._board.authoritative_projection()

    def _append(self, items: Sequence[PlanItem]) -> None:
        # 写前钩子：退化期间静默跳过，退化本身已由 attach 返回码上报。
        if self._journal is None:
            return
        self._journal.append(items)
