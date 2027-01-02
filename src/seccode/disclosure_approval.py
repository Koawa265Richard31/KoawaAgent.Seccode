"""Issue #58：披露人工审批——一次审批绑定测试结果、固定片段和接收方。

接触范围无法确认的测试结果（``contact_unconfirmed``，issue #57）在受限
披露下只给固定提示；本模块是设计文档 ``一次人工审批`` 一节的持久入口：

- 申请绑定确切的测试结果身份（turn + model turn + call + 源摘要）、用户
  要审阅的固定片段（断言与有界栈头）和实际接收方（provider + model，
  endpoint 只记录）；``request_id`` 由结果身份确定性派生，因此同一结果
  只接受一次申请，拒绝或过期后模型不能重复申请。
- 申请、批准、拒绝、过期都是 ``subject-approval`` 流上的类型化事件，每次
  写入都带精确的期望流版本（``ApprovalService.request_subject`` /
  ``resolve_subject``）；批准只能由本地 CLI 命令写入（``runtime.approval``s
  路由到 :meth:`DisclosureApprovalService.resolve`），工具目录里没有可落
  定审批的工具。
- 批准后「接触范围未知」的事实继续保留：读链路只在固定提示之外附上被
  批准的那份片段（``approved_disclosure``），提示、``data_contact`` 与
  其余本地正文不变；接收方按 provider + model 比较，endpoint 不参与。
- 只持久化 JSON 文档；``DisclosureRecipient`` 的构造已剥离 userinfo，
  凭据字段从不进入请求文档。
"""

from __future__ import annotations

from collections.abc import Mapping
from datetime import datetime, timezone
from typing import Any
from uuid import NAMESPACE_URL, UUID, uuid5

from .approval_decision import ApprovalSubjectKind
from .authorization.approval_service import (
    ApprovalService,
    SubjectApprovalRecord,
    SubjectApprovalStatus,
)
from .disclosure import DisclosureRecipient
from .errors import AgentError

__all__ = [
    "DISCLOSURE_REQUEST_SCHEMA_VERSION",
    "DisclosureApprovalService",
    "disclosure_request_id",
    "operator_document",
]

DISCLOSURE_REQUEST_SCHEMA_VERSION = 1

#: 结果身份四元组确定性派生 request_id：同一结果天然收敛到同一流。
_DISCLOSURE_REQUEST_NAMESPACE = "seccode-disclosure-approval:"

_MAX_IDENTITY_CHARS = 128
_MAX_ASSERTION_ENTRIES = 32
_MAX_STACK_LINES = 16


def disclosure_request_id(
    *,
    turn_id: str,
    model_turn_id: str,
    call_id: str,
    source_content_sha256: str,
) -> UUID:
    """同一测试结果的稳定申请身份（拒绝/过期后也不能重新申请）。"""

    return uuid5(
        NAMESPACE_URL,
        _DISCLOSURE_REQUEST_NAMESPACE
        + ":".join((turn_id, model_turn_id, call_id, source_content_sha256)),
    )


def _identity(value: object, name: str) -> str:
    if (
        not isinstance(value, str)
        or not value.strip()
        or len(value) > _MAX_IDENTITY_CHARS
    ):
        raise AgentError("disclosure_request_invalid")
    return value


def _excerpt_document(value: object) -> dict[str, Any]:
    """把工具侧捕获的有界片段冻结成 JSON 安全文档（内容原样保留）。"""

    if not isinstance(value, Mapping):
        raise AgentError("disclosure_request_invalid")
    try:
        assertions = value.get("assertions")
        stack_head = value.get("stack_head")
        excerpt_lines = value.get("excerpt_lines")
        if not isinstance(assertions, (list, tuple)) or len(assertions) > _MAX_ASSERTION_ENTRIES:
            raise AgentError("disclosure_request_invalid")
        if not isinstance(stack_head, (list, tuple)) or len(stack_head) > _MAX_STACK_LINES:
            raise AgentError("disclosure_request_invalid")
        if (
            not isinstance(excerpt_lines, int)
            or isinstance(excerpt_lines, bool)
            or excerpt_lines < 0
        ):
            raise AgentError("disclosure_request_invalid")
        entries = []
        for entry in assertions:
            if not isinstance(entry, Mapping):
                raise AgentError("disclosure_request_invalid")
            entries.append(
                {
                    "text": str(entry.get("text", "")),
                    "file": entry.get("file"),
                    "line": entry.get("line"),
                }
            )
        lines = [str(line) for line in stack_head]
    except (TypeError, ValueError):
        raise AgentError("disclosure_request_invalid") from None
    return {
        "assertions": entries,
        "stack_head": lines,
        "excerpt_lines": excerpt_lines,
    }


def build_disclosure_request_document(
    *,
    turn_id: str,
    model_turn_id: str,
    call_id: str,
    source_content_sha256: str,
    profile_id: str,
    profile_version: str,
    excerpts: Mapping[str, Any],
    recipient: DisclosureRecipient,
) -> dict[str, Any]:
    """申请文档：测试结果身份 + 固定片段 + 实际接收方（JSON 安全）。"""

    return {
        "schema_version": DISCLOSURE_REQUEST_SCHEMA_VERSION,
        "test_result": {
            "turn_id": _identity(turn_id, "turn_id"),
            "model_turn_id": _identity(model_turn_id, "model_turn_id"),
            "call_id": _identity(call_id, "call_id"),
            "source_content_sha256": _identity(
                source_content_sha256, "source_content_sha256",
            ),
            "profile_id": _identity(profile_id, "profile_id"),
            "profile_version": _identity(profile_version, "profile_version"),
            # 批准前后都保留的「接触范围未知」事实。
            "data_contact": "unknown",
        },
        "excerpts": _excerpt_document(excerpts),
        "recipient": recipient.to_document(),
    }


def operator_document(record: SubjectApprovalRecord) -> dict[str, Any]:
    """本地审阅视图：操作者据此核对结果、片段与接收方再落定。"""

    document = dict(record.request)
    return {
        "kind": ApprovalSubjectKind.DISCLOSURE.value,
        "request_id": str(record.request_id),
        "status": _status_label(record),
        "test_result": dict(document.get("test_result") or {}),
        "excerpts": dict(document.get("excerpts") or {}),
        "recipient": dict(document.get("recipient") or {}),
        "version": record.version,
        "expires_at": record.expires_at.isoformat(),
    }


def _status_label(record: SubjectApprovalRecord) -> str:
    if record.status is SubjectApprovalStatus.GRANTED:
        return "approved"
    return record.status.value


class DisclosureApprovalService:
    """披露审批的持久入口；事件写入全部委托 ``ApprovalService``。"""

    def __init__(self, approvals: ApprovalService) -> None:
        if not isinstance(approvals, ApprovalService):
            raise TypeError("approvals must be ApprovalService")
        self._approvals = approvals

    def file_request(
        self,
        *,
        turn_id: str,
        model_turn_id: str,
        call_id: str,
        source_content_sha256: str,
        profile_id: str,
        profile_version: str,
        excerpts: Mapping[str, Any],
        recipient: DisclosureRecipient,
        ttl_seconds: int | None = None,
    ) -> SubjectApprovalRecord:
        """为一次测试结果提出披露审批申请；同一结果只接受一次申请。"""

        document = build_disclosure_request_document(
            turn_id=turn_id,
            model_turn_id=model_turn_id,
            call_id=call_id,
            source_content_sha256=source_content_sha256,
            profile_id=profile_id,
            profile_version=profile_version,
            excerpts=excerpts,
            recipient=recipient,
        )
        request_id = disclosure_request_id(
            turn_id=document["test_result"]["turn_id"],
            model_turn_id=document["test_result"]["model_turn_id"],
            call_id=document["test_result"]["call_id"],
            source_content_sha256=document["test_result"][
                "source_content_sha256"
            ],
        )
        if self._approvals.load_subject(request_id) is not None:
            # 已有申请（无论待审/批准/拒绝/过期）：拒绝或过期后维持不可
            # 披露，模型不能通过重复申请重开。
            raise AgentError("disclosure_request_already_filed")
        return self._approvals.request_subject(
            kind=ApprovalSubjectKind.DISCLOSURE,
            subject_id=request_id,
            request_id=request_id,
            request=document,
            expected_version=-1,
            ttl_seconds=ttl_seconds,
        )

    def load(self, request_id: UUID) -> SubjectApprovalRecord | None:
        if not isinstance(request_id, UUID):
            raise TypeError("request_id must be UUID")
        return self._approvals.load_subject(request_id)

    def resolve(
        self,
        request_id: UUID,
        approved: bool,
        *,
        expected_version: int,
        approver_principal_id: str = "operator",
        now: datetime | None = None,
    ) -> SubjectApprovalRecord:
        """本地 CLI 落定一条申请；过期由 ``ApprovalService`` 判定并落事件。"""

        if not isinstance(request_id, UUID):
            raise TypeError("request_id must be UUID")
        if type(approved) is not bool:
            raise TypeError("approved must be bool")
        if not isinstance(expected_version, int) or isinstance(
            expected_version, bool,
        ):
            raise TypeError("expected_version must be an int")
        return self._approvals.resolve_subject(
            request_id,
            approved,
            expected_version=expected_version,
            approver_principal_id=approver_principal_id,
            now=now,
        )

    def approved_disclosure_view(
        self,
        payload: Mapping[str, Any],
        *,
        recipient: DisclosureRecipient | None,
        now: datetime | None = None,
    ) -> dict[str, Any]:
        """读链路视图：批准后只附加被批准的片段，其余一切不变。

        仅当投影是 ``contact_unconfirmed`` 固定提示、且存在同一结果的
        GRANTED 审批、当前接收方与绑定接收方按 provider + model 一致、
        尚未过期时，才在视图上附加 ``approved_disclosure``；拒绝、过期、
        接收方不符或待审都原样返回——维持不可披露。
        """

        if recipient is not None and not isinstance(
            recipient, DisclosureRecipient,
        ):
            raise TypeError("recipient must be DisclosureRecipient or None")
        # Lazy import: seccode.verification.__init__ pulls in verification
        # .tools, which imports this module - a top-level import would cycle.
        from .verification.release_contracts import CONTACT_UNCONFIRMED

        document = dict(payload)
        diagnostics = document.get("diagnostics")
        if not isinstance(diagnostics, Mapping):
            return document
        receipt = diagnostics.get("receipt")
        if not isinstance(receipt, Mapping):
            return document
        if receipt.get("availability") != CONTACT_UNCONFIRMED:
            # 只有接触范围未确认的结果走人工审批；其余投影不加批准节。
            return document
        ref = payload.get("body_ref")
        if not isinstance(ref, Mapping):
            return document
        record = self._load_by_identity(
            turn_id=ref.get("turn_id"),
            model_turn_id=ref.get("model_turn_id"),
            call_id=payload.get("call_id"),
            source_content_sha256=ref.get("source_content_sha256"),
        )
        if record is None or not self._granted(record, recipient, now):
            return document
        request = dict(record.request)
        excerpts = request.get("excerpts")
        if not isinstance(excerpts, Mapping):
            return document
        document["approved_disclosure"] = {
            "request_id": str(record.request_id),
            "approval_version": record.version,
            # 被批准的固定片段原样附加；提示与 data_contact 保持不变。
            "excerpts": dict(excerpts),
            "data_contact": "unknown",
        }
        return document

    # ------------------------------------------------------------- internals

    def _load_by_identity(
        self,
        *,
        turn_id: object,
        model_turn_id: object,
        call_id: object,
        source_content_sha256: object,
    ) -> SubjectApprovalRecord | None:
        try:
            request_id = disclosure_request_id(
                turn_id=str(turn_id),
                model_turn_id=str(model_turn_id),
                call_id=str(call_id),
                source_content_sha256=str(source_content_sha256),
            )
        except (TypeError, ValueError):
            return None
        record = self._approvals.load_subject(request_id)
        if record is None or record.kind is not ApprovalSubjectKind.DISCLOSURE:
            return None
        return record

    def _granted(
        self,
        record: SubjectApprovalRecord,
        recipient: DisclosureRecipient | None,
        now: datetime | None,
    ) -> bool:
        if record.status is not SubjectApprovalStatus.GRANTED:
            return False
        observed = now or datetime.now(timezone.utc)
        if observed.tzinfo is None:
            raise TypeError("now must be timezone-aware")
        if observed >= record.expires_at:
            # 过期（含批准后到期）维持不可披露。
            return False
        request = dict(record.request)
        bound = recorded_disclosure_recipient(request.get("recipient"))
        if bound is None:
            return False
        # 接收方身份按 provider + model 比较；endpoint 只记录不参与。
        return recipient is not None and bound.same_identity(recipient)


def recorded_disclosure_recipient(
    value: object,
) -> DisclosureRecipient | None:
    """从持久申请文档读回绑定接收方；缺失或非法即 None（fail closed）。"""

    if not isinstance(value, Mapping):
        return None
    provider = value.get("provider")
    model = value.get("model")
    endpoint = value.get("endpoint")
    if not isinstance(provider, str) or not provider.strip():
        return None
    if not isinstance(model, str) or not model.strip():
        return None
    if endpoint is not None and (
        not isinstance(endpoint, str) or not endpoint.strip()
    ):
        return None
    try:
        return DisclosureRecipient(provider, model, endpoint)
    except (TypeError, ValueError):
        return None
