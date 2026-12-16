"""Symmetric multi-agent experiment runner, compaction, board, and metrics."""

from .contracts import (
    Arm,
    BoardAction,
    BoardGlobalPhase,
    BoardProtocol,
    BoardTaskStatus,
    FreeBoardAction,
    MemberLogicalState,
    PauseReason,
    RunKind,
    RunMode,
    RunStatus,
    SummaryMetrics,
    WorkerStatus,
    container_prefix_for_run_id,
)

__all__ = [
    "Arm",
    "BoardAction",
    "BoardGlobalPhase",
    "BoardProtocol",
    "BoardTaskStatus",
    "FreeBoardAction",
    "MemberLogicalState",
    "PauseReason",
    "RunKind",
    "RunMode",
    "RunStatus",
    "SummaryMetrics",
    "WorkerStatus",
    "container_prefix_for_run_id",
]
