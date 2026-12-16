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
    RunMode,
    RunStatus,
    SummaryMetrics,
    WorkerStatus,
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
    "RunMode",
    "RunStatus",
    "SummaryMetrics",
    "WorkerStatus",
]
