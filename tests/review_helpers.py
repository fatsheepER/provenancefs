"""Explicitly simulate a successful verifier request in board state machine tests."""

from pf_runner.free_board import FreeCollabBoardService


def deliver_review(board: FreeCollabBoardService, epoch: int) -> None:
    record = board.get_acceptance_epoch(epoch)
    assert record is not None
    ref = board.review_reference(record.verifier_id, record.step_index, record.run_id)
    assert ref is not None
    assert board.mark_review_prompt_persisted(epoch, reference=ref, request_id="fixture").prompt_persisted
