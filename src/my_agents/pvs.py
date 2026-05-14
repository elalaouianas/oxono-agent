from agent import Agent
from files_21861900_33702200 import evaluate
from files_21861900_33702200.custom_oxono import MAX_PLIES
from files_21861900_33702200.pvs import PVSSearcher
from files_21861900_33702200.ttable import TT_LIST_2GB_SAFE_CAP
from oxono import State


def alloc_time_secs(state: State, remaining_secs: float) -> float:
    """Estimate allocated time for this action."""
    max_remaining_moves: int = (
        state.pieces_o[state.current_player] + state.pieces_x[state.current_player]
    )

    # most games finish before using every pieces, so speculate that we can use more time at the start
    return remaining_secs / int(1 + max_remaining_moves / 1.5)


class PVSAgent(Agent):
    def __init__(self, player, tt_size: int = TT_LIST_2GB_SAFE_CAP):
        super().__init__(player)

        # adjust parameters here
        # evaluate_v3 is slightly stronger with time bugdets > 10sec, under that, v1 is stronger
        # this is using my pc cpu time as reference (i5-12400)
        # but inginious servers are so slow that 300sec of inginious cpu time == 5sec of my cpu time (I measured)
        # so v1 will supposedly be stronger in that case
        self.searcher = PVSSearcher(tt_size, evaluate.evaluate_v1, evaluate.inc_evaluate_v1)

    def act(self, state: State, remaining_time: float):
        timeout_secs: float = alloc_time_secs(state, remaining_time)

        _best_score, best_action, _actual_depth = self.searcher.best_action(
            state, MAX_PLIES, timeout_secs
        )

        return best_action
