from files_21861900_33702200.custom_oxono import CustomState

from dataclasses import dataclass


# max capacity to remain under the 2gb memory limit rule
# according to my testing, cap of 600_064 outputs ~1420mb (total Python process memory on Windows)
# It think this is a fine number with some margin in case running the script on another OS consumes
# more memory (remember Python is BLOOOATED af)
TT_LIST_2GB_SAFE_CAP = 600_064

DEPTH_AGING_COEF = (
    3  # effective entry horizon distance is increased by this value for each additionnal age point
)

# score bound enum values
EXACT_BOUND = 0  # alpha < score < beta
LOWER_BOUND = 1  # beta cut off occured (score >= beta)
UPPER_BOUND = 2  # no action exceeded alpha (score <= alpha)


@dataclass(slots=True)
class TTEntry:
    horizon_dist: int
    score: float
    action: tuple
    bound: int
    age: int
    frozen_state: tuple  # to check true state equality


class TTList:
    """A transposition table using a large fixed length list for storing hashable oxono states
    efficiently.

    Replacement policy: two slots, one always replace, one depth first with aging."""

    def __init__(self, size: int):
        self._size: int = max(1, size)  # ensure size is positive

        # 2 slots: [always_replace, depth_preferred_with_aging]
        self._ttable: list[list[TTEntry | None]] = [[None, None] for _ in range(self._size)]

    def lookup(
        self, cstate: CustomState, horizon_dist: int, alpha: float, beta: float
    ) -> tuple[float, tuple] | tuple[tuple, float, float] | None:
        """Returns either:
        - `(best_score, best_action)` if a deeper entry was found.
        - `(hint_action, new_alpha, new_beta)` if an entry was found but the distance to horizon was
          smaller or the bound was not exact.
        - `None` if no hit.
        """
        latest, deepest = self._ttable[cstate.zhash % self._size]
        if latest is None:
            return None

        # ensure we're looking at the same state, prefer using the deeper state
        # this is mandatory, otherwise we could return an invalid hint action uncorrelated to the actual state
        frozen_state: tuple = cstate.freeze()
        if deepest and frozen_state == deepest.frozen_state:
            entry: TTEntry = deepest
        elif frozen_state == latest.frozen_state:
            entry: TTEntry = latest
        else:
            return None

        if entry.horizon_dist < horizon_dist:
            return (entry.action, alpha, beta)  # don't modify alpha beta if shallower depth

        match entry.bound:
            case 0:  # exact
                return (entry.score, entry.action)
            case 1:  # lower
                alpha = max(alpha, entry.score)
            case 2:  # upper
                beta = min(beta, entry.score)
            case _:
                raise ValueError("Incorrect score bound")

        if alpha >= beta:
            return (entry.score, entry.action)
        else:
            return (entry.action, alpha, beta)

    def store(
        self,
        cstate: CustomState,
        horizon_dist: int,
        score: float,
        action: tuple,
        bound: int,
        age: int,
    ):
        slots: list[TTEntry | None] = self._ttable[cstate.zhash % self._size]

        # always replace first slot
        slots[0] = TTEntry(horizon_dist, score, action, bound, age, cstate.freeze())

        # overwrite second slot if new entry has better value
        if (
            not slots[1]
            or horizon_dist + DEPTH_AGING_COEF * (age - slots[1].age) >= slots[1].horizon_dist
        ):
            slots[1] = slots[0]

    def clear(self):
        self._ttable = [[None, None] for _ in range(self._size)]
