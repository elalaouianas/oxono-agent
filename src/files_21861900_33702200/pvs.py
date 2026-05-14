from files_21861900_33702200.custom_oxono import (
    CustomState,
    MAX_PLIES,
    valid_actions,
    apply_action,
    undo_action,
    state_utility,
    is_terminal_state,
)
from files_21861900_33702200.evaluate import GRID_VALUE, MAX_EVAL, WIN_TRESHOLD
from files_21861900_33702200.ttable import EXACT_BOUND, LOWER_BOUND, UPPER_BOUND, TTList
from oxono import State
from files_21861900_33702200.opening_book.opening_book import (
    get_ply1_key,
    read_ply0_book,
    read_ply1_book,
    read_ply2_book,
)

import random
from time import perf_counter
import math

MIN_NODE_TIMER = 256  # safe default, must be power of 2, 512 is mostly fine too but veeery rarely produces timeouts so better be safe
MAX_NODE_TIMER = 16_384  # must be power of 2
TIMER_CHECK_TARGET = 2.0 / 3.0  # % of expected nodes explored until next check

# heuristic parameters:
ASPIRATION_WINDOW_START = 16.0  # best window depends on the eval function range
ASPIRATION_WINDOW_END = 4.0
RFP_START_DEPTH = 2
RFP_DEPTH_MARGIN_COEF = 1.5
EVAL_TO_HISTORY_COEF = 30.0  # coefficient to bring eval score to the history heuristic range, depends on the eval function
LMR_MIN_DEPTH = 3  # depth above which lmr is effective (included)
INITIAL_LMR_COUNT = 4  # number of moves tried before lmr is effective
MOVE_EXT_THRESHOLD = (
    6  # under this number of valid moves (included), depth for this node is extended
)
MOVE_EXT_MAX_DEPTH = 5  # depth under which move extension is effective (included)


def trunc_pow2(value: float):
    """truncate `value` to the previous power of 2. This crashes if `value <= 0` or too close to 0."""
    return 2 ** int(math.log2(value))


def terminal_score(cstate: CustomState, root_dist: int):
    """Returns the terminal score from the perspective of the player to move. Should only be called
    once `is_terminal` returns True.

    The number of moves to the terminal state is given by `MAX_EVAL - abs(score)`.
    Note that this means shorter paths to a win and longer paths to a loss are privileged."""
    return state_utility(cstate, cstate.state.current_player) * (MAX_EVAL - root_dist)


class SearchTimeout(Exception):
    pass


class PVSSearcher:
    """Principal Variation Search <https://en.wikipedia.org/wiki/Principal_variation_search>.

    `eval_state` and `eval_action` must be coherent, meaning that for any given state and any
    valid action in that state:
    `cstate.eval + (eval_action)(cstate, action)`
    and
    `(eval_state)(cstate_with_action_applied)`
    must give the same result.

    Techniques used:
        - Iterative deepening to adapt the depth dynamically depending on the remaining time.
        - A transposition table to cache moves.
        - Aspiration windows and null windows to speed up the search.
        - Storing killer & counter moves + history heuristic to improve move ordering.
        - Reverse futility pruning (RFP) to skip the search when the move is just too good.
        - Incremental eval (more efficient).
        - Late move reduction (LMR) to reduce the depth of likely less fruitful actions.
        - Move extension to increase the depth when there are only a few valid moves for that state
          (reduces horizon effect).
        - An opening book with the best pre-calculated moves at the start of the game.
    """

    def __init__(self, tt_size: int, eval_state, eval_action, opening_book: bool = True):
        # can be called externally but should not be modified despite being marked public
        self.eval_state = eval_state
        self.eval_action = eval_action

        # read opening book (ensure to not crash if the file is missing)
        self.opening_book: list[tuple | dict | None] = [None, None, None]  # indexed by ply
        if opening_book:
            try:
                self.opening_book[0] = read_ply0_book()
                self.opening_book[1] = read_ply1_book()
                self.opening_book[2] = read_ply2_book()

                for idx, book in enumerate(self.opening_book):
                    if book is None:
                        print(f"Failed to read ply {idx} of opening book (proceeding without)")
            except Exception as err:
                print(f"Failed to read opening book (proceeding without): {err}")

        self._ttable = TTList(tt_size)
        self._age = 0

        # allows detecting new games (useful mostly when the same agent is called repeatedly in sprt games)
        self._last_pieces_left: int = MAX_PLIES

        # time management
        self._deadline_secs: float = 0.0
        self._timer_start_secs: float = 0.0
        self._node_count: int = 0
        self._node_timer: int = MIN_NODE_TIMER

        # killer moves
        self._killers: list[tuple | None] = [None for _ in range(MAX_PLIES)]  # 1 killer slot
        self._counters: tuple[dict[tuple[int, int], tuple], dict[tuple[int, int], tuple]] = (
            {},
            {},
        )  # indexed by player -> last move, 1 counter slot, 2 * 36 = 72 max elems
        self._history: tuple[dict[tuple, float], dict[tuple, float]] = (
            {},
            {},
        )  # indexed by player -> action, 2 * 2 * 36 * 36 = 5184 max elems

    def clear_memory(self):
        self._ttable.clear()
        self._age = 0
        self._last_pieces_left: int = MAX_PLIES
        self._killers = [None for _ in range(MAX_PLIES)]

        for player_counters in self._counters:
            player_counters.clear()

        for player_history in self._history:
            player_history.clear()

    def _init_timer(self):
        """Must be called to init variables before checking for the deadline."""
        now_secs: float = perf_counter()
        if now_secs >= self._deadline_secs:
            raise SearchTimeout

        self._timer_start_secs: float = now_secs
        self._node_count: int = 0
        self._node_timer: int = MIN_NODE_TIMER  # safe default

    def _check_timer(self):
        """Raises `SearchTimeout` exception if past deadline."""
        # somehow % is faster than bitwise & for short ints due to some weird python shit btw
        self._node_count += 1
        if self._node_count % self._node_timer:
            return

        # check deadline
        now_secs: float = perf_counter()
        if now_secs >= self._deadline_secs:
            raise SearchTimeout

        # reset count and adjust node timer
        timer_elapsed: float = now_secs - self._timer_start_secs
        self._timer_start_secs = now_secs

        nps: float = self._node_count / max(1e-9, timer_elapsed)  # nodes per sec, avoid div by zero
        self._node_count = 0

        remaining_secs: float = self._deadline_secs - now_secs
        expected_nodes: float = (
            TIMER_CHECK_TARGET * nps * remaining_secs
        )  # expected nodes explored until next check
        if expected_nodes >= MAX_NODE_TIMER:
            self._node_timer = MAX_NODE_TIMER
        elif expected_nodes <= MIN_NODE_TIMER:
            self._node_timer = MIN_NODE_TIMER
        else:
            self._node_timer = trunc_pow2(expected_nodes)

    def _record_cutoff(
        self,
        actions: list[tuple],
        cutoff_idx: int,
        horizon_dist: int,
        root_dist: int,
        player: int,
        last_move: tuple[int, int] | None,
    ):
        """History score is updated using the history gravity formula"""

        MAX_HIST = MAX_PLIES * MAX_PLIES
        bonus: int = horizon_dist * horizon_dist

        player_history: dict[tuple, float] = self._history[player]

        # reduce the history score of actions tried before the cutoff but that didn't produce one
        for idx in range(0, cutoff_idx):
            bad_action: tuple = actions[idx]
            hscore: float = player_history.get(bad_action, 0)
            player_history[bad_action] = hscore - bonus * (1 + hscore / MAX_HIST)

        # increase history score of cutoff action
        cutoff_action = actions[cutoff_idx]
        hscore: float = player_history.get(cutoff_action, 0)
        player_history[cutoff_action] = hscore + bonus * (1 - hscore / MAX_HIST)

        # store cutoff action in killer and counter slot
        self._killers[root_dist] = cutoff_action
        if last_move:
            self._counters[player][last_move] = cutoff_action

    def best_action(
        self, state: State, depth_limit: int, timeout_secs: float
    ) -> tuple[float, tuple, int]:
        """Receives the time expected to play for this turn only.

        Returns `(best_score, best_action, actual_depth_reached)`.

        If the action score returned is `>= WIN_TRESHOLD` or `<= -WIN_TRESHOLD`, that means a
        garanteed win (positive score) or loss (negative score) has been found, given the two
        players play perfectly. In that particular case, the number of moves to the terminal state
        is given by `MAX_EVAL - abs(score)`. Note that this means shorter paths to a win and longer
        paths to a loss are privileged.
        """
        # set deadline with a safety margin
        # use a tighter margin when timeout is small, because extra computation time becomes critical
        # and the slightly higher risk of getting timed out is worth it
        timeout_secs = max(timeout_secs - 0.5, min(0.95 * timeout_secs, timeout_secs - 0.01))
        timeout_secs = max(0.0, timeout_secs)
        self._deadline_secs = perf_counter() + timeout_secs

        # clear memory on a new game
        pieces_left: int = sum(state.pieces_o) + sum(state.pieces_x)
        if pieces_left > self._last_pieces_left:
            self.clear_memory()

        # age
        self._last_pieces_left = pieces_left
        self._age += 1

        # make a copy in case we mess things up (triggering a search timeout might leave the state mutated)
        cstate = CustomState(state.copy(), self.eval_state, self.eval_action)

        # opening book (ensure to not crash if moves are missing)
        ply: int = MAX_PLIES - pieces_left
        match ply:
            case 0:
                best_opener = self.opening_book[ply]
                if best_opener:
                    return best_opener  # type: ignore
            case 1:
                best_ply1 = self.opening_book[ply]
                if best_ply1:
                    key = get_ply1_key(state)
                    if key in best_ply1:
                        return best_ply1[key]  # type: ignore
            case 2:
                best_ply2 = self.opening_book[ply]
                if best_ply2:
                    key = cstate.freeze()
                    if key in best_ply2:
                        return best_ply2[key]  # type: ignore
            case _:
                pass

        # get root actions, quick return for trivial case
        root_actions = valid_actions(cstate)
        if len(root_actions) == 0:
            raise ValueError("No possible action")
        elif len(root_actions) == 1:
            return (0.0, root_actions[0], 0)

        # iterative deepening
        max_depth: int = min(depth_limit, MAX_PLIES)
        depth: int = 0
        best_score = float("-inf")
        best_action = None
        while depth < max_depth:
            depth += 1

            # explore this depth
            try:
                if best_action is None or best_score <= -WIN_TRESHOLD:
                    best_score, best_action = self._pvs_root(
                        cstate,
                        root_actions,
                        depth,
                        -(MAX_EVAL - 1.0),
                        (MAX_EVAL - 1.0),
                        best_action,
                    )  # use (MAX_EVAL - 1) to produce cutoffs on wins
                else:
                    best_score, best_action = self._aspiration_windows(
                        cstate, root_actions, depth, best_score, best_action
                    )
            except SearchTimeout:
                break

            # garanteed quickest win found (since we search with the smallest depth first)
            if best_score >= WIN_TRESHOLD:
                break

        if best_action is None:
            best_action = random.choice(root_actions)
        return (best_score, best_action, depth)

    def _aspiration_windows(
        self,
        cstate: CustomState,
        root_actions: list[tuple],
        depth: int,
        pv_score: float,
        pv_action: tuple,
    ) -> tuple[float, tuple]:
        """Try a small window around the pv score first, if it fails, retry with a wider window
        until success.

        Raises `SearchTimeout` exception if past deadline."""

        pp: float = self._last_pieces_left / MAX_PLIES  # percentage of pieces left
        window: float = pp * ASPIRATION_WINDOW_START + (1 - pp) * ASPIRATION_WINDOW_END

        alpha: float = pv_score - window
        beta: float = pv_score + window

        best_score: float = pv_score
        best_action: tuple = pv_action
        while best_score < WIN_TRESHOLD:
            best_score, best_action = self._pvs_root(
                cstate, root_actions, depth, alpha, beta, pv_action
            )

            # widen the window only in the direction of the failure
            # I found some success by slightly inceasing the other bound further as well
            # probably due to search instabilities
            if best_score <= alpha:
                alpha -= window  # fail low: widen window down
                beta += 1.0
            elif best_score >= beta:
                alpha -= 1.0
                beta += window  # fail high: widen window up
            else:
                break

            window *= 2.0

        return (best_score, best_action)

    def _pvs_root(
        self,
        cstate: CustomState,
        root_actions: list[tuple],
        depth: int,
        alpha: float,
        beta: float,
        pv_action: tuple | None,
    ) -> tuple[float, tuple]:
        """Receives root actions to avoid re-computing them each time.

        Raises `SearchTimeout` exception if past deadline."""

        self._init_timer()

        alpha_snapshot: float = alpha

        # ttable lookup
        lookup = self._ttable.lookup(cstate, depth, alpha, beta)
        if lookup is None:
            tt_action = None
        elif len(lookup) == 3:
            tt_action, alpha, beta = lookup
        else:
            return lookup  # hit deeper score

        # no depth cut off or RFP at the root

        # order root actions
        # root_actions is already sorted by previous searches
        # so an adaptive sort can take advantage of this to complete faster
        # which is the case for the current python 3.13 .sort() implementation :)
        # we might be tempted to not re-sort at all and always use depth 1 ordering then
        # but it's a bad idea, re-sorting with latest killers, counters & history is always stronger
        self._order_root_actions(cstate, root_actions, pv_action, tt_action)

        best_score = float("-inf")
        best_action: tuple = root_actions[0]
        my_turn: int = cstate.state.current_player
        for idx, action in enumerate(root_actions):
            undo_info = apply_action(cstate, action)

            # negate score depending on turn
            if my_turn != cstate.state.current_player:
                if is_terminal_state(cstate):
                    child_score: float = -terminal_score(cstate, 1)
                elif idx == 0:
                    # null windows: start with full search on first node (which is supposedly the best)
                    # then, search with null window on next nodes (supposing they are worse)
                    # if we were wrong then re-search with full window, this is rare enough to be beneficial
                    # the time gained by null windows outweights the time spent re-searching if move ordering is sufficiently good
                    child_score: float = -self._pvs_score(cstate, depth - 1, 1, -beta, -alpha)
                else:
                    child_score: float = -self._pvs_score(
                        cstate, depth - 1, 1, -alpha - 1.0, -alpha
                    )
                    if child_score > alpha and child_score < beta:
                        child_score: float = -self._pvs_score(cstate, depth - 1, 1, -beta, -alpha)
            else:
                if is_terminal_state(cstate):
                    child_score: float = terminal_score(cstate, 1)
                elif idx == 0:
                    child_score: float = self._pvs_score(cstate, depth - 1, 1, alpha, beta)
                else:
                    child_score: float = self._pvs_score(cstate, depth - 1, 1, alpha, alpha + 1.0)
                    if child_score > alpha and child_score < beta:
                        child_score: float = self._pvs_score(cstate, depth - 1, 1, alpha, beta)

            undo_action(cstate, action, undo_info)

            # ideally we should choose randomly when 2 actions have the same score
            # but for some reason doing that decreases strength greatly (not due to the slowness of calling the rng)
            # move generation probably yields better moves at the start, so we keep the first action encountered
            if child_score <= best_score:
                continue

            best_score = child_score
            best_action = action

            if child_score >= beta:
                # beta cut-off
                self._record_cutoff(root_actions, idx, depth, 0, my_turn, cstate.state.last_move)
                break

            alpha = max(alpha, child_score)

        # store search result in TTable
        if best_score >= beta:
            bound = LOWER_BOUND  # beta cut off
        elif best_score <= alpha_snapshot:
            bound = UPPER_BOUND
        else:
            bound = EXACT_BOUND
        self._ttable.store(cstate, depth, best_score, best_action, bound, self._age)

        return (best_score, best_action)

    def _pvs_score(
        self, cstate: CustomState, horizon_dist: int, root_dist: int, alpha: float, beta: float
    ) -> float:
        """Raises `SearchTimeout` exception if past deadline."""

        # time cut-off
        self._check_timer()

        alpha_snapshot: float = alpha

        # ttable lookup
        lookup = self._ttable.lookup(cstate, horizon_dist, alpha, beta)
        if lookup is None:
            tt_action = None
        elif len(lookup) == 3:
            tt_action, alpha, beta = lookup
        else:
            return lookup[0]  # only return score of deeper hit

        # depth cut-off
        if horizon_dist <= 0:
            return cstate.eval

        # reverse futility pruning (RFP) for nodes close to the leaves
        # if the eval beats beta by some margin, the node is too good already
        # about (forward) futility pruning: I tried it and it was worse
        if (
            horizon_dist <= RFP_START_DEPTH
            and cstate.eval > beta + RFP_DEPTH_MARGIN_COEF * horizon_dist
        ):
            return cstate.eval

        # order actions
        actions: list = valid_actions(cstate)
        n: int = len(actions)
        if n == 0:
            return 0.0  # no possible action (fallback to draw, terminal states should be handled before this)
        elif n <= MOVE_EXT_THRESHOLD and horizon_dist <= MOVE_EXT_MAX_DEPTH:
            # move extension, increase depth if only a few moves are possible
            # 2 reasons why it's good:
            # - the search without extension won't take long, so we have some free time to use
            # - we're on a variation with forced moves, so it's important to see the deeper outcome
            #   (it reduces horizon effect)
            horizon_dist += 1
        self._cheap_order_actions(cstate, actions, tt_action, root_dist)

        best_score = float("-inf")
        best_action: tuple = actions[0]
        my_turn: int = cstate.state.current_player
        lmr: int = 1  # late move depth reduction (needed later)
        lmr_count: int = INITIAL_LMR_COUNT
        for idx, action in enumerate(actions):
            # late move reduction (LMR)
            # late moves in the loop are supposedly worse, searching them will likely be less fruitful
            # so use a reduced depth on null windows past a certain number of moves
            if horizon_dist >= LMR_MIN_DEPTH and idx == lmr_count:
                lmr_count *= 2
                lmr = min(lmr + 1, horizon_dist)

            undo_info = apply_action(cstate, action)

            # negate score depending on turn
            if my_turn != cstate.state.current_player:
                if is_terminal_state(cstate):
                    child_score: float = -terminal_score(cstate, root_dist + 1)
                elif idx == 0:
                    # full window
                    child_score: float = -self._pvs_score(
                        cstate, horizon_dist - 1, root_dist + 1, -beta, -alpha
                    )
                else:
                    # null window + LMR
                    child_score: float = -self._pvs_score(
                        cstate, horizon_dist - lmr, root_dist + 1, -alpha - 1.0, -alpha
                    )
                    if child_score > alpha and child_score < beta:
                        child_score: float = -self._pvs_score(
                            cstate, horizon_dist - 1, root_dist + 1, -beta, -alpha
                        )
            else:
                if is_terminal_state(cstate):
                    child_score: float = terminal_score(cstate, root_dist + 1)
                elif idx == 0:
                    child_score: float = self._pvs_score(
                        cstate, horizon_dist - 1, root_dist + 1, alpha, beta
                    )
                else:
                    child_score: float = self._pvs_score(
                        cstate, horizon_dist - lmr, root_dist + 1, alpha, alpha + 1.0
                    )
                    if child_score > alpha and child_score < beta:
                        child_score: float = self._pvs_score(
                            cstate, horizon_dist - 1, root_dist + 1, alpha, beta
                        )

            undo_action(cstate, action, undo_info)

            if child_score <= best_score:
                continue

            best_score = child_score
            best_action = action

            if child_score >= beta:
                # beta cut-off
                self._record_cutoff(
                    actions, idx, horizon_dist, root_dist, my_turn, cstate.state.last_move
                )
                break

            alpha = max(alpha, child_score)

        # store search result in TTable
        if best_score >= beta:
            bound = LOWER_BOUND  # beta cut off
        elif best_score <= alpha_snapshot:
            bound = UPPER_BOUND
        else:
            bound = EXACT_BOUND
        self._ttable.store(cstate, horizon_dist, best_score, best_action, bound, self._age)

        return best_score

    def _rank_action(
        self, cstate: CustomState, action: tuple, hints: tuple, player_history: dict[tuple, float]
    ) -> float:
        """Hint ordering should be pv_action >= tt_action > killers > counters."""

        eval_score: float = cstate.eval + (self.eval_action)(cstate, action)
        if abs(eval_score) >= WIN_TRESHOLD:
            return eval_score

        for i, hint_action in enumerate(hints):
            if action == hint_action:
                return MAX_EVAL - 1 - i  # don't be above terminal score

        return EVAL_TO_HISTORY_COEF * eval_score + player_history.get(action, 0)

    def _cheap_rank_action(
        self, action: tuple, hints: tuple, player_history: dict[tuple, float]
    ) -> float:
        """Hint ordering should be pv_action >= tt_action > killers > counters."""
        for i, hint_action in enumerate(hints):
            if action == hint_action:
                return MAX_EVAL - 1 - i  # don't be above terminal score

        # cheap piece heuristic
        piece_row, piece_col = action[2]
        return EVAL_TO_HISTORY_COEF * GRID_VALUE[piece_row][piece_col] + player_history.get(
            action, 0
        )

    def _order_root_actions(
        self,
        cstate: CustomState,
        actions: list[tuple],
        pv_action: tuple | None,
        tt_action: tuple | None,
    ):
        if len(actions) <= 1:
            return

        state = cstate.state
        player: int = state.current_player

        killer: tuple | None = self._killers[0]
        counter: tuple | None = self._counters[player].get(state.last_move, None)  # type: ignore

        hints = (pv_action, tt_action, killer, counter)
        player_history: dict[tuple, float] = self._history[player]

        # sorting by cached key is not worth the overhead
        key_fn = lambda action: self._rank_action(cstate, action, hints, player_history)
        actions.sort(key=key_fn, reverse=True)

    def _cheap_order_actions(
        self, cstate: CustomState, actions: list[tuple], tt_action: tuple | None, root_dist: int
    ):
        if len(actions) <= 1:
            return

        state = cstate.state
        player: int = state.current_player

        killer: tuple | None = self._killers[root_dist]
        counter: tuple | None = self._counters[player].get(state.last_move, None)  # type: ignore

        hints = (tt_action, killer, counter)
        player_history: dict[tuple, float] = self._history[player]

        # sorting by cached key is not worth the overhead
        key_fn = lambda action: self._cheap_rank_action(action, hints, player_history)
        actions.sort(key=key_fn, reverse=True)
