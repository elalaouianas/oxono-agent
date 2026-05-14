from __future__ import annotations

from time import perf_counter

from oxono import Game, State
from files_21861900_33702200 import evaluate
from files_21861900_33702200.evaluate import MAX_EVAL, WIN_TRESHOLD


INF = MAX_EVAL + 1024.0

EXACT = 0
LOWERBOUND = 1
UPPERBOUND = 2

TT_MAX_SIZE = 1_000_000
MAX_DEPTH = 32
MAX_PLY = 40

_GRID_VALUE = evaluate.GRID_VALUE

# precomputed directions for the local win check.
_DIRECTIONS = ((0, 1), (1, 0))


def _evaluate_state(state: State) -> float:
    """Cheap positional evaluation from the side-to-move perspective."""
    board = state.board
    player = state.current_player
    score = 0.0
    for r in range(6):
        row = board[r]
        gvr = _GRID_VALUE[r]
        for c in range(6):
            cell = row[c]
            if cell is not None:
                if cell[1] == player:
                    score += gvr[c]
                else:
                    score -= gvr[c]
    return score


def _rng_stream(n: int, seed: int = 0x9E3779B97F4A7C15) -> list[int]:
    """Generate deterministic pseudo-random 64-bit values for Zobrist keys."""
    vals = []
    x = seed & 0xFFFFFFFFFFFFFFFF
    for _ in range(n):
        x ^= (x >> 12) & 0xFFFFFFFFFFFFFFFF
        x ^= (x << 25) & 0xFFFFFFFFFFFFFFFF
        x ^= (x >> 27) & 0xFFFFFFFFFFFFFFFF
        vals.append((x * 2685821657736338717) & 0xFFFFFFFFFFFFFFFF)
    return vals


_ZOBRIST = _rng_stream(36 * 4 + 36 + 36 + 2 + 9 * 4)
_CELL_KEYS = [tuple(_ZOBRIST[i * 4 : (i + 1) * 4]) for i in range(36)]
_TOTEM_O_KEYS = _ZOBRIST[144:180]
_TOTEM_X_KEYS = _ZOBRIST[180:216]
_TURN_KEYS = _ZOBRIST[216:218]
_PIECES_X0_KEYS = _ZOBRIST[218:227]
_PIECES_X1_KEYS = _ZOBRIST[227:236]
_PIECES_O0_KEYS = _ZOBRIST[236:245]
_PIECES_O1_KEYS = _ZOBRIST[245:254]


class SearchTimeout(Exception):
    pass


def hash_state(state: State) -> int:
    """Return the full Zobrist hash used as the transposition-table key."""
    h = _TURN_KEYS[state.current_player]
    h ^= _TOTEM_O_KEYS[state.totem_O[0] * 6 + state.totem_O[1]]
    h ^= _TOTEM_X_KEYS[state.totem_X[0] * 6 + state.totem_X[1]]
    h ^= _PIECES_X0_KEYS[state.pieces_x[0]]
    h ^= _PIECES_X1_KEYS[state.pieces_x[1]]
    h ^= _PIECES_O0_KEYS[state.pieces_o[0]]
    h ^= _PIECES_O1_KEYS[state.pieces_o[1]]
    board = state.board
    idx = 0
    for row in board:
        for cell in row:
            if cell is not None:
                if cell[0] == "x":
                    h ^= _CELL_KEYS[idx][cell[1] * 2]
                else:
                    h ^= _CELL_KEYS[idx][cell[1] * 2 + 1]
            idx += 1
    return h


def _hash_apply(h: int, state: State, action) -> int:
    """Update a state hash incrementally for a single action."""
    totem, totem_pos, piece_pos = action
    player = state.current_player

    if totem == "O":
        old_t = state.totem_O
        h ^= _TOTEM_O_KEYS[old_t[0] * 6 + old_t[1]]
        h ^= _TOTEM_O_KEYS[totem_pos[0] * 6 + totem_pos[1]]
        symbol = "o"
        pieces = state.pieces_o
    else:
        old_t = state.totem_X
        h ^= _TOTEM_X_KEYS[old_t[0] * 6 + old_t[1]]
        h ^= _TOTEM_X_KEYS[totem_pos[0] * 6 + totem_pos[1]]
        symbol = "x"
        pieces = state.pieces_x

    cidx = piece_pos[0] * 6 + piece_pos[1]
    if symbol == "x":
        h ^= _CELL_KEYS[cidx][player * 2]
    else:
        h ^= _CELL_KEYS[cidx][player * 2 + 1]

    old_count = pieces[player]
    if player == 0:
        keys = _PIECES_X0_KEYS if symbol == "x" else _PIECES_O0_KEYS
    else:
        keys = _PIECES_X1_KEYS if symbol == "x" else _PIECES_O1_KEYS
    h ^= keys[old_count]
    h ^= keys[old_count - 1]

    opp = 1 - player
    h ^= _TURN_KEYS[player]
    if state.pieces_o[opp] > 0 or state.pieces_x[opp] > 0:
        h ^= _TURN_KEYS[opp]
    else:
        h ^= _TURN_KEYS[player]

    return h


def _is_win_at(board, r, c) -> bool:
    """Check whether the piece at ``(r, c)`` completes a winning line."""
    cell = board[r][c]
    if cell is None:
        return False
    sym = cell[0]
    col = cell[1]
    for dr, dc in _DIRECTIONS:
        count_s = 1
        for sign in (1, -1):
            nr, nc = r + sign * dr, c + sign * dc
            while 0 <= nr < 6 and 0 <= nc < 6:
                other = board[nr][nc]
                if other is not None and other[0] == sym:
                    count_s += 1
                    nr += sign * dr
                    nc += sign * dc
                else:
                    break
        if count_s >= 4:
            return True
        count_c = 1
        for sign in (1, -1):
            nr, nc = r + sign * dr, c + sign * dc
            while 0 <= nr < 6 and 0 <= nc < 6:
                other = board[nr][nc]
                if other is not None and other[1] == col:
                    count_c += 1
                    nr += sign * dr
                    nc += sign * dc
                else:
                    break
        if count_c >= 4:
            return True
    return False


def _make_move(state: State, action):
    """Apply an action in place and return the information needed to undo it."""
    totem, totem_pos, piece_pos = action
    player = state.current_player

    if totem == "O":
        old_totem = state.totem_O
        state.totem_O = totem_pos
        symbol = "o"
        pieces = state.pieces_o
    else:
        old_totem = state.totem_X
        state.totem_X = totem_pos
        symbol = "x"
        pieces = state.pieces_x

    old_count = pieces[player]
    pieces[player] = old_count - 1
    state.board[piece_pos[0]][piece_pos[1]] = (symbol, player)
    old_last_move = state.last_move
    state.last_move = piece_pos

    opp = 1 - player
    if state.pieces_o[opp] > 0 or state.pieces_x[opp] > 0:
        state.current_player = opp
        player_changed = True
    else:
        player_changed = False

    return (totem, old_totem, piece_pos, player, old_last_move, old_count, pieces, player_changed)


def _unmake_move(state: State, undo):
    """Undo a move previously applied by :func:`_make_move`."""
    totem, old_totem, piece_pos, player, old_last_move, old_count, pieces, _player_changed = undo

    if totem == "O":
        state.totem_O = old_totem
    else:
        state.totem_X = old_totem

    state.board[piece_pos[0]][piece_pos[1]] = None
    pieces[player] = old_count
    state.current_player = player
    state.last_move = old_last_move


class AlphaBetaSearcher:
    __slots__ = (
        "player",
        "eval_function",
        "ttable",
        "history",
        "killers",
        "age",
        "deadline",
        "node_count",
        "last_completed_depth",
    )

    def __init__(self, player: int):
        self.player = player
        self.eval_function = _evaluate_state
        self.ttable: dict[int, tuple] = {}
        self.history: dict = {}
        self.killers: list[list] = [[None, None] for _ in range(MAX_PLY)]
        self.age = 0
        self.deadline = 0.0
        self.node_count = 0
        self.last_completed_depth = 0

    def choose_action(self, state: State, remaining_time: float):
        """Run iterative deepening and return the best action found in time."""
        # Reuse search information from previous moves when possible.
        self.age += 1
        self._prune_ttable()
        self._age_history()

        actions = Game.actions(state)
        if not actions:
            return None
        if len(actions) == 1:
            return actions[0]

        for action in actions:
            undo = _make_move(state, action)
            pr = action[2]
            won = _is_win_at(state.board, pr[0], pr[1])
            _unmake_move(state, undo)
            if won:
                return action

        fallback = self._quick_pick(state, actions)

        budget = self._allocate_time(state, remaining_time)
        safety_margin = min(0.5, max(0.05, remaining_time * 0.02))
        self.deadline = perf_counter() + max(0.001, budget - safety_margin)
        self.node_count = 0
        self.last_completed_depth = 0

        best_action = fallback
        best_score = -INF

        for depth in range(1, MAX_DEPTH + 1):
            if perf_counter() >= self.deadline:
                break

            try:
                if abs(best_score) >= WIN_TRESHOLD:
                    score, action = self._search_root(state, depth, -INF, INF, best_action)
                else:
                    score, action = self._aspiration_search(state, depth, best_score, best_action)
            except SearchTimeout:
                break

            best_score = score
            best_action = action
            self.last_completed_depth = depth

            if abs(score) >= WIN_TRESHOLD:
                break

        return best_action

    def _aspiration_search(self, state: State, depth: int, previous_score: float, pv_action):
        """Search around the previous score before falling back to a wide window."""
        if depth <= 1 or abs(previous_score) >= WIN_TRESHOLD:
            return self._search_root(state, depth, -INF, INF, pv_action)

        window = 80.0
        while True:
            alpha = max(-INF, previous_score - window)
            beta = min(INF, previous_score + window)
            score, action = self._search_root(state, depth, alpha, beta, pv_action)
            if alpha < score < beta:
                return score, action
            window *= 2.0

    def _search_root(self, state: State, depth: int, alpha: float, beta: float, pv_action):
        """Root negamax search with heavier move ordering."""
        state_hash = hash_state(state)
        entry = self.ttable.get(state_hash)
        tt_action = entry[3] if entry is not None else None

        actions = self._ordered_actions_root(state, tt_action, pv_action)
        if not actions:
            return 0.0, None
        best_action = actions[0]
        best_score = -INF
        alpha_orig = alpha
        beta_orig = beta

        for idx, action in enumerate(actions):
            self._check_time()
            child_hash = _hash_apply(state_hash, state, action)
            undo = _make_move(state, action)

            if idx == 0:
                score = -self._search(state, child_hash, depth - 1, 1, -beta, -alpha)
            else:
                score = -self._search(state, child_hash, depth - 1, 1, -alpha - 1.0, -alpha)
                if alpha < score < beta:
                    score = -self._search(state, child_hash, depth - 1, 1, -beta, -alpha)

            _unmake_move(state, undo)

            if score > best_score:
                best_score = score
                best_action = action

            if score > alpha:
                alpha = score

            if alpha >= beta:
                self._record_cutoff(action, depth, 0)
                break

        self._store_tt(state_hash, depth, best_score, alpha_orig, beta_orig, best_action)
        return best_score, best_action

    def _search(self, state: State, state_hash: int, depth: int, ply: int, alpha: float, beta: float) -> float:
        """Main negamax search with alpha-beta pruning and transposition reuse."""
        self.node_count += 1

        if (self.node_count & 511) == 0:
            if perf_counter() >= self.deadline:
                raise SearchTimeout

        lm = state.last_move
        if lm is not None and _is_win_at(state.board, lm[0], lm[1]):
            return -(MAX_EVAL - ply)

        if (
            state.pieces_x[0] == 0
            and state.pieces_x[1] == 0
            and state.pieces_o[0] == 0
            and state.pieces_o[1] == 0
        ):
            return 0.0

        if depth <= 0:
            return self.eval_function(state)

        alpha_orig = alpha
        beta_orig = beta
        entry = self.ttable.get(state_hash)
        tt_action = None
        if entry is not None:
            tt_action = entry[3]
            if entry[0] >= depth:
                tt_val = entry[1]
                tt_flag = entry[2]
                if tt_flag == EXACT:
                    return tt_val
                if tt_flag == LOWERBOUND:
                    if tt_val > alpha:
                        alpha = tt_val
                else:
                    if tt_val < beta:
                        beta = tt_val
                if alpha >= beta:
                    return tt_val

        actions = self._ordered_actions_internal(state, ply, tt_action)
        if not actions:
            return 0.0
        best_action = actions[0]
        best_score = -INF

        for idx, action in enumerate(actions):
            child_hash = _hash_apply(state_hash, state, action)
            undo = _make_move(state, action)

            if state.current_player != undo[3]:
                if idx == 0:
                    score = -self._search(state, child_hash, depth - 1, ply + 1, -beta, -alpha)
                else:
                    score = -self._search(state, child_hash, depth - 1, ply + 1, -alpha - 1.0, -alpha)
                    if alpha < score < beta:
                        score = -self._search(state, child_hash, depth - 1, ply + 1, -beta, -alpha)
            else:
                if idx == 0:
                    score = self._search(state, child_hash, depth - 1, ply + 1, alpha, beta)
                else:
                    score = self._search(state, child_hash, depth - 1, ply + 1, alpha, alpha + 1.0)
                    if alpha < score < beta:
                        score = self._search(state, child_hash, depth - 1, ply + 1, alpha, beta)

            _unmake_move(state, undo)

            if score > best_score:
                best_score = score
                best_action = action

            if score > alpha:
                alpha = score

            if alpha >= beta:
                self._record_cutoff(action, depth, ply)
                break

        self._store_tt(state_hash, depth, best_score, alpha_orig, beta_orig, best_action)
        return best_score

    def _ordered_actions_root(self, state: State, tt_action, pv_action):
        """Order root moves using more expensive scoring than internal nodes."""
        actions = Game.actions(state)
        if len(actions) <= 1:
            return actions

        eval_fn = self.eval_function
        hist = self.history
        killer_a, killer_b = self.killers[0]
        scored = []

        for action in actions:
            score = hist.get(action, 0)
            if action == pv_action:
                score += 40_000_000
            if action == tt_action:
                score += 30_000_000
            if action == killer_a:
                score += 20_000_000
            elif action == killer_b:
                score += 10_000_000

            undo = _make_move(state, action)
            pr = action[2]
            if _is_win_at(state.board, pr[0], pr[1]):
                score += 50_000_000
            else:
                child_score = eval_fn(state)
                if state.current_player != undo[3]:
                    child_score = -child_score
                score += int(128 * child_score)
            _unmake_move(state, undo)

            scored.append((score, action))

        scored.sort(key=lambda item: item[0], reverse=True)
        return [a for _, a in scored]

    def _ordered_actions_internal(self, state: State, ply: int, tt_action):
        """Order non-root moves with lightweight heuristics."""
        actions = Game.actions(state)
        n = len(actions)
        if n <= 1:
            return actions

        killer_slot = self.killers[min(ply, MAX_PLY - 1)]
        killer_a = killer_slot[0]
        killer_b = killer_slot[1]
        hist_get = self.history.get
        gv = _GRID_VALUE
        scored = [None] * n
        for i in range(n):
            action = actions[i]
            pr, pc = action[2]
            s = hist_get(action, 0) + gv[pr][pc] * 128
            if action == tt_action:
                s += 30_000_000
            if action == killer_a:
                s += 20_000_000
            elif action == killer_b:
                s += 10_000_000
            scored[i] = (-s, action)

        scored.sort()
        for i in range(n):
            actions[i] = scored[i][1]
        return actions

    def _quick_pick(self, state: State, actions):
        """Fast fallback: pick best action by eval only."""
        if not actions:
            return None
        eval_fn = self.eval_function
        best_score = -INF
        best_action = actions[0]
        for action in actions:
            undo = _make_move(state, action)
            pr = action[2]
            if _is_win_at(state.board, pr[0], pr[1]):
                _unmake_move(state, undo)
                return action
            score = eval_fn(state)
            if state.current_player != undo[3]:
                score = -score
            _unmake_move(state, undo)
            if score > best_score:
                best_score = score
                best_action = action
        return best_action

    def _record_cutoff(self, action, depth: int, ply: int):
        """Update killer and history heuristics after a beta cutoff."""
        slot = self.killers[min(ply, MAX_PLY - 1)]
        if slot[0] != action:
            slot[1] = slot[0]
            slot[0] = action
        self.history[action] = self.history.get(action, 0) + 4 * depth * depth

    def _store_tt(self, state_hash: int, depth: int, value: float, alpha_orig: float, beta_orig: float, best_action):
        """Store a search result in the transposition table."""
        flag = EXACT
        if value <= alpha_orig:
            flag = UPPERBOUND
        elif value >= beta_orig:
            flag = LOWERBOUND

        current = self.ttable.get(state_hash)
        if current is None or depth >= current[0] or current[4] != self.age:
            self.ttable[state_hash] = (depth, value, flag, best_action, self.age)

    def _check_time(self):
        """Raise ``SearchTimeout`` if the current time budget is exhausted."""
        if perf_counter() >= self.deadline:
            raise SearchTimeout

    def _allocate_time(self, state: State, remaining_time: float) -> float:
        """Allocate a move budget from the remaining game time."""
        my_pieces_left = state.pieces_x[self.player] + state.pieces_o[self.player]
        empty_cells = sum(cell is None for row in state.board for cell in row)

        base = remaining_time / max(1.0, my_pieces_left + 1.5)
        phase_boost = 1.0 + 0.35 * (1.0 - abs((empty_cells / 36.0) - 0.45))
        budget = base * phase_boost

        hard_cap = min(25.0, remaining_time * 0.12)

        if remaining_time < 2.0:
            budget = max(0.01, remaining_time * 0.18)
        elif remaining_time < 10.0:
            budget = min(budget, remaining_time * 0.14)
        else:
            budget = min(budget, remaining_time * 0.10, hard_cap)

        return max(0.01, budget)

    # slowly reduce old history scores
    # this keeps recent search info more important
    def _age_history(self):
        hist = self.history
        if not hist:
            return
        to_del = []
        for k in hist:
            hist[k] >>= 1
            if hist[k] == 0:
                to_del.append(k)
        for k in to_del:
            del hist[k]

    # keep the table size under control
    # keep recent entries first, otherwise clear and rebuild
    def _prune_ttable(self):
        if len(self.ttable) <= TT_MAX_SIZE:
            return
        min_age = self.age - 3
        self.ttable = {k: v for k, v in self.ttable.items() if v[4] >= min_age}
        if len(self.ttable) > TT_MAX_SIZE:
            self.ttable.clear()
