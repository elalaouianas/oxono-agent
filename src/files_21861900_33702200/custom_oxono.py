from oxono import Game, State
from files_21861900_33702200.zobrist import ZOBRIST_PIECES_KEYS, ZOBRIST_TOTEM_KEYS

MAX_PLIES = 32  # 32 pieces


class CustomState:
    def __init__(self, state: State, eval_state=lambda _c: 0.0, eval_action=lambda _c, _a: 0.0):
        """Wraps a custom state on top of the provided Oxono State that adds incremental Zobrist
        hashing and incremental evaluation. It uses the provided state in place and doesn't make a copy.

        `eval_state` and `eval_action` must be consistent, meaning that for any given state and any
        valid action in that state:
        `self.eval + (eval_action)(cstate, action)`
        and
        `(eval_state)(cstate_with_action_applied)`
        must give the same result.
        """

        self.state: State = state  # composition over inheritance because OOP is shit

        # initialize Zobrist hash
        self.zhash: int = 0
        for r in range(6):
            row = state.board[r]
            for c in range(6):
                if row[c] is None:
                    continue

                totem, color = row[c]  # type: ignore
                totem = totem.upper()  # Bruh moment
                self.zhash ^= ZOBRIST_PIECES_KEYS[totem][color][6 * r + c]

        self.zhash ^= ZOBRIST_TOTEM_KEYS["O"][6 * state.totem_O[0] + state.totem_O[1]]
        self.zhash ^= ZOBRIST_TOTEM_KEYS["X"][6 * state.totem_X[0] + state.totem_X[1]]

        # initial eval must be done manually, since we don't have action history
        self.eval_state = eval_state
        self.eval_action = eval_action
        self.eval: float = (eval_state)(
            self
        )  # eval is always from the perspective of the player to move

    def freeze(self) -> tuple:
        """Turns `self` into an immutable, hashable type."""
        state: State = self.state
        return (
            tuple(tuple(row) for row in state.board),
            state.totem_O,
            state.totem_X,
            #
            # in a regular game (with 8,8 pieces for each player), these are redundant with the
            # above. These can still be kept to remain perfectly compatible with the original oxono
            # State in case a game with different pieces count is encountered somehow
            # (this doesn't affect performance much).
            # /!\ `freeze` is also used as a key for the opening book, so it must be updated if this is changed
            # state.current_player,
            # tuple(state.pieces_x),
            # tuple(state.pieces_o),
        )

    def __eq__(self, value: object) -> bool:
        if not isinstance(value, CustomState) or self.zhash != value.zhash:
            return False

        return self.freeze() == value.freeze()

    def __hash__(self) -> int:
        raise NotImplementedError(
            "Hash cannot be implemented for `CustomState` because it's mutable, use `self.zhash`"
        )

    def copy(self) -> "CustomState":
        """Return a deep copy of this hashable state."""
        return CustomState(self.state.copy(), self.eval_state, self.eval_action)


# Function below are copied from oxono.py for now, but we can maybe optimize them
# We use module level functions for less overhead


def valid_actions(cstate: CustomState) -> list[tuple[str, tuple[int, int], tuple[int, int]]]:
    """Return all legal actions available to the current player."""
    state: State = cstate.state

    ###
    all_actions = []
    board = state.board

    # Totem O
    if state.pieces_o[state.current_player] > 0:
        other_totem = state.totem_X
        for r, c in Game._totems_actions(state, "O"):
            placable = False
            for dr, dc in [(1, 0), (0, 1), (-1, 0), (0, -1)]:
                nr, nc = r + dr, c + dc  # type: ignore
                if not ((0 <= nr < 6) and (0 <= nc < 6)):  # If outside
                    continue
                if (board[nr][nc] is not None) or (
                    nr,
                    nc,
                ) == other_totem:  # If not free
                    continue
                placable = placable or True
                all_actions.append(("O", (r, c), (nr, nc)))
            if not placable:
                for nr in range(0, 6):
                    for nc in range(0, 6):
                        if (
                            (board[nr][nc] is not None)
                            or (nr, nc) == (r, c)
                            or (nr, nc) == other_totem
                        ):  # If not free
                            continue
                        all_actions.append(("O", (r, c), (nr, nc)))

    # Totem X
    if state.pieces_x[state.current_player] > 0:
        other_totem = state.totem_O
        for r, c in Game._totems_actions(state, "X"):
            placable = False
            for dr, dc in [(1, 0), (0, 1), (-1, 0), (0, -1)]:
                nr, nc = r + dr, c + dc  # type: ignore
                if not ((0 <= nr < 6) and (0 <= nc < 6)):  # If outside
                    continue
                if (board[nr][nc] is not None) or (
                    nr,
                    nc,
                ) == other_totem:  # If not free
                    continue
                placable = placable or True
                all_actions.append(("X", (r, c), (nr, nc)))
            if not placable:
                for nr in range(0, 6):
                    for nc in range(0, 6):
                        if (
                            (board[nr][nc] is not None)
                            or (nr, nc) == (r, c)
                            or (nr, nc) == other_totem
                        ):  # If not free
                            continue
                        all_actions.append(("X", (r, c), (nr, nc)))

    return all_actions
    ###


def apply_action(
    cstate: CustomState, action: tuple[str, tuple[int, int], tuple[int, int]]
) -> tuple[tuple[int, int], tuple[int, int] | None]:
    """Apply an action to the state, mutating it in place.

    Since the action type we're given `(totem, totem_dest, piece_pos)` doesn't hold the totem
    source position and the last move and because we need this information to undo the move,
    this information is returned by this function. When undoing an action later on, the caller
    must pass the given `undo_info` along the corresponding action.
    """
    # update eval
    cstate.eval += (cstate.eval_action)(cstate, action)

    state: State = cstate.state
    totem, totem_dest, piece_pos = action

    # undo info
    totem_src: tuple[int, int] = state.totem_O if totem == "O" else state.totem_X
    last_move: tuple[int, int] | None = state.last_move

    # update zhash
    cstate.zhash ^= ZOBRIST_TOTEM_KEYS[totem][6 * totem_src[0] + totem_src[1]]
    cstate.zhash ^= ZOBRIST_TOTEM_KEYS[totem][6 * totem_dest[0] + totem_dest[1]]
    cstate.zhash ^= ZOBRIST_PIECES_KEYS[totem][state.current_player][
        6 * piece_pos[0] + piece_pos[1]
    ]

    ###
    if totem == "O":
        state.totem_O = totem_dest
    else:
        state.totem_X = totem_dest
    state.board[piece_pos[0]][piece_pos[1]] = (
        "o" if totem == "O" else "x",
        state.current_player,
    )

    if totem == "O":
        state.pieces_o[state.current_player] -= 1
    else:
        state.pieces_x[state.current_player] -= 1

    state.last_move = piece_pos

    if state.pieces_o[1 - state.current_player] > 0 or state.pieces_x[1 - state.current_player] > 0:
        state.current_player = 1 - state.current_player
        cstate.eval = -cstate.eval  # negate eval for opponent
    ###

    return totem_src, last_move


def undo_action(
    cstate: CustomState,
    action: tuple[str, tuple[int, int], tuple[int, int]],
    undo_info: tuple[tuple[int, int], tuple[int, int] | None],
):
    """Undo the provided action."""

    state: State = cstate.state
    totem, totem_dest, piece_pos = action
    totem_src, last_move = undo_info

    # flip turn, assume placed piece is not None
    state.last_move = last_move
    if state.current_player != state.board[piece_pos[0]][piece_pos[1]][1]:  # type: ignore
        state.current_player = state.board[piece_pos[0]][piece_pos[1]][1]  # type: ignore
        cstate.eval = -cstate.eval  # negate opponent eval

    # update zhash
    cstate.zhash ^= ZOBRIST_PIECES_KEYS[totem][state.current_player][
        6 * piece_pos[0] + piece_pos[1]
    ]
    cstate.zhash ^= ZOBRIST_TOTEM_KEYS[totem][6 * totem_dest[0] + totem_dest[1]]
    cstate.zhash ^= ZOBRIST_TOTEM_KEYS[totem][6 * totem_src[0] + totem_src[1]]

    # revert piece (first in case it's at the last totem pos), then revert totem
    state.board[piece_pos[0]][piece_pos[1]] = None
    if totem == "O":
        state.pieces_o[state.current_player] += 1
        state.totem_O = totem_src
    else:
        state.pieces_x[state.current_player] += 1
        state.totem_X = totem_src

    # update eval
    cstate.eval -= (cstate.eval_action)(cstate, action)


def is_terminal_state(cstate: CustomState) -> bool:
    """Return True if the game is over.

    The game ends in two situations:
      - A player has formed a winning alignment with their last piece.
      - All 32 pieces have been placed with no winner (draw)."""
    state: State = cstate.state
    ###
    if Game._last_piece_won(state):
        return True

    if state.pieces_o == [0, 0] and state.pieces_x == [
        0,
        0,
    ]:  # No one can move anymore -> Draw
        return True

    return False
    ###


def state_utility(cstate: CustomState, player: int) -> int:
    """Return the utility of a terminal state for the given player.

    Should only be called once is_terminal() returns True.
    """
    state: State = cstate.state
    ###
    if Game._last_piece_won(state):
        if player == (1 - state.current_player):
            return 1
        else:
            return -1
    return 0
    ###
