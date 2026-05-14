"""
This module contains every evaluation function for minimax.

Evaluations should ALWAYS return the score of the given state from the perspective of the PLAYER
TO MOVE. The score is interpreted differently depending on its range:

- `>= WIN_TRESHOLD`: the player to move already won.
- `0 < positive_guess < WIN_TRESHOLD`: the player to move is in an advantageous position.
- `0.`: draw.
- `-WIN_TRESHOLD < negative_guess < 0`: the player to move is in a disadvantageous position.
- `<= -WIN_TRESHOLD`: the player to move already lost.

Evaluation functions will never be called on terminal states, so it's not required to handle them
here.

The variant of minimax we use (negamax) only works with zero sum 2 player games, meaning that at
any point: `winning probability of player A == losing probability of player B`.
Evaluation functions SHOULD HAVE THE SAME PROPERTY, for a given state:
`evaluation from player A perspective == -(evaluation from player B perspective)`.

Incremental evaluations must be consistent with their regular counterpart, meaning that for any
given state and any valid action in that state:
`self.eval + (eval_action)(cstate, action)`
and
`(eval_state)(cstate_with_action_applied)`
must give the same result.
"""

from files_21861900_33702200.custom_oxono import CustomState

# This is useful to keep those values inside float 32 precision range
# in case we use numpy to speed up things later
WIN_TRESHOLD = float(2**16 - 1)  # value above this (included) are considered a win
MAX_EVAL = float(2**24 - 1)  # max int representable by a float 32 (24 mantissa bits)


def evaluate_v1(cstate: CustomState) -> float:
    return cases_value_v1(cstate) + 10.0 * remaining_pieces(cstate)


def inc_evaluate_v1(cstate: CustomState, action: tuple) -> float:
    """Incremental version of `evaluate_v1`."""
    return inc_cases_value_v1(cstate, action) + 10.0 * inc_remaining_pieces(cstate, action)


# slower and weaker than v1
def evaluate_v2(cstate: CustomState) -> float:
    return cases_value_v1(cstate) + evaluate_window4(cstate)


# smarter than v1 but slower, makes pvs stronger for time budget > 10sec
def evaluate_v3(cstate: CustomState) -> float:
    return cases_value_v1(cstate) + 3.0 * asym_threats(cstate) + 10.0 * remaining_pieces(cstate)


def inc_evaluate_v3(cstate: CustomState, action: tuple) -> float:
    """Incremental version of `evaluate_v3`."""
    return (
        inc_cases_value_v1(cstate, action)
        + 3.0 * inc_asym_threats(cstate, action)
        + 10.0 * inc_remaining_pieces(cstate, action)
    )


# todo: test incremental version against v3
def evaluate_v4(cstate: CustomState) -> float:
    return cases_value_v1(cstate) + 0.01 * evaluate_anas(cstate) + 10.0 * remaining_pieces(cstate)


###


GRID_VALUE = (
    (2.0, 3.0, 4.0, 4.0, 3.0, 2.0),
    (3.0, 4.0, 5.0, 5.0, 4.0, 3.0),
    (4.0, 5.0, 6.0, 6.0, 5.0, 4.0),
    (4.0, 5.0, 6.0, 6.0, 5.0, 4.0),
    (3.0, 4.0, 5.0, 5.0, 4.0, 3.0),
    (2.0, 3.0, 4.0, 4.0, 3.0, 2.0),
)


def cases_value_v1(cstate: CustomState) -> float:
    """Sum of the number of possible combinations of lines of 4 for each case.

    Idea: cases in the center with our color are worth more than cases at the edges of the board,
    because they allow to make more combinations of lines of 4.
    E.g.: with a corner piece -> only 2 different lines of 4 are achievable, whereas with a center
    piece -> 6 different lines of 4 are achievable."""
    board = cstate.state.board
    player: int = cstate.state.current_player

    score = 0.0
    for r in range(6):
        row = board[r]
        grid_row = GRID_VALUE[r]
        for c in range(6):
            if row[c] is None:
                continue

            if row[c][1] == player:  # type: ignore
                score += grid_row[c]
            else:
                score -= grid_row[c]

    return score


def inc_cases_value_v1(_cstate: CustomState, action: tuple) -> float:
    """Incremental version of `cases_value_v1`."""
    piece_row, piece_col = action[2]
    return GRID_VALUE[piece_row][piece_col]


def remaining_pieces(cstate: CustomState) -> float:
    """Running out of pieces for one of the symbol is often bad, because:

    - It halves our range of actions to a single totem compared to the opponent.
    - The opponent can now align pieces of this symbol, which we don't benefit from anymore (we
    can never win by this symbol again). Additionally, it's on a totem we CANNOT MOVE! (if it's
    isolated, the opponent might just be able to align 4 plain symbols without us to stop him)

    This heuristic aims avoid this situation by giving a lower score when we're running out of
    pieces of a certain symbol compared to the opponent (and a higher score in the opposite case).
    """
    state = cstate.state
    player: int = state.current_player
    opponent: int = 1 - player
    pieces_o: list[int] = state.pieces_o
    pieces_x: list[int] = state.pieces_x

    player_val = pieces_o[player] * pieces_x[player]
    player_val = (
        0.0 if player_val == 0 else player_val / (pieces_o[player] + pieces_x[player])
    )  # avoid divide by 0

    other_val = pieces_o[opponent] * pieces_x[opponent]
    other_val = (
        0.0 if other_val == 0 else other_val / (pieces_o[opponent] + pieces_x[opponent])
    )  # avoid divide by 0

    # think about it like `min(my_o, my_x) - min(other_o, other_x)` except this performs a bit better
    return 2.0 * (player_val - other_val)


def inc_remaining_pieces(cstate: CustomState, action: tuple) -> float:
    """Incremental version of `remaining_pieces`."""
    state = cstate.state
    player: int = state.current_player
    pieces_o: list[int] = state.pieces_o
    pieces_x: list[int] = state.pieces_x

    if action[0] == "O":
        new_prod = (pieces_o[player] - 1) * pieces_x[player]
    else:
        new_prod = pieces_o[player] * (pieces_x[player] - 1)
    new_prod = (
        0.0 if new_prod == 0 else new_prod / (pieces_o[player] + pieces_x[player] - 1)
    )  # avoid divide by 0

    return 2 * (
        new_prod - pieces_o[player] * pieces_x[player] / (pieces_o[player] + pieces_x[player])
    )


def asym_threats(cstate: CustomState) -> float:
    """An asymmetric threat is when we threaten to make a line with our color while it contains
    different symbols. This potential line becomes purely a burden for the opponent because he
    cannot use it to win anymore (not his color, different symbols), while we can (our color,
    symbols don't matter).

    Suppose those pieces are all pink `|O|X|O| |` then it's strong for pink because one move make
    him win, but the same move for black doesn't make him win, it just prevent pinks from winning,
    in contrary to `|O|O|O| |` where both player can win. So the first combination of pieces is
    stronger for pink and he should favor it.
    """
    board = cstate.state.board
    player = cstate.state.current_player

    score = 0.0

    # rows
    for row in board:
        score += _asym_threat_window_score(row[0:4], player)
        score += _asym_threat_window_score(row[1:5], player)
        score += _asym_threat_window_score(row[2:6], player)

    # columns
    for col_idx in range(6):
        col = (
            board[0][col_idx],
            board[1][col_idx],
            board[2][col_idx],
            board[3][col_idx],
            board[4][col_idx],
            board[5][col_idx],
        )
        score += _asym_threat_window_score(col[0:4], player)
        score += _asym_threat_window_score(col[1:5], player)
        score += _asym_threat_window_score(col[2:6], player)

    return score


def inc_asym_threats(cstate: CustomState, action: tuple) -> float:
    """Incremental version of `asym_threats`."""

    player = cstate.state.current_player
    board = cstate.state.board
    symbol, _totem_dest, (piece_row, piece_col) = action
    symbol: str = symbol.lower()  # Bruh moment

    inc = 0.0

    # row
    row = board[piece_row][:]
    inc -= _asym_threat_window_score(row[0:4], player)
    inc -= _asym_threat_window_score(row[1:5], player)
    inc -= _asym_threat_window_score(row[2:6], player)

    row[piece_col] = (symbol, player)
    inc += _asym_threat_window_score(row[0:4], player)
    inc += _asym_threat_window_score(row[1:5], player)
    inc += _asym_threat_window_score(row[2:6], player)

    # col
    col = [
        board[0][piece_col],
        board[1][piece_col],
        board[2][piece_col],
        board[3][piece_col],
        board[4][piece_col],
        board[5][piece_col],
    ]
    inc -= _asym_threat_window_score(col[0:4], player)
    inc -= _asym_threat_window_score(col[1:5], player)
    inc -= _asym_threat_window_score(col[2:6], player)

    col[piece_row] = (symbol, player)
    inc += _asym_threat_window_score(col[0:4], player)
    inc += _asym_threat_window_score(col[1:5], player)
    inc += _asym_threat_window_score(col[2:6], player)

    return inc  # next - current


# tree that outputs a score for a given pattern
# each piece must be of the same color to continue through the tree (see `asym_threats`)
# coefs are optimized
_ASYM_WEAK_TRIPLE_COEF = 1.2
_ASYM_STRONG_TRIPLE_COEF = 1.8
ASYM_THREAT_PATTERNS = {
    None: {
        None: {
            "o": {"x": 1.0},  # | | |O|X|
            "x": {"o": 1.0},  # | | |X|O|
        },
        "o": {
            None: {"x": 1.0},  # | |O| |X|
            "o": {"x": _ASYM_WEAK_TRIPLE_COEF},  # | |O|O|X|
            "x": {
                None: 1.0,  # | |O|X| |
                "o": _ASYM_STRONG_TRIPLE_COEF,  # | |O|X|O|
                "x": _ASYM_WEAK_TRIPLE_COEF,  # | |O|X|X|
            },
        },
        "x": {
            None: {
                "o": 1.0,  # | |X| |O|
            },
            "o": {
                None: 1.0,  # | |X|O| |
                "o": _ASYM_WEAK_TRIPLE_COEF,  # | |X|O|O|
                "x": _ASYM_STRONG_TRIPLE_COEF,  # | |X|O|X|
            },
            "x": {
                "o": _ASYM_WEAK_TRIPLE_COEF,  # | |X|X|O|
            },
        },
    },
    "o": {
        None: {
            None: {"x": 1.0},  # |O| | |X|
            "o": {"x": _ASYM_WEAK_TRIPLE_COEF},  # |O| |O|X|
            "x": {
                None: 1.0,  # |O| |X| |
                "o": _ASYM_STRONG_TRIPLE_COEF,  # |O| |X|O|
                "x": _ASYM_WEAK_TRIPLE_COEF,  # |O| |X|X|
            },
        },
        "o": {
            None: {"x": _ASYM_WEAK_TRIPLE_COEF},  # |O|O| |X|
            "o": {"o": MAX_EVAL, "x": MAX_EVAL},  # |O|O|O|.|
            "x": {None: _ASYM_WEAK_TRIPLE_COEF, "o": MAX_EVAL, "x": MAX_EVAL},  # |O|O|X|.|
        },
        "x": {
            None: {
                None: 1.0,  # |O|X| | |
                "o": _ASYM_STRONG_TRIPLE_COEF,  # |O|X| |O|
                "x": _ASYM_WEAK_TRIPLE_COEF,  # |O|X| |X|
            },
            "o": {None: _ASYM_STRONG_TRIPLE_COEF, "o": MAX_EVAL, "x": MAX_EVAL},  # |O|X|O|.|
            "x": {None: _ASYM_WEAK_TRIPLE_COEF, "o": MAX_EVAL, "x": MAX_EVAL},  # |O|X|X|.|
        },
    },
    "x": {
        None: {
            None: {"o": 1.0},  # |X| | |O|
            "o": {
                None: 1.0,  # |X| |O| |
                "o": _ASYM_WEAK_TRIPLE_COEF,  # |X| |O|O|
                "x": _ASYM_STRONG_TRIPLE_COEF,  # |X| |O|X|
            },
            "x": {
                "o": _ASYM_WEAK_TRIPLE_COEF,  # |X| |X|O|
            },
        },
        "o": {
            None: {
                None: 1.0,  # |X|O| | |
                "o": _ASYM_WEAK_TRIPLE_COEF,  # |X|O| |O|
                "x": _ASYM_STRONG_TRIPLE_COEF,  # |X|O| |X|
            },
            "o": {None: _ASYM_WEAK_TRIPLE_COEF, "o": MAX_EVAL, "x": MAX_EVAL},  # |X|O|O|.|
            "x": {None: _ASYM_STRONG_TRIPLE_COEF, "o": MAX_EVAL, "x": MAX_EVAL},  # |X|O|X|.|
        },
        "x": {
            None: {
                "o": _ASYM_WEAK_TRIPLE_COEF,  # |X|X| |O|
            },
            "o": {None: _ASYM_WEAK_TRIPLE_COEF, "o": MAX_EVAL, "x": MAX_EVAL},  # |X|X|O|.|
            "x": {"o": MAX_EVAL, "x": MAX_EVAL},  # |X|X|X|.|
        },
    },
}


def _asym_threat_window_score(line, player) -> float:
    """`line` must be made of 4 pieces."""

    line_color: int | None = None
    pattern = ASYM_THREAT_PATTERNS
    for piece in line:
        if piece is None:
            key = None
        else:
            symbol, color = piece
            if line_color is None:
                line_color = color
            elif color != line_color:
                return 0.0

            key = symbol

        # tree is pruned so key might not be part of it
        if key not in pattern:
            return 0.0
        pattern = pattern[key]
        if not isinstance(pattern, dict):
            # we hit a score, negate ennemy color to respect antisymmetric property
            return pattern if line_color == player else -pattern

    # we should always return from the loop if the pattern tree is built correcty
    raise ValueError("Pattern tree is built incorrectly")


def evaluate_anas(cstate: CustomState):
    state = cstate.state
    board = state.board
    player = state.current_player

    score = 0
    th = [0, 0]  # [my_threats, opp_threats]

    # single pass per row: positional + window scoring together
    for row, gvr in zip(board, GRID_VALUE):
        c0 = row[0]
        c1 = row[1]
        c2 = row[2]
        c3 = row[3]
        c4 = row[4]
        c5 = row[5]
        # positional
        if c0 is not None:
            score += gvr[0] if c0[1] == player else -gvr[0]
        if c1 is not None:
            score += gvr[1] if c1[1] == player else -gvr[1]
        if c2 is not None:
            score += gvr[2] if c2[1] == player else -gvr[2]
        if c3 is not None:
            score += gvr[3] if c3[1] == player else -gvr[3]
        if c4 is not None:
            score += gvr[4] if c4[1] == player else -gvr[4]
        if c5 is not None:
            score += gvr[5] if c5[1] == player else -gvr[5]
        # row windows
        score += _sw(c0, c1, c2, c3, player, th)
        score += _sw(c1, c2, c3, c4, player, th)
        score += _sw(c2, c3, c4, c5, player, th)

    # columns
    for c in range(6):
        c0 = board[0][c]
        c1 = board[1][c]
        c2 = board[2][c]
        c3 = board[3][c]
        c4 = board[4][c]
        c5 = board[5][c]
        score += _sw(c0, c1, c2, c3, player, th)
        score += _sw(c1, c2, c3, c4, player, th)
        score += _sw(c2, c3, c4, c5, player, th)

    if th[0] >= 2:
        score += 500
    if th[1] >= 2:
        score -= 500

    return score


def _sw(c0, c1, c2, c3, player, th):
    """Score a window of 4 cells. th is [my_threats, opp_threats] mutated in place."""
    my = 0
    op = 0
    emp = 0
    nx = 0
    no = 0
    xm = 0
    om = 0

    if c0 is not None:
        if c0[1] == player:
            my += 1
        else:
            op += 1
        if c0[0] == "x":
            nx += 1
            if c0[1] == player:
                xm += 1
        else:
            no += 1
            if c0[1] == player:
                om += 1
    else:
        emp += 1

    if c1 is not None:
        if c1[1] == player:
            my += 1
        else:
            op += 1
        if c1[0] == "x":
            nx += 1
            if c1[1] == player:
                xm += 1
        else:
            no += 1
            if c1[1] == player:
                om += 1
    else:
        emp += 1

    if c2 is not None:
        if c2[1] == player:
            my += 1
        else:
            op += 1
        if c2[0] == "x":
            nx += 1
            if c2[1] == player:
                xm += 1
        else:
            no += 1
            if c2[1] == player:
                om += 1
    else:
        emp += 1

    if c3 is not None:
        if c3[1] == player:
            my += 1
        else:
            op += 1
        if c3[0] == "x":
            nx += 1
            if c3[1] == player:
                xm += 1
        else:
            no += 1
            if c3[1] == player:
                om += 1
    else:
        emp += 1

    score = 0

    # color
    if op == 0 and my > 0:
        if my == 3:
            score = 200
            if emp == 1:
                th[0] += 1
        elif my == 2:
            score = 15
        else:
            score = 2
    elif my == 0 and op > 0:
        if op == 3:
            score = -200
            if emp == 1:
                th[1] += 1
        elif op == 2:
            score = -15
        else:
            score = -2

    # symbol
    if no == 0 and nx > 0:
        adv = 2 * xm - nx
        if nx == 3:
            score += adv * 150
            if emp == 1:
                if adv > 0:
                    th[0] += 1
                elif adv < 0:
                    th[1] += 1
        elif nx == 2:
            score += adv * 12
        elif nx == 1:
            score += adv * 2
    elif nx == 0 and no > 0:
        adv = 2 * om - no
        if no == 3:
            score += adv * 150
            if emp == 1:
                if adv > 0:
                    th[0] += 1
                elif adv < 0:
                    th[1] += 1
        elif no == 2:
            score += adv * 12
        elif no == 1:
            score += adv * 2

    return score


### --- GRAVEYARD --- ###
#
# Outclassed/outdated heuristics kept for testing purposes


def evaluate_window4(cstate: CustomState) -> float:
    state = cstate.state
    score = 0
    board = state.board
    player = state.current_player
    th = [0, 0]
    for r in range(6):
        row = board[r]
        score += _sw(row[0], row[1], row[2], row[3], player, th)
        score += _sw(row[1], row[2], row[3], row[4], player, th)
        score += _sw(row[2], row[3], row[4], row[5], player, th)
    for c in range(6):
        score += _sw(board[0][c], board[1][c], board[2][c], board[3][c], player, th)
        score += _sw(board[1][c], board[2][c], board[3][c], board[4][c], player, th)
        score += _sw(board[2][c], board[3][c], board[4][c], board[5][c], player, th)
    if th[0] >= 2:
        score += 500
    if th[1] >= 2:
        score -= 500
    return score
