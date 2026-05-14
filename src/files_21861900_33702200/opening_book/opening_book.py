from pathlib import Path

from oxono import State


def read_ply0_book() -> tuple | None:
    ply0_path: Path = Path(__file__).with_name("ply0.txt")
    ply0_actions: str = ply0_path.read_text(encoding="utf-8")
    ply0_actions = eval(ply0_actions)

    # sanity checks
    if isinstance(ply0_actions, tuple) and len(ply0_actions) == 3:
        return ply0_actions
    else:
        return None


def read_ply1_book() -> dict | None:
    ply1_path: Path = Path(__file__).with_name("ply1.txt")
    ply1_actions: str = ply1_path.read_text(encoding="utf-8")
    ply1_actions = eval(ply1_actions)

    # sanity checks
    if isinstance(ply1_actions, dict):
        return ply1_actions
    else:
        return None


def read_ply2_book() -> dict | None:
    ply2_path: Path = Path(__file__).with_name(f"ply2.txt")
    ply2_actions: str = ply2_path.read_text(encoding="utf-8")
    ply2_actions = eval(ply2_actions)

    # sanity checks
    if isinstance(ply2_actions, dict):
        return ply2_actions
    else:
        return None


def get_ply1_key(state: State) -> tuple[tuple[int, int], tuple[int, int], tuple[int, int] | None]:
    # since there is only 1 previous action done (at ply0)
    # we only need the totems pos + last piece pos to fully identify the board
    # this is specific to this ply only
    return (state.totem_O, state.totem_X, state.last_move)
