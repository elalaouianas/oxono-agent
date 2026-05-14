from files_21861900_33702200.opening_book.opening_book import get_ply1_key, read_ply0_book
from files_21861900_33702200.pvs import PVSSearcher
from files_21861900_33702200.ttable import TT_LIST_2GB_SAFE_CAP
from files_21861900_33702200.custom_oxono import MAX_PLIES, CustomState
from files_21861900_33702200 import evaluate
from oxono import Game, State
from pathlib import Path
from time import strftime

# Everything in this script is saved as tmp to not alter previous results automatically
LOG_PATH = Path(__file__).with_name("result_tmp.log")


def save_best_ply0_move(
    searcher: PVSSearcher, ply_timeout_secs: float, calculated_plies: list
) -> tuple[float, tuple, int]:
    state = State()

    print("calculating... (ply 0)")
    search_res = searcher.best_action(state.copy(), MAX_PLIES, ply_timeout_secs)

    save_path = Path(__file__).with_name("ply0_tmp.txt")
    save_path.write_text(str(search_res), encoding="utf-8")
    print(f"result saved to {save_path}")

    calculated_plies.append(0)
    return search_res


def save_best_ply1_move(
    searcher: PVSSearcher, ply_timeout_secs: float, calculated_plies: list
) -> dict:
    state = State()
    actions = Game.actions(state)
    responses = {}

    print("calculating... (ply 1)")
    for action in actions:
        child: State = state.copy()
        Game.apply(child, action)

        search_res = searcher.best_action(child, MAX_PLIES, ply_timeout_secs / len(actions))

        key = get_ply1_key(child)
        responses[key] = search_res

    save_path = Path(__file__).with_name("ply1_tmp.txt")
    save_path.write_text(str(responses), encoding="utf-8")
    print(f"result saved to {save_path}")

    calculated_plies.append(1)
    return responses


def save_best_ply2_move(
    searcher: PVSSearcher, ply_timeout_secs: float, calculated_plies: list
) -> dict:
    """Ply 0 must already be calculated."""
    ply0_book = read_ply0_book()
    if ply0_book is None:
        raise RuntimeError("Ply 0 book is not available")

    state = State()

    # assume we play with the opening book (for our even moves)
    Game.apply(state, ply0_book[1])

    actions = Game.actions(state)
    responses = {}

    print("calculating... (ply 2)")
    for action in actions:
        child: State = state.copy()
        Game.apply(child, action)

        search_res = searcher.best_action(child, MAX_PLIES, ply_timeout_secs / len(actions))

        # use frozen state as key
        key = CustomState(child).freeze()
        responses[key] = search_res

    save_path = Path(__file__).with_name("ply2_tmp.txt")
    save_path.write_text(str(responses), encoding="utf-8")
    print(f"result saved to {save_path}")

    calculated_plies.append(2)
    return responses


# run from `src` folder with `py -m files_21861900_33702200.opening_book.move_calc`
if __name__ == "__main__":
    tt_size = 16 * TT_LIST_2GB_SAFE_CAP  # will consume up to 24gb of ram (keep some safety margin)
    ply_timeout_secs = 8 * 60 * 60  # 8 hours

    # keep searcher globally to reuse memory (ttable, ...)
    searcher = PVSSearcher(
        tt_size, evaluate.evaluate_v3, evaluate.inc_evaluate_v3, opening_book=False
    )
    calculated_plies = []

    # COMMENT-OUT LINES if you don't want to re-calculate a ply
    save_best_ply0_move(searcher, ply_timeout_secs, calculated_plies)
    #save_best_ply1_move(searcher, ply_timeout_secs, calculated_plies)
    #save_best_ply2_move(searcher, ply_timeout_secs, calculated_plies)

    result: str = (
        f"timestamp: {strftime('%Y-%m-%d %H:%M:%S')}\n"
        f"timeout_secs: {ply_timeout_secs}\n"
        f"tt_size: {tt_size}\n"
        f"calculated plies: {calculated_plies}\n"
    )
    LOG_PATH.write_text(result, encoding="utf-8")
    print(f"result log saved to {LOG_PATH}")
