from oxono import Game, State
from utils import read_games_lib
from files_21861900_33702200.custom_oxono import CustomState, apply_action, undo_action

from time import perf_counter

N_SAMPLES = 100


def regular_apply():
    games = read_games_lib(N_SAMPLES)
    sum_time: float = 0.0

    for _, steps in games:
        state = State()

        for action, _ in steps:
            start: float = perf_counter()
            child: State = state.copy()
            Game.apply(child, action)
            elapsed: float = perf_counter() - start
            sum_time += elapsed

            Game.apply(state, action)

    print(f"Total regular apply time: {sum_time}s")


def custom_apply():
    games = read_games_lib(N_SAMPLES)
    sum_time: float = 0.0

    for _, steps in games:
        _state = State()
        cstate = CustomState(_state)

        for action, _ in steps:
            start: float = perf_counter()
            undo_info = apply_action(cstate, action)
            undo_action(cstate, action, undo_info)
            elapsed: float = perf_counter() - start
            sum_time += elapsed

            apply_action(cstate, action)

    print(f"Total custom apply time: {sum_time}s")


# run from `src` folder with `py -m bench.custom_state`
if __name__ == "__main__":
    regular_apply()
    custom_apply()
