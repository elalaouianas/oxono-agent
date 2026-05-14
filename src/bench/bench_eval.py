from files_21861900_33702200 import evaluate
from files_21861900_33702200.custom_oxono import CustomState
from oxono import Game, State
from utils import read_games_lib

from time import perf_counter

N_SAMPLES = 100


def bench_eval(eval_state):
    games = read_games_lib(N_SAMPLES)

    n_evals = 0
    sum_time = 0

    for _, steps in games:
        cstate = CustomState(State())

        for action, _ in steps:
            print(f"benched {n_evals} evals", end="\r")

            start = perf_counter()
            _eval = (eval_state)(cstate)
            sum_time += perf_counter() - start
            n_evals += 1

            Game.apply(cstate.state, action)

    print(f"Avg '{eval_state.__name__}' time: {sum_time / n_evals}s")


# run from `src` folder with `py -m bench.bench_eval`
if __name__ == "__main__":
    bench_eval(evaluate.evaluate_v1)
    bench_eval(evaluate.evaluate_v2)
    bench_eval(evaluate.evaluate_v3)
    bench_eval(evaluate.evaluate_v4)
    bench_eval(evaluate.cases_value_v1)
    bench_eval(evaluate.evaluate_window4)
    bench_eval(evaluate.asym_threats)
    bench_eval(evaluate.evaluate_anas)
    bench_eval(evaluate.remaining_pieces)
