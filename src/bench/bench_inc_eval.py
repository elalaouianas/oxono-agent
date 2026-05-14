from files_21861900_33702200 import evaluate
from files_21861900_33702200.custom_oxono import CustomState, apply_action
from oxono import State
from utils import read_games_lib

from time import perf_counter

N_SAMPLES = 100


def bench_eval(eval_state, eval_action):
    games = read_games_lib(N_SAMPLES)

    n_evals = 0
    sum_time = 0

    for _, steps in games:
        cstate = CustomState(State(), eval_state, eval_action)

        for action, _ in steps:
            print(f"benched {n_evals} evals", end="\r")

            start = perf_counter()
            _eval = cstate.eval + (eval_action)(cstate, action)
            sum_time += perf_counter() - start
            n_evals += 1

            apply_action(cstate, action)

    print(f"Avg '{eval_state.__name__}' time: {sum_time / n_evals}s")


# run from `src` folder with `py -m bench.bench_inc_eval`
if __name__ == "__main__":
    bench_eval(evaluate.evaluate_v1, evaluate.inc_evaluate_v1)
    bench_eval(evaluate.evaluate_v3, evaluate.inc_evaluate_v3)
