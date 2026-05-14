from my_agents.pvs import PVSAgent
from my_agents.alphabeta_tt import AlphaBetaTTAgent
from oxono import State, Game
from utils import read_games_lib

from time import perf_counter

N_SAMPLES = 1


def bench_agent(agent_class):
    games = read_games_lib(N_SAMPLES)

    n_decisions = 0
    sum_time = 0

    for _, steps in games:
        state = State()
        agent = agent_class(0)  # player is irrelevant
        remaning_time = 999999999.9

        # cold run
        # _action = agent.act(state, remaning_time)

        for action, _ in steps:
            print(f"benched {n_decisions} decisions", end="\r")

            start = perf_counter()
            _action = agent.act(state, remaning_time)
            elapsed = perf_counter() - start
            remaning_time -= elapsed
            sum_time += elapsed
            n_decisions += 1

            Game.apply(state, action)

    print(f"Avg '{agent_class.__name__}' thinking time: {sum_time / n_decisions}s")


# run from `src` folder with `py -m bench.bench_agent`
if __name__ == "__main__":
    # /!\ when benchmarking an agent, ensure to use a fixed depth! (otherwise iterative deepening adapts
    # the amount of work dynamically, so you're not sure what you're actually measuring) /!\

    # cold run (discard)
    print("Cold runs:")
    #bench_agent(AlphaBetaTTAgent)
    bench_agent(PVSAgent)

    # hot run
    print("Hot runs:")
    #bench_agent(AlphaBetaTTAgent)
    bench_agent(PVSAgent)

