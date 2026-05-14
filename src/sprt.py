# This is a modified version based on `manager.py`

from oxono import Game, State
from manager import AgentProcess, find_agent_class
from utils import read_games_lib

from pathlib import Path
import argparse
import math
import os
import random
from concurrent import futures


EPS = 1e-6  # math float tolerance to avoid math.log domain error


class SPRTManager:
    """
    Orchestrates one or more Oxono games between two agents.

    Each agent runs in an isolated subprocess, so crashes, infinite loops, and
    third-party libraries cannot interfere with the manager or with each other.
    Agent files are validated at construction time, so errors are caught before
    any game is launched.

    Parameters
    ----------
    agent_files : list[str]
        A list of exactly two filenames (e.g. ["my_agent.py", "random_agent.py"]).
        Each file must be located in the current working directory and contain a
        class that extends Agent.
    time_limit : int
        Total number of seconds each player has for the entire game (default: 300).
    """

    def __init__(self, agent_files, time_limit=300):
        self.agent_files = agent_files
        self.time_limit = time_limit

        for agent_file in self.agent_files:
            if find_agent_class(agent_file) is None:
                raise ValueError(f"No Agent subclass found in {agent_file}.")

        self.agent_0 = AgentProcess(self.agent_files[0], 0)
        self.agent_1 = AgentProcess(self.agent_files[1], 1)

    def shutdown(self):
        self.agent_0.shutdown()
        self.agent_1.shutdown()

    def __del__(self):
        self.shutdown()

    def play_opening(self, opening_actions, path_to_file=None):
        """
        Run a single game to the end from the given opening state and return the result.

        Each player's subprocess is kept between games for better performance.
        If a player times out, raises an exception, or returns an illegal action,
        they immediately lose.

        Parameters
        ----------
        state : State
            opening state of the game.
        path_to_file : str, optional
            Path to a log file where the game will be recorded. The file is
            created along with any missing parent directories. If None, no log
            is written.

        Returns
        -------
        tuple[int, int]
            A (utility_p0, utility_p1) pair.
        """

        path = None
        if path_to_file:
            path = Path(path_to_file)
            path.parent.mkdir(parents=True, exist_ok=True)
            with path.open("w", encoding="utf-8") as f:
                f.write(f"{self.time_limit}\n")

        remaining_times: list[float] = [self.time_limit, self.time_limit]

        # play opening moves
        state = State()
        for action in opening_actions:
            if action not in Game.actions(state):
                raise ValueError(f"Incorrect opening actions: {opening_actions}")

            Game.apply(state, action)

            if path:
                with path.open("a", encoding="utf-8") as f:
                    f.write(f"{action}, {self.time_limit}\n")

        # play game
        result = None
        try:
            while not Game.is_terminal(state) and all(t > 0 for t in remaining_times):
                current = Game.to_move(state)
                agent = self.agent_0 if current == 0 else self.agent_1

                try:
                    action, elapsed = agent.get_action(state.copy(), remaining_times[current])
                    remaining_times[current] -= elapsed
                except TimeoutError:
                    print(f"agent {self.agent_files[current]} timed out")
                    if path:
                        with path.open("a", encoding="utf-8") as f:
                            f.write("timeout\n")
                    result = (-1, 1) if current == 0 else (1, -1)
                    break
                except RuntimeError as e:
                    print(f"agent {self.agent_files[current]} raised: {e}")
                    if path:
                        with path.open("a", encoding="utf-8") as f:
                            f.write("exception\n")
                    result = (-1, 1) if current == 0 else (1, -1)
                    break
                except BrokenPipeError:
                    # re-create process if it was left hanging from a previous game
                    agent.shutdown()
                    agent = AgentProcess(self.agent_files[current], current)
                    if current == 0:
                        self.agent_0 = agent
                    else:
                        self.agent_1 = agent
                    continue

                if action not in Game.actions(state):
                    print(f"agent {self.agent_files[current]} returned an invalid action: {action}")
                    if path:
                        with path.open("a", encoding="utf-8") as f:
                            f.write("invalid\n")
                    result = (-1, 1) if Game.to_move(state) == 0 else (1, -1)
                    break

                Game.apply(state, action)

                if path:
                    with path.open("a", encoding="utf-8") as f:
                        f.write(f"{action}, {remaining_times[current]}\n")

            if result is None:
                if remaining_times[0] <= 0:
                    result = (-1, 1)
                elif remaining_times[1] <= 0:
                    result = (1, -1)
                else:
                    result = Game.utility(state, 0), Game.utility(state, 1)

        finally:
            pass

        return result


ELO_SCALING_FACTOR = 400


def elo_diff_to_pw(elo_diff):
    """Returns the winning probability of player 1 against player 0
    assuming player 1 has `elo_diff` more elo than player 0."""
    return 1 / (1 + 10 ** (-elo_diff / ELO_SCALING_FACTOR))


def pw_to_elo_diff(pw):
    """Returns the elo difference between player 1 and player 0
    assuming player 1 has `pw` winning probability over player 0.
    This is the inverse of `elo_diff_to_pw`."""
    pw = max(EPS, min(1 - EPS, pw))  # avoid math.log domain error
    return ELO_SCALING_FACTOR * math.log10(pw / (1 - pw))


def read_openings():
    """Returns the list of openings written in files in the `games_lib` folder."""
    games = read_games_lib()

    openings = []
    for _, steps in games:
        if len(steps) < 4:
            continue

        # play only the first 4 moves of the opening
        actions = [action for (action, _) in steps[0:4]]
        openings.append(actions)

    if len(openings) == 0:
        print("No opening found for SPRT")
        openings.append([])  # fallback
    return openings


def play_opening_task(args: tuple[SPRTManager, list, str | None, bool]):
    manager, opening, log_path, flip = args
    w, l = manager.play_opening(opening, path_to_file=log_path)
    if flip:
        return (l, w)
    else:
        return (w, l)


def print_sprt_summary(results: dict, hyp_elo_diff: float, agent0: str, agent1: str):
    wins_p0 = results[(1, -1)]
    wins_p1 = results[(-1, 1)]
    draws = results[(0, 0)]

    n_games = wins_p0 + wins_p1 + draws
    n_rounds = n_games // 2

    p0_pw = wins_p0 / n_games
    p1_pw = wins_p1 / n_games
    pdraw = draws / n_games

    print(f"\n=== Summary over {n_rounds} round(s) ({n_games} game(s)) ===")
    print(f"  {agent0:<20} wins: {wins_p0:>4}  ({100 * p0_pw:.1f}%)")
    print(f"  {agent1:<20} wins: {wins_p1:>4}  ({100 * p1_pw:.1f}%)")
    print(f"  Draws:                     {draws:>4}  ({100 * pdraw:.1f}%)")

    (best_pw, best_agent) = (p1_pw, agent1) if p1_pw > p0_pw else (p0_pw, agent0)

    estimated_elo_diff: float = pw_to_elo_diff(best_pw + 0.5 * pdraw)
    if estimated_elo_diff >= hyp_elo_diff:
        print(f"  Estimated elo difference: {estimated_elo_diff:.0f} in favor of '{best_agent}'")
    else:
        print(f"  Estimated elo difference: under {hyp_elo_diff:.0f}")


def sprt(
    max_rounds: int,
    agent0,
    agent1,
    time_limit: int,
    elo_diff: float,
    p_value: float,
    log_dir: str | None,
):
    """Sequential Probability Ratio Test."""

    if p_value <= EPS or p_value >= 1 - EPS:
        raise ValueError("`p_value` must be between 0 and 1")

    p0 = max(EPS, min(1 - EPS, elo_diff_to_pw(0)))  # null hypothesis
    p1 = max(EPS, min(1 - EPS, elo_diff_to_pw(elo_diff)))  # alt hypothesis
    bound0 = math.log(p_value / (1 - p_value))  # `llr <= bound0` -> accept null hypothesis
    bound1 = math.log((1 - p_value) / p_value)  # `llr >= bound1` -> accept alt hypothesis

    results = {(1, -1): 0, (-1, 1): 0, (0, 0): 0}
    accept_alt_hypothesis: bool | None = None

    openings = read_openings()

    # set up multiple managers to play games in paralel
    cpu_count = os.process_cpu_count()
    if cpu_count is None or cpu_count == 0:
        cpu_count = 1
    managers = [
        (
            SPRTManager(agent_files=[agent0, agent1], time_limit=time_limit),
            SPRTManager(agent_files=[agent1, agent0], time_limit=time_limit),
        )
        for _ in range(cpu_count)
    ]

    # catch KeyboardInterrupt because it would be a shame to discard intermediate results
    # after all the time spent :(((
    try:
        # a threadpool will actually make work in parallel, not blocked by Python GIL :)
        # because SPRTManager uses separate processes internally
        with futures.ThreadPoolExecutor(max_workers=cpu_count) as executor:

            # 1 round == 1+1 game where agents switch sides to prevent first move bias
            n_rounds = 0
            n_games = 0
            llr = 0  # log-likelihood ratio
            win_ll_p1 = math.log(p1 / p0)
            lose_ll_p1 = math.log((1 - p1) / (1 - p0))
            while n_rounds < max_rounds:
                print(f"SPRT: played {n_rounds} round(s)", end="\r")

                # process games by chunks of `cpu_count`
                # to keep parity between normal and flipped games
                tasks = []
                chunksize = min(cpu_count, max_rounds - n_rounds)
                for i, (manager, manager_flipped) in enumerate(managers[0:chunksize]):
                    opening = random.choice(openings)

                    log_path = os.path.join(log_dir, f"sprt_{n_rounds+i}.txt") if log_dir else None
                    log_path_flip = (
                        os.path.join(log_dir, f"sprt_{n_rounds+i}_flip.txt") if log_dir else None
                    )

                    fut = executor.submit(play_opening_task, (manager, opening, log_path, False))
                    fut_flipped = executor.submit(
                        play_opening_task, (manager_flipped, opening, log_path_flip, True)
                    )  # flip
                    tasks.append(fut)
                    tasks.append(fut_flipped)

                # process game results
                for res in futures.as_completed(tasks):
                    res = res.result()
                    results[res] = results[res] + 1
                    n_games += 1

                    # compute LLR
                    wins_p1 = results[(-1, 1)]
                    draws = results[(0, 0)]
                    score1 = wins_p1 + 0.5 * draws
                    llr = score1 * win_ll_p1 + (n_games - score1) * lose_ll_p1

                n_rounds += chunksize

                if llr <= bound0:
                    accept_alt_hypothesis = False
                    break
                elif llr >= bound1:
                    accept_alt_hypothesis = True
                    break
    except KeyboardInterrupt:
        print("Aborting test, don't mind all the errors...")
    finally:
        for manager, manager_flipped in managers:
            manager.shutdown()
            manager_flipped.shutdown()

        conf = 1 - p_value
        if accept_alt_hypothesis is None:
            print(f"Cannot confirm or infirm any hypothesis between '{agent1}' and '{agent0}'")
        elif accept_alt_hypothesis is True:
            if elo_diff > 0:
                print(
                    f"'{agent1}' has likely IMPROVED by more than {elo_diff} elo compared to '{agent0}' (confidence: {100*conf:.1f}%)"
                )
            else:
                print(
                    f"'{agent1}' has likely REGRESSED by more than {-elo_diff} elo compared to '{agent0}' (confidence: {100*conf:.1f}%)"
                )
        else:
            if elo_diff > 0:
                print(
                    f"'{agent1}' has likely NOT IMPROVED by more than {elo_diff} elo compared to '{agent0}' (confidence: {100*conf:.1f}%)"
                )
            else:
                print(
                    f"'{agent1}' has likely NOT REGRESSED by more than {-elo_diff} elo compared to '{agent0}' (confidence: {100*conf:.1f}%)"
                )

        # games summary
        print_sprt_summary(results, elo_diff, agent0, agent1)


if __name__ == "__main__":

    """
    Compare the strength of two agents from the command line with a sequential
    probability ratio test (SPRT) and print aggregated results.

    Usage
    -----
        python sprt.py [-n N] [-p0 FILE] [-p1 FILE] [-l DIR] [-t SECONDS]
                       [-e ELO] [-p PVAL]

    Arguments
    ---------
        -n  N           Max number of rounds allowed during testing.
                        Default: 10000.
        -p0 FILE        Python file for player 0 (reference).
                        Default: random_agent.py.
        -p1 FILE        Python file for player 1 (test subject).
                        Default: my_agent.py.
        -l  DIR         Directory where game logs are saved as sprt_0.txt,
                        sprt_1.txt, etc. Default: `None`.
                        THIS WILL GENERATE HUNDREDS OF FILES IF YOU DON'T LIMIT
                        MAX ROUNDS WITH THE -n ARGUMENT!
        -t  SECONDS     Time limit per player per game in seconds. Default: 300.
        -e  ELO         Difference in elo for the hypothesis testing, >0: test
                        for improvement, <0: test for regression (closer to 0:
                        slower test but more precise). Default: 50.
        -p  PVAL        Confidence interval for the test (% of tolerated false
                        positive and false negative, smaller = slower but more
                        reliable test). Default: 0.1 (10%).
    """

    parser = argparse.ArgumentParser(
        description="Compare the strength of two agents with a sequential probability ratio test (SPRT)"
    )
    parser.add_argument(
        "-n",
        type=int,
        default=10_000,
        help="Max number of rounds allowed during testing (default: 10000)",
    )
    parser.add_argument(
        "-p0",
        type=str,
        default="random_agent.py",
        help="First player file (default: random_agent.py)",
    )
    parser.add_argument(
        "-p1",
        type=str,
        default="my_agent.py",
        help="Second player file (default: my_agent.py)",
    )
    parser.add_argument(
        "-l",
        metavar="LOG_DIR",
        help="Log directory (default: `None`). THIS WILL GENERATE HUNDREDS OF FILES IF YOU DON'T LIMIT MAX ROUNDS WITH THE -n ARGUMENT!",
    )
    parser.add_argument(
        "-t", type=int, default=300, help="Time limit for each player (default: 300)"
    )
    parser.add_argument(
        "-e",
        metavar="ELO",
        type=float,
        default=50,
        help="Difference in elo for the hypothesis testing. >0: test for improvement, <0: test for regression (closer to 0: slower test but more precise, default: 50)",
    )
    parser.add_argument(
        "-p",
        metavar="PVAL",
        type=float,
        default=0.1,
        help="Confidence interval for the test (%% of tolerated false positive and false negative, smaller = slower but more reliable test, default: 0.1 (10%%)).",
    )
    args = parser.parse_args()

    sprt(args.n, args.p0, args.p1, args.t, args.e, args.p, args.l)
