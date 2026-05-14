from pathlib import Path
import os


def read_game_log(path_to_file):
    """Reads the game log at the given path and returns `(time_limit, steps)` for this game."""
    path = Path(path_to_file)
    with path.open("r", encoding="utf-8") as f:
        lines = f.readlines()
        time_limit = float(lines[0].strip())
        steps = []
        for line in lines[1:]:
            line = line.strip()
            if "exception" in line:
                steps.append("exception")
            elif "invalid" in line:
                steps.append("invalid")
            else:
                action_str = line[:21]
                remaining_time_str = line[22:]
                action = eval(action_str)
                remaining_time = float(remaining_time_str)
                steps.append((action, remaining_time))
        return time_limit, steps


def read_games_lib(n=0):
    """Returns the list of the first `n` games logs in the `games_lib` folder.
    If `n == 0`, returns every game."""
    GAMES_LIB_DIR = "games_lib"

    files = os.listdir(GAMES_LIB_DIR)
    if n == 0:
        n = len(files)

    games = []
    for file_name in files:
        file_path = os.path.join(GAMES_LIB_DIR, file_name)
        if not os.path.isfile(file_path):
            continue

        game = read_game_log(file_path)
        games.append(game)
        if len(games) >= n:
            break

    return games
