import unittest
import random

from files_21861900_33702200 import evaluate
from files_21861900_33702200.custom_oxono import CustomState
from oxono import State, Game
from utils import read_games_lib
import itertools

N_SAMPLES = 100


class ZeroSumEvaluateTest(unittest.TestCase):
    """This class runs differents tests to ensure that evaluations function in `evaluate.py` respect
    the zero sum property,
    meaning: `evaluation from player A perspective == -(evaluation from player B perspective)`."""

    def random_zero_sum_test(self, eval_state):
        """Test on random moves."""
        for _ in range(N_SAMPLES):
            _state = State()
            cstate = CustomState(_state)

            for _ in range(4):
                # 4 moves -> we get to eval the empty board + 3 non-terminal positions
                eval0 = (eval_state)(cstate)
                cstate.state.current_player = 1 - cstate.state.current_player  # flip turn
                eval1 = (eval_state)(cstate)
                cstate.state.current_player = 1 - cstate.state.current_player  # flip turn back
                self.assertEqual(
                    eval0, -eval1, f"eval function '{eval_state.__name__}' is not antisymmetric"
                )

                action = random.choice(Game.actions(cstate.state))
                Game.apply(cstate.state, action)

    def zero_sum_test_games_lib(self, eval_state):
        """Test on games lib."""
        games = read_games_lib(N_SAMPLES)

        for _, steps in games:
            _state = State()
            cstate = CustomState(_state)

            for action, _ in steps:
                # game cannot be terminal here
                eval0 = (eval_state)(cstate)
                cstate.state.current_player = 1 - cstate.state.current_player  # flip turn
                eval1 = (eval_state)(cstate)
                cstate.state.current_player = 1 - cstate.state.current_player  # flip turn back
                self.assertEqual(
                    eval0, -eval1, f"eval function '{eval_state.__name__}' is not antisymmetric"
                )

                Game.apply(cstate.state, action)

    def test_zero_sum_evaluate_v1(self):
        eval_state = evaluate.evaluate_v1
        self.zero_sum_test_games_lib(eval_state)
        self.random_zero_sum_test(eval_state)

    def test_zero_sum_evaluate_v2(self):
        eval_state = evaluate.evaluate_v2
        self.zero_sum_test_games_lib(eval_state)
        self.random_zero_sum_test(eval_state)

    def test_zero_sum_evaluate_v3(self):
        eval_state = evaluate.evaluate_v3
        self.zero_sum_test_games_lib(eval_state)
        self.random_zero_sum_test(eval_state)

    def test_zero_sum_evaluate_v4(self):
        eval_state = evaluate.evaluate_v4
        self.zero_sum_test_games_lib(eval_state)
        self.random_zero_sum_test(eval_state)

    def test_zero_sum_case_value_v1(self):
        eval_state = evaluate.cases_value_v1
        self.zero_sum_test_games_lib(eval_state)
        self.random_zero_sum_test(eval_state)

    def test_zero_sum_evaluate_window4(self):
        eval_state = evaluate.evaluate_window4
        self.zero_sum_test_games_lib(eval_state)
        self.random_zero_sum_test(eval_state)

    def test_zero_sum_asym_threats(self):
        eval_state = evaluate.asym_threats
        self.zero_sum_test_games_lib(eval_state)
        self.random_zero_sum_test(eval_state)

    def test_zero_sum_remaining_pieces(self):
        eval_state = evaluate.remaining_pieces
        self.zero_sum_test_games_lib(eval_state)
        self.random_zero_sum_test(eval_state)

    def test_zero_sum_evaluate_anas(self):
        eval_state = evaluate.evaluate_anas
        self.zero_sum_test_games_lib(eval_state)
        self.random_zero_sum_test(eval_state)

    def test_asym_threats_pattern_symmetry(self):
        pieces = (None, ("o", 0), ("o", 1), ("x", 0), ("x", 1))
        for line in itertools.product(pieces, repeat=4):
            score0: float = evaluate._asym_threat_window_score(line, 0)
            score1: float = evaluate._asym_threat_window_score(line, 1)
            rev = (line[3], line[2], line[1], line[0])
            self.assertEqual(score0, evaluate._asym_threat_window_score(rev, 0))
            self.assertEqual(score1, evaluate._asym_threat_window_score(rev, 1))
            self.assertEqual(score0, -score1)


if __name__ == "__main__":
    unittest.main()
