import unittest
import random

from files_21861900_33702200 import evaluate
from files_21861900_33702200.custom_oxono import (
    CustomState,
    apply_action,
    valid_actions,
    undo_action,
)
from oxono import State
from utils import read_games_lib

N_SAMPLES = 100


class IncEvalConsistencyTest(unittest.TestCase):
    """This class runs differents tests to ensure that incremental evaluations function in
    `evaluate.py` are consistent."""

    def random_inc_eval_consistency_test(self, eval_state, eval_action):
        """Test on random moves."""
        for _ in range(N_SAMPLES):
            _state = State()
            cstate = CustomState(_state, eval_state, eval_action)

            for _ in range(4):
                # 4 moves -> we get to eval the empty board + 3 non-terminal positions
                action = random.choice(valid_actions(cstate))
                full_eval = (eval_state)(cstate)
                self.assertAlmostEqual(
                    full_eval,
                    cstate.eval,
                    msg=f"inc eval '{eval_action.__name__}' is not consistent",
                )
                undo_info = apply_action(cstate, action)
                undo_action(cstate, action, undo_info)
                full_eval = (eval_state)(cstate)
                self.assertAlmostEqual(
                    full_eval,
                    cstate.eval,
                    msg=f"inc eval '{eval_action.__name__}' is not consistent",
                )
                apply_action(cstate, action)

    def inc_eval_consistency_test_games_lib(self, eval_state, eval_action):
        """Test on games lib."""
        games = read_games_lib(N_SAMPLES)

        for _, steps in games:
            _state = State()
            cstate = CustomState(_state, eval_state, eval_action)

            for action, _ in steps:
                # game cannot be terminal here
                full_eval = (eval_state)(cstate)
                self.assertAlmostEqual(
                    full_eval,
                    cstate.eval,
                    msg=f"inc eval '{eval_action.__name__}' is not consistent",
                )
                undo_info = apply_action(cstate, action)
                undo_action(cstate, action, undo_info)
                full_eval = (eval_state)(cstate)
                self.assertAlmostEqual(
                    full_eval,
                    cstate.eval,
                    msg=f"inc eval '{eval_action.__name__}' is not consistent",
                )
                apply_action(cstate, action)

    def test_inc_eval_consistency_evaluate_v1(self):
        eval_state = evaluate.evaluate_v1
        eval_action = evaluate.inc_evaluate_v1
        self.inc_eval_consistency_test_games_lib(eval_state, eval_action)
        self.random_inc_eval_consistency_test(eval_state, eval_action)

    def test_inc_eval_consistency_evaluate_v3(self):
        eval_state = evaluate.evaluate_v3
        eval_action = evaluate.inc_evaluate_v3
        self.inc_eval_consistency_test_games_lib(eval_state, eval_action)
        self.random_inc_eval_consistency_test(eval_state, eval_action)

    def test_inc_eval_consistency_cases_value_v1(self):
        eval_state = evaluate.cases_value_v1
        eval_action = evaluate.inc_cases_value_v1
        self.inc_eval_consistency_test_games_lib(eval_state, eval_action)
        self.random_inc_eval_consistency_test(eval_state, eval_action)

    def test_inc_eval_consistency_remaining_pieces(self):
        eval_state = evaluate.remaining_pieces
        eval_action = evaluate.inc_remaining_pieces
        self.inc_eval_consistency_test_games_lib(eval_state, eval_action)
        self.random_inc_eval_consistency_test(eval_state, eval_action)

    def test_inc_eval_consistency_asym_threats(self):
        eval_state = evaluate.asym_threats
        eval_action = evaluate.inc_asym_threats
        self.inc_eval_consistency_test_games_lib(eval_state, eval_action)
        self.random_inc_eval_consistency_test(eval_state, eval_action)


if __name__ == "__main__":
    unittest.main()
