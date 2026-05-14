from files_21861900_33702200.custom_oxono import (
    CustomState,
    apply_action,
    undo_action,
    valid_actions,
)
from oxono import State
from utils import read_games_lib

import unittest
import random

N_SAMPLES = 100


def get_random_states():
    cstates: list[CustomState] = []
    full_actions: list[tuple] = []

    state = State()
    cstate = CustomState(state)
    for _ in range(4):
        # 4 moves -> we get to append the empty board + 3 non-terminal positions
        cp: CustomState = cstate.copy()

        action = random.choice(valid_actions(cstate))
        undo_info = apply_action(cstate, action)

        cstates.append(cp)
        full_actions.append((action, undo_info))

    return cstates, full_actions


def get_states_from_steps(steps):
    cstates: list[CustomState] = []
    full_actions: list[tuple] = []

    state = State()
    cstate = CustomState(state)
    for action, _ in steps:
        # game cannot be terminal here
        cp: CustomState = cstate.copy()

        undo_info = apply_action(cstate, action)

        cstates.append(cp)
        full_actions.append((action, undo_info))

    return cstates, full_actions


class CustomOxonoTest(unittest.TestCase):
    """This class tests that the undo method of custom_oxono undoes moves correctly."""

    def _test_single_action_undo(
        self, cstate: CustomState, expected_cstate: CustomState, leading_action, totem_src
    ):
        """This mutates `cstate` in place so be careful when not passing a copy."""
        original_cstate: CustomState = cstate.copy()

        undo_action(cstate, leading_action, totem_src)

        self.assertEqual(
            cstate,
            expected_cstate,
            "undoing an action doesn't lead to the previous state as expected",
        )

        apply_action(cstate, leading_action)
        self.assertEqual(
            cstate,
            original_cstate,
            "undoing an action then applying it back doesn't lead to the original state as expected",
        )

    def _test_undo_consistency(self, cstates: list[CustomState], full_actions: list[tuple]):
        self.assertEqual(len(cstates), len(full_actions))

        # test single undos
        for idx in range(1, len(cstates)):
            action, totem_src = full_actions[idx - 1]
            self._test_single_action_undo(
                cstates[idx].copy(),
                cstates[idx - 1].copy(),
                action,
                totem_src,
            )

        # test undoing the whole game
        cstate: CustomState = cstates[len(cstates) - 1].copy()
        for idx in reversed(range(1, len(cstates))):
            action, totem_src = full_actions[idx - 1]

            undo_action(cstate, action, totem_src)

            self.assertEqual(
                cstate,
                cstates[idx - 1],
                "undoing multiple actions doesn't lead to the previous states as expected",
            )

            cp = cstate.copy()
            apply_action(cp, action)
            self.assertEqual(
                cp,
                cstates[idx],
                "undoing multiple actions then applying them back doesn't lead to the original state as expected",
            )

    def test_undo_random_moves(self):
        """Test undo consistency on random moves."""
        for _ in range(N_SAMPLES):
            cstates, actions = get_random_states()
            self._test_undo_consistency(cstates, actions)

    def test_undo_games_lib(self):
        """Test undo consistency on games lib."""
        games = read_games_lib(N_SAMPLES)

        for _, steps in games:
            cstates, actions = get_states_from_steps(steps)
            self._test_undo_consistency(cstates, actions)


if __name__ == "__main__":
    unittest.main()
