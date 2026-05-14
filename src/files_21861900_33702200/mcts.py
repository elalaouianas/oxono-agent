import math
import random
from time import perf_counter

from oxono import Game, State


C = 1.41  # exploration constant (sqrt(2))


class MCTSNode:
    __slots__ = ("state", "action", "parent", "children",
                 "wins", "visits", "untried_actions", "player")

    def __init__(self, state, action=None, parent=None):
        self.state = state
        self.action = action
        self.parent = parent
        self.children = []
        self.wins = 0.0
        self.visits = 0
        self.untried_actions = Game.actions(state)
        self.player = state.current_player

    def is_fully_expanded(self):
        return len(self.untried_actions) == 0

    def best_child(self, c=C):
        log_parent = math.log(self.visits)
        best = None
        best_val = -1.0
        for child in self.children:
            exploit = child.wins / child.visits
            explore = c * math.sqrt(log_parent / child.visits)
            val = exploit + explore
            if val > best_val:
                best_val = val
                best = child
        return best

    def best_action_child(self):
        # pick child with most visits (most robust)
        best = None
        best_visits = -1
        for child in self.children:
            if child.visits > best_visits:
                best_visits = child.visits
                best = child
        return best


class MCTSSearcher:
    def __init__(self, player):
        self.player = player

    def choose_action(self, state, remaining_time):
        actions = Game.actions(state)
        if len(actions) == 1:
            return actions[0]

        # check immediate wins
        for action in actions:
            child = state.copy()
            Game.apply(child, action)
            if Game.is_terminal(child):
                if Game.utility(child, state.current_player) == 1:
                    return action

        budget = self._allocate_time(state, remaining_time)
        deadline = perf_counter() + budget

        root = MCTSNode(state.copy())
        iterations = 0

        while perf_counter() < deadline:
            node = root

            # selection: walk down the tree picking best UCB child
            while node.is_fully_expanded() and len(node.children) > 0:
                node = node.best_child()

            # expansion: pick a random untried action
            if not node.is_fully_expanded():
                action = node.untried_actions.pop(
                    random.randint(0, len(node.untried_actions) - 1)
                )
                child_state = node.state.copy()
                Game.apply(child_state, action)
                child_node = MCTSNode(child_state, action, node)
                node.children.append(child_node)
                node = child_node

            # simulation: random playout
            result = self._simulate(node.state)

            # backpropagation
            while node is not None:
                node.visits += 1
                # win from the perspective of the node's parent player
                if node.parent is not None:
                    parent_player = node.parent.player
                else:
                    parent_player = root.player
                if result == parent_player:
                    node.wins += 1.0
                elif result == -1:  # draw
                    node.wins += 0.5
                node = node.parent

            iterations += 1

        best = root.best_action_child()
        return best.action

    def _simulate(self, state):
        sim = state.copy()
        while not Game.is_terminal(sim):
            actions = Game.actions(sim)
            action = random.choice(actions)
            Game.apply(sim, action)

        # return winner player index, or -1 for draw
        p0_util = Game.utility(sim, 0)
        if p0_util == 1:
            return 0
        elif p0_util == -1:
            return 1
        return -1

    def _allocate_time(self, state, remaining_time):
        my_pieces = state.pieces_x[self.player] + state.pieces_o[self.player]
        base = remaining_time / max(1.0, my_pieces + 1.5)

        if remaining_time < 2.0:
            return max(0.01, remaining_time * 0.15)
        elif remaining_time < 10.0:
            return min(base, remaining_time * 0.12)
        else:
            return min(base, remaining_time * 0.08, 20.0)