from agent import Agent
from oxono import Game
from files_21861900_33702200.mcts import MCTSSearcher


class MCTSAgent(Agent):
    def __init__(self, player):
        super().__init__(player)
        self.searcher = MCTSSearcher(player)

    def act(self, state, remaining_time):
        return self.searcher.choose_action(state, remaining_time)
