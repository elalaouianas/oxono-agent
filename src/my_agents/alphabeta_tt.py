from agent import Agent
from files_21861900_33702200.alphabeta_tt import AlphaBetaSearcher


class AlphaBetaTTAgent(Agent):
    def __init__(self, player):
        super().__init__(player)
        self.searcher = AlphaBetaSearcher(player)

    def act(self, state, remaining_time):
        return self.searcher.choose_action(state, remaining_time)
