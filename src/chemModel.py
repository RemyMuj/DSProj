### Imports ###
import numpy as np
import pandas as pd


### Generalized Baseline Chemistry Model ###
class chemModel:
    """
    Chemistry model: C * e^(-beta0 / (273.15 + T)) * (beta1 + R1)^p1 * ... * (betanr + Rnr)^pnr
    params = [C, beta0, (powers), (reactant intercepts)]
    nr = # of reactants so |params| = 2 + 2nr
    """

    ### Setup Model ###
    def __init__(self, nr: int, params: list = []):
        ## Set member variables
        self.nr = nr
        self.params = params
        assert nr > 0

        ## Setup default parameter values
        if not self.params:
            self.params = [1, 1]
            self.params.append([1] * nr)
            self.params.append([0] * nr)

    ### Prediction Function ###
    def predict(self, args):
        """
        args = [temperature in celsius, (reactant amounts)]
        """
        res = self.params[0] * np.exp(-self.params[1] / (args[0] + 273.15))
        for i in range(0, self.nr, step=2):
            res *= (self.params[i + 2] + args[int(i / 2)]) ** self.params[i + 3]
        return res

    ### Gradient Function ###
    def gradient(self, args):
        return 0

    ### Training Function ###
    def fit(self, data):
        return 0
