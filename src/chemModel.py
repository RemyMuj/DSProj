### Imports ###
import numpy as np
from scipy.optimize import minimize
from scipy.integrate import nquad


### Generalized Baseline Chemistry Model ###
class ChemModel:
    """
    Chemistry model: C * e^(-beta0 / (273.15 + T)) * (beta1 + R1)^p1 * ... * (betanr + Rnr)^pnr
    params = [C, beta0, (reactant intercepts), (powers)]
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
            self.params = self.params + ([0] * self.nr) + ([1] * self.nr)

    ### 1-Sample Production Rate Function ###
    def _deriv(self, args):
        """
        args = [temperature in celsius, (reactant amounts)]
        """
        res = self.params[0] * np.exp(-self.params[1] / (args[0] + 273.15))
        for i in range(0, self.nr):
            res *= (self.params[i + 2] + args[i + 1]) ** self.params[i + nr + 2]
        return res

    ### 1-Sample Prediction Function ###
    def _predict(self, args):
        """
        args = [temperature in celsius, (reactant amounts)]
        """
        amountBounds
        return nquad(self._deriv, [[], [], []])

    ### Full Prediction Function ###
    def predict(self, args):
        """
        args shape = (# of samples, 1 + # of reactants)
        1 row of args = [temperature in celsius, (reactant amounts)]
        """
        targetShape = (np.shape(args)[0], 1)
        return np.apply_along_axis(self._predict, 1, args).reshape(targetShape)

    ### Loss Function(s) ###
    def loss(self, args, val):
        """
        args shape = (# of samples, 1 + # of reactants)
        1 row of args = [temperature in celsius, (reactant amounts)]
        val = [(true response values per sample)]
        """
        pred = self.predict(args)
        return np.sum((val - pred) ** 2)

    ### Gradient Function ###
    def gradient(self, args, val, pred=np.nan):
        """
        args shape = (# of samples, 1 + # of reactants)
        1 row of args = [temperature in celsius, (reactant amounts)]
        val = [(true response values per sample)]
        """
        if np.isnan(pred):
            pred = self.predict(args)
        return (
            -2
            * pred
            * (val - pred)
            * (
                1 / self.params[0],
                -self.params[1],
                np.log(self.params[2] + args[:, 1]),
                np.log(self.params[4] + args[:, 2]),
                self.params[3] / (self.params[2] + args[:, 1]),
                self.params[5] / (self.params[4] + args[:, 2]),
            )
        )

    ### Training Function ###
    def fit(
        self, X, y, lr=1e-5, epochs=10, batch_size=64, verbose=False, valX=[], valy=[]
    ):
        """
        Training set: X, y should be (# samples, # predictors), (# samples)
        Validation set: valX, valy (empty by default)
        """
        n = np.shape(X)[0]
        nbatches = int(np.ceil(n / batch_size))
        lossHistory = []
        valLossHistory = []

        # Pre-loop reports
        if verbose:
            print(
                f"Using {'Stochastic' if batch_size == 1 else (f'Mini-Batch (Size {batch_size})' if batch_size < n else 'Batch')} Gradient Descent for {epochsTrained} epochs."
            )
            print(f"Learning rate = {lr:.5e}")
            print(f"Starting Loss = {self.loss(X, y):.5f}")
            if not valX:
                print(f"Starting Validation Loss = {self.loss(valX, valy):.5f}")

        # Training Loops
        for epoch in range(epochs):
            for b in range(nbatches):
                # Get Current Batch
                if (b + 1) * batch_size < n:
                    batchx = X[b * batch_size : (b + 1) * batch_size]
                    batchy = y[b * batch_size : (b + 1) * batch_size]
                else:
                    batchx = X[b * batch_size :]
                    batchy = y[b * batch_size :]

                # Perform Batch Update
                self.params -= lr * self.gradient(batchx, batchy)

            # Report Loss after each epoch
            lossHistory.append(self.loss(X, y))
            if not valX:
                valLossHistory.append(self.loss(valX, valy))

            if verbose:  # Post-epoch reports
                print(
                    f"  > Epoch {epoch + 1} Loss = {lossHistory[-1]}{f', Validation Loss = {valLossHistory[-1]}' if not valX else ''}"
                )

        # Finishing Reports
        if verbose:  # Finishing Reports
            print(
                f"{f'Completed {nbatches} batches, so' if nbatches > 1 else 'batch with'} {nbatches * epochs} total parameter update(s)."
            )
            print(f"Final loss = {lossHistory[-1]:.5f}")
            if not valX:
                print(f"Final Validation Loss = {valLossHistory[-1]:.5f}")

        # Return loss histories (excludes loss before epoch 1)
        return lossHistory, valLossHistory
