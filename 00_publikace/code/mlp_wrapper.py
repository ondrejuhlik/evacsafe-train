
from sklearn.base import BaseEstimator, RegressorMixin
from sklearn.neural_network import MLPRegressor

class MLPWithDynamicLayers(BaseEstimator, RegressorMixin):
    def __init__(
        self,
        n_layers=2,
        n1=256, n2=128, n3=64, n4=32,
        activation="relu",
        solver="adam",
        learning_rate="constant",
        learning_rate_init=1e-3,
        alpha=1e-6,
        batch_size=64,
        max_iter=500,
        random_state=None,
        early_stopping=True,
        validation_fraction=0.1,
        n_iter_no_change=20,
        tol=1e-4,
    ):
        self.n_layers = n_layers
        self.n1 = n1
        self.n2 = n2
        self.n3 = n3
        self.n4 = n4
        self.activation = activation
        self.solver = solver
        self.learning_rate = learning_rate
        self.learning_rate_init = learning_rate_init
        self.alpha = alpha
        self.batch_size = batch_size
        self.max_iter = max_iter
        self.random_state = random_state
        self.early_stopping = early_stopping
        self.validation_fraction = validation_fraction
        self.n_iter_no_change = n_iter_no_change
        self.tol = tol
        self.model_ = None

    def _make_hidden(self):
        sizes = [self.n1, self.n2, self.n3, self.n4]
        n = max(1, min(4, int(self.n_layers)))
        return tuple(int(s) for s in sizes[:n])

    def fit(self, X, y):
        self.model_ = MLPRegressor(
            hidden_layer_sizes=self._make_hidden(),
            activation=self.activation,
            solver=self.solver,
            learning_rate=self.learning_rate,
            learning_rate_init=self.learning_rate_init,
            alpha=self.alpha,
            batch_size=self.batch_size,
            max_iter=self.max_iter,
            random_state=self.random_state,
            early_stopping=self.early_stopping,
            validation_fraction=self.validation_fraction,
            n_iter_no_change=self.n_iter_no_change,
            tol=self.tol,
        )
        self.model_.fit(X, y)
        self.n_iter_ = getattr(self.model_, "n_iter_", None)
        return self

    def predict(self, X):
        return self.model_.predict(X)
