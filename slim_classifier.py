import numpy as np

from sklearn.base import BaseEstimator, ClassifierMixin
from sklearn.ensemble import RandomForestClassifier
from sklearn.neural_network import MLPClassifier


class SLIMClassifier(BaseEstimator, ClassifierMixin):

    def __init__(
        self,
        alpha=0.001,
        max_iter=1000,
        n_estimators=100,
        max_depth=None,
        min_samples_split=2,
        min_samples_leaf=1,
        hidden_layer_sizes=(100,),
        activation='relu',
        solver='adam',
        mlp_max_iter=200,
        random_state=42
    ):

        self.alpha = alpha
        self.max_iter = max_iter

        # Random Forest parameters
        self.n_estimators = n_estimators
        self.max_depth = max_depth
        self.min_samples_split = min_samples_split
        self.min_samples_leaf = min_samples_leaf

        # MLP parameters
        self.hidden_layer_sizes = hidden_layer_sizes
        self.activation = activation
        self.solver = solver
        self.mlp_max_iter = mlp_max_iter

        self.random_state = random_state

    # =========================================================
    # FIT
    # =========================================================
    def fit(self, X, y):

        X = np.asarray(X, dtype=float)
        y = np.asarray(y)

        # -----------------------------------------------------
        # Store classes
        # -----------------------------------------------------
        self.classes_ = np.unique(y)

        # -----------------------------------------------------
        # Train SLIM model for every class
        # -----------------------------------------------------
        self.slim_models_ = []

        for class_value in self.classes_:

            binary_y = (
                y == class_value
            ).astype(float)

            weights = self._train_slim(
                X,
                binary_y
            )

            self.slim_models_.append(
                weights
            )

        # -----------------------------------------------------
        # Generate SLIM features
        # -----------------------------------------------------
        slim_features = self._get_slim_features(X)

        # -----------------------------------------------------
        # Combine original features + SLIM features
        # -----------------------------------------------------
        X_combined = np.hstack(
            [
                X,
                slim_features
            ]
        )

        # =====================================================
        # RANDOM FOREST
        # =====================================================

        self.rf_model_ = RandomForestClassifier(

            n_estimators=self.n_estimators,

            max_depth=self.max_depth,

            min_samples_split=self.min_samples_split,

            min_samples_leaf=self.min_samples_leaf,

            random_state=self.random_state,

            n_jobs=-1
        )

        self.rf_model_.fit(
            X_combined,
            y
        )

        # =====================================================
        # MLP
        # =====================================================

        self.mlp_model_ = MLPClassifier(

            hidden_layer_sizes=self.hidden_layer_sizes,

            activation=self.activation,

            solver=self.solver,

            max_iter=self.mlp_max_iter,

            random_state=self.random_state
        )

        self.mlp_model_.fit(
            X_combined,
            y
        )

        return self

    # =========================================================
    # SLIM TRAINING
    # =========================================================
    def _train_slim(self, X, y):

        n_samples, n_features = X.shape

        # -----------------------------------------------------
        # Add intercept
        # -----------------------------------------------------
        X_aug = np.column_stack(
            [
                np.ones(n_samples),
                X
            ]
        )

        # -----------------------------------------------------
        # Initialize integer coefficients
        # -----------------------------------------------------
        weights = np.zeros(
            X_aug.shape[1],
            dtype=float
        )

        # -----------------------------------------------------
        # Sparse integer optimization
        # -----------------------------------------------------
        for iteration in range(
            self.max_iter
        ):

            old_weights = weights.copy()

            for j in range(
                X_aug.shape[1]
            ):

                X_j = X_aug[:, j]

                residual = (
                    y
                    - X_aug @ weights
                    + X_j * weights[j]
                )

                denominator = (
                    np.dot(
                        X_j,
                        X_j
                    )
                    + self.alpha
                )

                if denominator == 0:
                    continue

                coefficient = (
                    np.dot(
                        X_j,
                        residual
                    )
                    / denominator
                )

                # -------------------------------------------------
                # Integer coefficient
                # -------------------------------------------------
                coefficient = int(
                    np.round(
                        coefficient
                    )
                )

                # -------------------------------------------------
                # Sparsity constraint
                # -------------------------------------------------
                if abs(coefficient) <= 1:

                    coefficient = 0

                weights[j] = coefficient

            # -------------------------------------------------
            # Convergence
            # -------------------------------------------------
            if np.array_equal(
                old_weights,
                weights
            ):
                break

        return weights

    # =========================================================
    # GENERATE SLIM FEATURES
    # =========================================================
    def _get_slim_features(self, X):

        X = np.asarray(
            X,
            dtype=float
        )

        # -----------------------------------------------------
        # Add intercept
        # -----------------------------------------------------
        X_aug = np.column_stack(
            [
                np.ones(X.shape[0]),
                X
            ]
        )

        slim_features = []

        # -----------------------------------------------------
        # Generate score for each class
        # -----------------------------------------------------
        for weights in self.slim_models_:

            scores = (
                X_aug @ weights
            )

            slim_features.append(
                scores
            )

        return np.column_stack(
            slim_features
        )

    # =========================================================
    # GET COMBINED FEATURES
    # =========================================================
    def _get_combined_features(self, X):

        X = np.asarray(
            X,
            dtype=float
        )

        slim_features = (
            self._get_slim_features(X)
        )

        return np.hstack(
            [
                X,
                slim_features
            ]
        )

    # =========================================================
    # PREDICT
    # =========================================================
    def predict(self, X):

        X_combined = (
            self._get_combined_features(X)
        )

        # -----------------------------------------------------
        # Random Forest prediction
        # -----------------------------------------------------
        rf_prediction = (
            self.rf_model_.predict_proba(
                X_combined
            )
        )

        # -----------------------------------------------------
        # MLP prediction
        # -----------------------------------------------------
        mlp_prediction = (
            self.mlp_model_.predict_proba(
                X_combined
            )
        )

        # -----------------------------------------------------
        # Average RF + MLP probabilities
        # -----------------------------------------------------
        combined_probability = (
            rf_prediction + mlp_prediction
        ) / 2.0

        # -----------------------------------------------------
        # Final class
        # -----------------------------------------------------
        class_indices = np.argmax(
            combined_probability,
            axis=1
        )

        return self.classes_[
            class_indices
        ]

    # =========================================================
    # PREDICT PROBABILITY
    # =========================================================
    def predict_proba(self, X):

        X_combined = (
            self._get_combined_features(X)
        )

        # -----------------------------------------------------
        # Random Forest probability
        # -----------------------------------------------------
        rf_probability = (
            self.rf_model_.predict_proba(
                X_combined
            )
        )

        # -----------------------------------------------------
        # MLP probability
        # -----------------------------------------------------
        mlp_probability = (
            self.mlp_model_.predict_proba(
                X_combined
            )
        )

        # -----------------------------------------------------
        # Ensemble probability
        # -----------------------------------------------------
        combined_probability = (
            rf_probability + mlp_probability
        ) / 2.0

        return combined_probability

    # =========================================================
    # DECISION FUNCTION
    # =========================================================
    def decision_function(self, X):

        return self.predict_proba(X)