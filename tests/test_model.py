"""Tests for perceptron.layers.perceptron: the Perceptron model itself."""

import math

import pytest

from perceptron.core.activations import ActivationFunction
from perceptron.core.losses import LossFunction
from perceptron.core.optimizers import Optimizer
from perceptron.core.regularizers import Regularization
from perceptron.layers.perceptron import Perceptron


def _make_model(**overrides):
    defaults = {
        "num_inputs": 3,
        "learning_rate": 0.05,
        "activation": ActivationFunction.SIGMOID,
        "optimizer": Optimizer.SGD,
        "loss_function": LossFunction.MSE,
    }
    defaults.update(overrides)
    return Perceptron(**defaults)


# ---------------------------------------------------------------------------
# Initialization
# ---------------------------------------------------------------------------


class TestInitialization:
    def test_weight_shapes(self):
        model = Perceptron(num_inputs=5)
        assert len(model.weights) == 5
        assert isinstance(model.bias, float)

    def test_all_activations_instantiate(self):
        for act in ActivationFunction:
            if act is ActivationFunction.SOFTMAX:
                # Known gap: SOFTMAX is declared in the enum but no
                # softmax() implementation exists in activations.py, so
                # apply_activation raises ValueError for it.
                continue
            model = _make_model(activation=act)
            _, output = model.forward_pass([0.1, 0.2, 0.3], training=False)
            assert math.isfinite(output), f"{act.value} produced non-finite output"

    def test_softmax_enum_member_has_no_implementation(self):
        # Regression documentation: ActivationFunction.SOFTMAX is declared
        # but apply_activation raises, leaving the enum member unusable.
        from perceptron.core.activations import apply_activation

        with pytest.raises(ValueError, match="Unknown activation"):
            apply_activation(ActivationFunction.SOFTMAX, 1.0)

    def test_unknown_loss_raises_at_gradient_time(self):
        model = _make_model()
        model.loss_type = "mystery"
        with pytest.raises(ValueError, match="Unknown loss"):
            model.compute_gradients([0.1, 0.2, 0.3], 1.0, 0.5, 0.2)


# ---------------------------------------------------------------------------
# Forward pass, batch norm and dropout
# ---------------------------------------------------------------------------


class TestForwardPass:
    def test_gradient_signal_with_batch_norm(self):
        # Regression: batch normalization used to zero out the training
        # forward pass (sample stats equal the sample itself), so the
        # model could never learn with use_batch_norm=True.
        model = _make_model(use_batch_norm=True)
        pre, _ = model.forward_pass([1.0, 2.0, 3.0], training=True)
        assert abs(pre) > 1e-6

    def test_inference_uses_moving_stats(self):
        model = _make_model(use_batch_norm=True)
        model.forward_pass([5.0, 5.0, 5.0], training=True)
        pre = model.batch_norm_forward(5.0, training=False)
        assert math.isfinite(pre)

    def test_dropout_zero_rate_is_noop(self):
        model = _make_model(dropout_rate=0.0)
        x = 2.5
        for _ in range(50):
            assert model.dropout(x, training=True) == x

    def test_dropout_full_rate_drops_everything(self):
        model = _make_model(dropout_rate=1.0)
        for _ in range(10):
            assert model.dropout(5.0, training=True) == 0

    def test_dropout_inference_passes_through(self):
        model = _make_model(dropout_rate=0.8)
        assert model.dropout(3.0, training=False) == 3.0

    def test_output_range_for_sigmoid(self):
        model = _make_model(activation=ActivationFunction.SIGMOID)
        _, out = model.forward_pass([10.0, 10.0, 10.0], training=False)
        assert 0.0 < out < 1.0


# ---------------------------------------------------------------------------
# Gradients and learning
# ---------------------------------------------------------------------------


class TestLearning:
    def test_model_learns_linear_or_gate(self):
        model = _make_model(activation=ActivationFunction.SIGMOID)
        data = [
            [0.0, 0.0, 0.0],
            [0.0, 0.0, 1.0],
            [0.0, 1.0, 0.0],
            [1.0, 0.0, 0.0],
            [1.0, 0.0, 1.0],
            [1.0, 1.0, 0.0],
            [1.0, 1.0, 1.0],
        ]
        labels = [0, 1, 1, 1, 1, 1, 1]
        model.train(data, labels, epochs=100, batch_size=4, verbose=False)
        # OR gate must be learned with high accuracy by a linear model.
        avg_loss, accuracy = model.evaluate(data, labels, detailed=False)
        assert accuracy >= 6 / 7
        assert avg_loss < 0.35

    def test_regularization_gradient_added_to_weights(self):
        model = _make_model(regularization=Regularization.L2, reg_lambda=0.5)
        gw, _gb = model.compute_gradients([1.0, 0.0, 0.0], 1.0, 0.5, 0.0)
        # L2 adds reg_lambda * w to the first weight gradient.
        expected_extra = 0.5 * model.weights[0]
        base = gw[0] - expected_extra
        model.regularization_type = Regularization.NONE
        gw2, _ = model.compute_gradients([1.0, 0.0, 0.0], 1.0, 0.5, 0.0)
        assert gw2[0] == pytest.approx(base)

    def test_elastic_net_training_runs(self):
        # Smoke test: elastic net used to dispatch to the pure L2 gradient.
        model = _make_model(regularization=Regularization.ELASTIC_NET, reg_lambda=0.1)
        data = [[0.0, 0.0, 0.0], [1.0, 1.0, 1.0]]
        labels = [0, 1]
        model.train(data, labels, epochs=3, batch_size=2, verbose=False)
        assert model.history.epoch_count == 3

    def test_predict_and_proba(self):
        model = _make_model()
        pred, conf = model.predict([1.0, 0.0, 0.0], return_confidence=True)
        assert pred in (0, 1)
        assert 0.0 <= conf <= 1.0
        assert 0.0 <= model.predict_proba([1.0, 0.0, 0.0]) <= 1.0

    def test_evaluate_accuracy_range(self):
        model = _make_model()
        data, labels = [[1.0, 0.0, 0.0]], [1]
        avg_loss, accuracy = model.evaluate(data, labels, detailed=False)
        assert accuracy in (0.0, 1.0)
        assert avg_loss >= 0
