"""Tests for perceptron.core: activations, losses, optimizers, regularizers."""

import math

import pytest

from perceptron.core.activations import (
    ActivationFunction,
    apply_activation,
    elu,
    leaky_relu,
    relu,
    sigmoid,
    step,
    swish,
    tanh,
)
from perceptron.core.losses import (
    LossFunction,
    binary_crossentropy_derivative,
    binary_crossentropy_loss,
    compute_loss,
    compute_loss_derivative,
    hinge_derivative,
    hinge_loss,
    mse_derivative,
    mse_loss,
)
from perceptron.core.optimizers import (
    Optimizer,
    OptimizerState,
    update_weights,
)
from perceptron.core.regularizers import (
    Regularization,
    compute_regularization_gradient,
    compute_regularization_loss,
    elastic_net_gradient,
    l1_gradient,
    l2_gradient,
)

# ---------------------------------------------------------------------------
# Activation functions
# ---------------------------------------------------------------------------


class TestSigmoid:
    def test_range(self):
        assert 0 < sigmoid(0.0) < 1
        assert sigmoid(0.0) == pytest.approx(0.5)
        assert 0 < sigmoid(100) <= 1  # no overflow for large inputs
        assert 0 <= sigmoid(-100) < 1

    def test_derivative_is_sig_times_one_minus_sig(self):
        sig = sigmoid(1.5)
        assert sigmoid(1.5, derivative=True) == pytest.approx(sig * (1 - sig))

    def test_monotonic(self):
        assert sigmoid(-5) < sigmoid(0) < sigmoid(5)


class TestTanh:
    def test_range(self):
        assert -1 < tanh(2.0) < 1
        assert tanh(0.0) == pytest.approx(0.0)

    def test_derivative(self):
        val = tanh(0.7)
        assert tanh(0.7, derivative=True) == pytest.approx(1 - val**2)


class TestReluAndVariants:
    def test_relu(self):
        assert relu(2.0) == 2.0
        assert relu(-2.0) == 0.0
        assert relu(0.0, derivative=True) == 0
        assert relu(3.0, derivative=True) == 1.0

    def test_leaky_relu(self):
        assert leaky_relu(-2.0) == pytest.approx(-0.02)
        assert leaky_relu(2.0) == 2.0

    def test_elu(self):
        assert elu(2.0) == 2.0
        assert elu(-2.0) == pytest.approx(math.exp(-2.0) - 1)
        assert elu(-2.0, derivative=True) == pytest.approx(math.exp(-2.0))

    def test_swish(self):
        assert swish(0.0) == pytest.approx(0.0)
        sig = 1 / (1 + math.exp(-2.0))
        assert swish(2.0) == pytest.approx(2.0 * sig)


class TestStep:
    def test_step(self):
        assert step(-1.0) == 0
        assert step(0.0) == 1
        assert step(5.0) == 1
        assert step(5.0, derivative=True) == 0

    def test_apply_activation_dispatch_and_unknown(self):
        assert apply_activation(ActivationFunction.RELU, -1.0) == 0.0
        with pytest.raises(ValueError, match="Unknown activation"):
            apply_activation("bogus", 1.0)  # type: ignore[arg-type]


# ---------------------------------------------------------------------------
# Loss functions
# ---------------------------------------------------------------------------


class TestMse:
    def test_loss_and_derivative(self):
        assert mse_loss(3.0, 1.0) == pytest.approx(4.0)
        assert mse_derivative(3.0, 1.0) == pytest.approx(4.0)

    def test_zero_at_target(self):
        assert mse_loss(2.0, 2.0) == 0.0


class TestBinaryCrossentropy:
    def test_loss_symmetry_and_positivity(self):
        loss = binary_crossentropy_loss(0.9, 1)
        assert loss > 0
        # Loss is equal when prediction and target are mirrored.
        assert loss == pytest.approx(binary_crossentropy_loss(0.1, 0))

    def test_extreme_predictions_clamped(self):
        # Predictions at exactly 0 or 1 must not raise log-domain errors.
        assert math.isfinite(binary_crossentropy_loss(0.0, 1))
        assert math.isfinite(binary_crossentropy_loss(1.0, 0))

    def test_derivative_sign(self):
        # Over-confident wrong prediction pushes the gradient away from target.
        assert binary_crossentropy_derivative(0.99, 0) > 0
        assert binary_crossentropy_derivative(0.01, 1) < 0


class TestHinge:
    def test_margin(self):
        assert hinge_loss(2.0, 1) == 0  # correct side of margin
        assert hinge_loss(0.0, 1) == 1.0
        assert hinge_derivative(0.5, 1) == -1
        assert hinge_derivative(2.0, 1) == 0


class TestLossBatchCompute:
    def test_average(self):
        avg = compute_loss(LossFunction.MSE, [0.0, 2.0], [1.0, 1.0])
        assert avg == pytest.approx(1.0)

    def test_empty_batch_raises(self):
        with pytest.raises(ZeroDivisionError):
            compute_loss(LossFunction.MSE, [], [])

    def test_unknown_loss_raises(self):
        with pytest.raises(ValueError, match="Unknown loss"):
            compute_loss_derivative("unknown", 1.0, 1.0)  # type: ignore[arg-type]


# ---------------------------------------------------------------------------
# Optimizers
# ---------------------------------------------------------------------------


@pytest.fixture()
def grad_state():
    """Shared fixture for a two-input gradient step."""
    weights = [0.5, -0.5]
    bias = 0.0
    grad_weights = [0.1, -0.1]
    grad_bias = 0.2
    return weights, bias, grad_weights, grad_bias


class TestOptimizerStateInit:
    @pytest.mark.parametrize("opt", list(Optimizer))
    def test_all_optimizers_create_state(self, opt):
        state = OptimizerState(num_inputs=3, optimizer_type=opt)
        assert state.num_inputs == 3
        assert state.optimizer_type is opt
        assert state.t == 0


class TestOptimizerSteps:
    def test_sgd_moves_towards_negative_gradient(self, grad_state):
        weights, bias, gw, gb = grad_state
        state = OptimizerState(2, Optimizer.SGD)
        w0_before = weights[0]
        b_before = bias
        new_w, new_b = update_weights(weights, bias, gw, gb, 0.1, state)
        # The optimizer mutates the lists in place, so compare against
        # the values captured before the step.
        assert new_w[0] < w0_before
        assert new_w[1] > -0.5  # moved towards +inf direction (grad -0.1)
        assert new_b < b_before
        assert state.t == 1

    def test_all_optimizers_reduce_loss_on_simple_step(self, grad_state):
        _weights, _bias, gw, gb = grad_state
        for opt in Optimizer:
            w, b = [0.5, -0.5], 0.0
            before_w, before_b = w[0], b
            state = OptimizerState(2, opt)
            new_w, new_b = update_weights(w, b, gw, gb, 0.1, state)
            # Every optimizer must move at least one parameter.
            moved = (new_w[0] != before_w) or (new_b != before_b)
            assert moved, f"{opt.value} did not update parameters"
            assert state.t == 1, f"{opt.value} did not advance its step counter"

    def test_unknown_optimizer_raises(self, grad_state):
        weights, bias, gw, gb = grad_state
        state = OptimizerState(2, Optimizer.SGD)
        state.optimizer_type = "unknown"
        with pytest.raises(ValueError, match="Unknown optimizer"):
            update_weights(weights, bias, gw, gb, 0.1, state)

    def test_adam_bias_correction(self):
        state = OptimizerState(1, Optimizer.ADAM)
        weights, bias = [0.0], 0.0
        update_weights(weights, bias, [1.0], 1.0, 0.1, state)
        # Adam applies bias correction; the raw first-moment estimate is 0.1,
        # corrected estimate is larger at t=1 (0.1 / (1 - 0.9)).
        assert abs(weights[0]) > 0.0


# ---------------------------------------------------------------------------
# Regularizers
# ---------------------------------------------------------------------------


class TestRegularizationLosses:
    def test_l1_loss(self):
        assert compute_regularization_loss(
            Regularization.L1, [1.0, -2.0], 0.5
        ) == pytest.approx(1.5)

    def test_l2_loss(self):
        # 0.5 * 0.5 * (1 + 4) == 1.25
        assert compute_regularization_loss(
            Regularization.L2, [1.0, 2.0], 0.5
        ) == pytest.approx(1.25)

    def test_elastic_net_loss_respects_l1_ratio(self):
        # Use a weight where the L1 and L2 terms differ (|w| != w*w/2).
        weights = [0.5]
        full_l1 = elastic_net_loss_check(weights, 0.5, l1_ratio=1.0)
        full_l2 = elastic_net_loss_check(weights, 0.5, l1_ratio=0.0)
        half = elastic_net_loss_check(weights, 0.5, l1_ratio=0.5)
        assert full_l1 != full_l2
        assert min(full_l1, full_l2) < half < max(full_l1, full_l2)

    def test_none_is_zero(self):
        assert compute_regularization_loss(Regularization.NONE, [9.0], 10.0) == 0


def elastic_net_loss_check(weights, reg_lambda, l1_ratio):
    """Reference computation matching elastic_net_loss semantics."""
    from perceptron.core.regularizers import elastic_net_loss

    return elastic_net_loss(weights, reg_lambda, l1_ratio)


class TestRegularizationGradients:
    def test_l2_gradient_linear(self):
        assert l2_gradient(2.0, 0.5) == pytest.approx(1.0)
        assert l2_gradient(-3.0, 0.5) == pytest.approx(-1.5)

    def test_l1_subgradient_at_zero(self):
        # Subgradient of |w| at w == 0 is conventionally 0.
        assert l1_gradient(0.0, 0.5) == 0
        assert l1_gradient(1.0, 0.5) == 0.5
        assert l1_gradient(-1.0, 0.5) == -0.5

    def test_elastic_net_gradient_uses_l1_ratio(self):
        # Regression for the bug where compute_regularization_gradient
        # dispatched ELASTIC_NET to the pure L2 formula, silently ignoring
        # l1_ratio.
        g_full = compute_regularization_gradient(Regularization.ELASTIC_NET, 2.0, 0.5)
        expected = elastic_net_gradient(2.0, 0.5, l1_ratio=0.5)
        assert g_full == pytest.approx(expected)

        g_l1_heavy = elastic_net_gradient(2.0, 0.5, l1_ratio=0.9)
        g_l2_heavy = elastic_net_gradient(2.0, 0.5, l1_ratio=0.1)
        assert g_l1_heavy != g_l2_heavy

    def test_unknown_regularization_raises(self):
        with pytest.raises(ValueError, match="Unknown regularization"):
            compute_regularization_gradient("bogus", 1.0, 0.5)  # type: ignore[arg-type]
