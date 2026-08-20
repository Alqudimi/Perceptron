import math
from enum import Enum


class Optimizer(Enum):
    SGD = "sgd"
    MOMENTUM = "momentum"
    NESTEROV = "nesterov"
    ADAGRAD = "adagrad"
    RMSPROP = "rmsprop"
    ADAM = "adam"


class OptimizerState:
    """
    Base class for optimizer state management.

    This class maintains the state variables needed by various optimization algorithms.
    """

    def __init__(self, num_inputs, optimizer_type):
        """
        Initialize optimizer state.

        Args:
            num_inputs (int): Number of input features
            optimizer_type (Optimizer): Type of optimizer
        """
        self.num_inputs = num_inputs
        self.optimizer_type = optimizer_type
        self.t = 0

        if optimizer_type == Optimizer.MOMENTUM or optimizer_type == Optimizer.NESTEROV:
            self.v_weights = [0.0] * num_inputs
            self.v_bias = 0.0
            self.momentum = 0.9

        elif optimizer_type == Optimizer.ADAGRAD:
            self.cache_weights = [0.0] * num_inputs
            self.cache_bias = 0.0
            self.epsilon = 1e-8

        elif optimizer_type == Optimizer.RMSPROP:
            self.cache_weights = [0.0] * num_inputs
            self.cache_bias = 0.0
            self.decay_rate = 0.9
            self.epsilon = 1e-8

        elif optimizer_type == Optimizer.ADAM:
            self.m_weights = [0.0] * num_inputs
            self.m_bias = 0.0
            self.v_weights = [0.0] * num_inputs
            self.v_bias = 0.0
            self.beta1 = 0.9
            self.beta2 = 0.999
            self.epsilon = 1e-8


def update_weights_sgd(
    weights, bias, grad_weights, grad_bias, learning_rate, optimizer_state
):
    """
    Update weights using Stochastic Gradient Descent.

    Args:
        weights (list): Current weights
        bias (float): Current bias
        grad_weights (list): Weight gradients
        grad_bias (float): Bias gradient
        learning_rate (float): Learning rate
        optimizer_state (OptimizerState): Optimizer state

    Returns:
        tuple: (updated_weights, updated_bias)
    """
    optimizer_state.t += 1

    for i in range(len(weights)):
        weights[i] -= learning_rate * grad_weights[i]
    bias -= learning_rate * grad_bias

    return weights, bias


def update_weights_momentum(
    weights, bias, grad_weights, grad_bias, learning_rate, optimizer_state
):
    """
    Update weights using Momentum optimizer.

    Args:
        weights (list): Current weights
        bias (float): Current bias
        grad_weights (list): Weight gradients
        grad_bias (float): Bias gradient
        learning_rate (float): Learning rate
        optimizer_state (OptimizerState): Optimizer state

    Returns:
        tuple: (updated_weights, updated_bias)
    """
    optimizer_state.t += 1

    for i in range(len(weights)):
        optimizer_state.v_weights[i] = (
            optimizer_state.momentum * optimizer_state.v_weights[i]
            - learning_rate * grad_weights[i]
        )
        weights[i] += optimizer_state.v_weights[i]

    optimizer_state.v_bias = (
        optimizer_state.momentum * optimizer_state.v_bias - learning_rate * grad_bias
    )
    bias += optimizer_state.v_bias

    return weights, bias


def update_weights_nesterov(
    weights, bias, grad_weights, grad_bias, learning_rate, optimizer_state
):
    """
    Update weights using Nesterov Accelerated Gradient.

    Args:
        weights (list): Current weights
        bias (float): Current bias
        grad_weights (list): Weight gradients
        grad_bias (float): Bias gradient
        learning_rate (float): Learning rate
        optimizer_state (OptimizerState): Optimizer state

    Returns:
        tuple: (updated_weights, updated_bias)
    """
    optimizer_state.t += 1

    v_prev_weights = optimizer_state.v_weights.copy()
    v_prev_bias = optimizer_state.v_bias

    for i in range(len(weights)):
        optimizer_state.v_weights[i] = (
            optimizer_state.momentum * optimizer_state.v_weights[i]
            - learning_rate * grad_weights[i]
        )
        weights[i] += (
            -optimizer_state.momentum * v_prev_weights[i]
            + (1 + optimizer_state.momentum) * optimizer_state.v_weights[i]
        )

    optimizer_state.v_bias = (
        optimizer_state.momentum * optimizer_state.v_bias - learning_rate * grad_bias
    )
    bias += (
        -optimizer_state.momentum * v_prev_bias
        + (1 + optimizer_state.momentum) * optimizer_state.v_bias
    )

    return weights, bias


def update_weights_adagrad(
    weights, bias, grad_weights, grad_bias, learning_rate, optimizer_state
):
    """
    Update weights using AdaGrad optimizer.

    Args:
        weights (list): Current weights
        bias (float): Current bias
        grad_weights (list): Weight gradients
        grad_bias (float): Bias gradient
        learning_rate (float): Learning rate
        optimizer_state (OptimizerState): Optimizer state

    Returns:
        tuple: (updated_weights, updated_bias)
    """
    optimizer_state.t += 1

    for i in range(len(weights)):
        optimizer_state.cache_weights[i] += grad_weights[i] ** 2
        weights[i] -= (
            learning_rate
            * grad_weights[i]
            / (math.sqrt(optimizer_state.cache_weights[i]) + optimizer_state.epsilon)
        )

    optimizer_state.cache_bias += grad_bias**2
    bias -= (
        learning_rate
        * grad_bias
        / (math.sqrt(optimizer_state.cache_bias) + optimizer_state.epsilon)
    )

    return weights, bias


def update_weights_rmsprop(
    weights, bias, grad_weights, grad_bias, learning_rate, optimizer_state
):
    """
    Update weights using RMSprop optimizer.

    Args:
        weights (list): Current weights
        bias (float): Current bias
        grad_weights (list): Weight gradients
        grad_bias (float): Bias gradient
        learning_rate (float): Learning rate
        optimizer_state (OptimizerState): Optimizer state

    Returns:
        tuple: (updated_weights, updated_bias)
    """
    optimizer_state.t += 1

    for i in range(len(weights)):
        optimizer_state.cache_weights[i] = (
            optimizer_state.decay_rate * optimizer_state.cache_weights[i]
            + (1 - optimizer_state.decay_rate) * (grad_weights[i] ** 2)
        )
        weights[i] -= (
            learning_rate
            * grad_weights[i]
            / (math.sqrt(optimizer_state.cache_weights[i]) + optimizer_state.epsilon)
        )

    optimizer_state.cache_bias = (
        optimizer_state.decay_rate * optimizer_state.cache_bias
        + (1 - optimizer_state.decay_rate) * (grad_bias**2)
    )
    bias -= (
        learning_rate
        * grad_bias
        / (math.sqrt(optimizer_state.cache_bias) + optimizer_state.epsilon)
    )

    return weights, bias


def update_weights_adam(
    weights, bias, grad_weights, grad_bias, learning_rate, optimizer_state
):
    """
    Update weights using Adam optimizer.

    Args:
        weights (list): Current weights
        bias (float): Current bias
        grad_weights (list): Weight gradients
        grad_bias (float): Bias gradient
        learning_rate (float): Learning rate
        optimizer_state (OptimizerState): Optimizer state

    Returns:
        tuple: (updated_weights, updated_bias)
    """
    optimizer_state.t += 1

    for i in range(len(weights)):
        optimizer_state.m_weights[i] = (
            optimizer_state.beta1 * optimizer_state.m_weights[i]
            + (1 - optimizer_state.beta1) * grad_weights[i]
        )
        optimizer_state.v_weights[i] = (
            optimizer_state.beta2 * optimizer_state.v_weights[i]
            + (1 - optimizer_state.beta2) * (grad_weights[i] ** 2)
        )

        m_hat = optimizer_state.m_weights[i] / (
            1 - optimizer_state.beta1**optimizer_state.t
        )
        v_hat = optimizer_state.v_weights[i] / (
            1 - optimizer_state.beta2**optimizer_state.t
        )

        weights[i] -= (
            learning_rate * m_hat / (math.sqrt(v_hat) + optimizer_state.epsilon)
        )

    optimizer_state.m_bias = (
        optimizer_state.beta1 * optimizer_state.m_bias
        + (1 - optimizer_state.beta1) * grad_bias
    )
    optimizer_state.v_bias = optimizer_state.beta2 * optimizer_state.v_bias + (
        1 - optimizer_state.beta2
    ) * (grad_bias**2)

    m_hat_bias = optimizer_state.m_bias / (1 - optimizer_state.beta1**optimizer_state.t)
    v_hat_bias = optimizer_state.v_bias / (1 - optimizer_state.beta2**optimizer_state.t)

    bias -= (
        learning_rate * m_hat_bias / (math.sqrt(v_hat_bias) + optimizer_state.epsilon)
    )

    return weights, bias


def update_weights(
    weights, bias, grad_weights, grad_bias, learning_rate, optimizer_state
):
    """
    Update weights using the specified optimizer.

    Args:
        weights (list): Current weights
        bias (float): Current bias
        grad_weights (list): Weight gradients
        grad_bias (float): Bias gradient
        learning_rate (float): Learning rate
        optimizer_state (OptimizerState): Optimizer state

    Returns:
        tuple: (updated_weights, updated_bias)
    """
    if optimizer_state.optimizer_type == Optimizer.SGD:
        return update_weights_sgd(
            weights, bias, grad_weights, grad_bias, learning_rate, optimizer_state
        )
    elif optimizer_state.optimizer_type == Optimizer.MOMENTUM:
        return update_weights_momentum(
            weights, bias, grad_weights, grad_bias, learning_rate, optimizer_state
        )
    elif optimizer_state.optimizer_type == Optimizer.NESTEROV:
        return update_weights_nesterov(
            weights, bias, grad_weights, grad_bias, learning_rate, optimizer_state
        )
    elif optimizer_state.optimizer_type == Optimizer.ADAGRAD:
        return update_weights_adagrad(
            weights, bias, grad_weights, grad_bias, learning_rate, optimizer_state
        )
    elif optimizer_state.optimizer_type == Optimizer.RMSPROP:
        return update_weights_rmsprop(
            weights, bias, grad_weights, grad_bias, learning_rate, optimizer_state
        )
    elif optimizer_state.optimizer_type == Optimizer.ADAM:
        return update_weights_adam(
            weights, bias, grad_weights, grad_bias, learning_rate, optimizer_state
        )
    else:
        raise ValueError(f"Unknown optimizer type: {optimizer_state.optimizer_type}")
