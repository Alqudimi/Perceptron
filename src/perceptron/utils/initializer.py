import math
import random

from ..core.activations import ActivationFunction


def he_initialization(num_inputs):
    """
    He initialization for ReLU-based activations.

    Args:
        num_inputs (int): Number of input features

    Returns:
        float: Standard deviation for weight initialization
    """
    return math.sqrt(2.0 / num_inputs)


def xavier_initialization(num_inputs):
    """
    Xavier/Glorot initialization for sigmoid/tanh activations.

    Args:
        num_inputs (int): Number of input features

    Returns:
        float: Standard deviation for weight initialization
    """
    return math.sqrt(1.0 / num_inputs)


def initialize_weights(num_inputs, activation_type):
    """
    Initialize weights based on activation function type.

    Args:
        num_inputs (int): Number of input features
        activation_type (ActivationFunction): Type of activation function

    Returns:
        tuple: (weights, bias) initialized appropriately
    """
    if activation_type in [ActivationFunction.RELU, ActivationFunction.LEAKY_RELU]:
        std = he_initialization(num_inputs)
    elif activation_type in [
        ActivationFunction.SIGMOID,
        ActivationFunction.TANH,
        ActivationFunction.SOFTMAX,
    ]:
        std = xavier_initialization(num_inputs)
    else:
        std = 0.1

    weights = [random.gauss(0, std) for _ in range(num_inputs)]
    bias = random.gauss(0, std)

    return weights, bias


def initialize_to_zero(num_inputs):
    """
    Initialize weights and bias to zero.

    Args:
        num_inputs (int): Number of input features

    Returns:
        tuple: (weights, bias) initialized to zero
    """
    weights = [0.0] * num_inputs
    bias = 0.0

    return weights, bias


def initialize_random(num_inputs, low=-0.5, high=0.5):
    """
    Initialize weights with uniform random values.

    Args:
        num_inputs (int): Number of input features
        low (float): Lower bound for random values
        high (float): Upper bound for random values

    Returns:
        tuple: (weights, bias) initialized randomly
    """
    weights = [random.uniform(low, high) for _ in range(num_inputs)]
    bias = random.uniform(low, high)

    return weights, bias
