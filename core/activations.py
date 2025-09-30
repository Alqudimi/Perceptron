import math
from enum import Enum


class ActivationFunction(Enum):
    STEP = 'step'
    SIGMOID = 'sigmoid'
    TANH = 'tanh'
    RELU = 'relu'
    LEAKY_RELU = 'leaky_relu'
    ELU = 'elu'
    SWISH = 'swish'
    SOFTMAX = 'softmax'


def step(x, derivative=False):
    """
    Step activation function.
    
    Args:
        x (float): Input value
        derivative (bool): Whether to compute derivative
        
    Returns:
        float: Activation output or derivative
    """
    if derivative:
        return 0
    return 1 if x >= 0 else 0


def sigmoid(x, derivative=False):
    """
    Sigmoid activation function.
    
    Args:
        x (float): Input value
        derivative (bool): Whether to compute derivative
        
    Returns:
        float: Activation output or derivative
    """
    x = max(min(x, 10), -10)
    sig = 1 / (1 + math.exp(-x))
    if derivative:
        return sig * (1 - sig)
    return sig


def tanh(x, derivative=False):
    """
    Hyperbolic tangent activation function.
    
    Args:
        x (float): Input value
        derivative (bool): Whether to compute derivative
        
    Returns:
        float: Activation output or derivative
    """
    tanh_val = math.tanh(x)
    if derivative:
        return 1 - tanh_val ** 2
    return tanh_val


def relu(x, derivative=False):
    """
    ReLU (Rectified Linear Unit) activation function.
    
    Args:
        x (float): Input value
        derivative (bool): Whether to compute derivative
        
    Returns:
        float: Activation output or derivative
    """
    if derivative:
        return 1 if x > 0 else 0
    return max(0, x)


def leaky_relu(x, derivative=False, alpha=0.01):
    """
    Leaky ReLU activation function.
    
    Args:
        x (float): Input value
        derivative (bool): Whether to compute derivative
        alpha (float): Slope for negative values
        
    Returns:
        float: Activation output or derivative
    """
    if derivative:
        return 1 if x > 0 else alpha
    return x if x > 0 else alpha * x


def elu(x, derivative=False, alpha=1.0):
    """
    ELU (Exponential Linear Unit) activation function.
    
    Args:
        x (float): Input value
        derivative (bool): Whether to compute derivative
        alpha (float): Scale for negative values
        
    Returns:
        float: Activation output or derivative
    """
    if derivative:
        return 1 if x > 0 else alpha * math.exp(x)
    return x if x > 0 else alpha * (math.exp(x) - 1)


def swish(x, derivative=False):
    """
    Swish activation function (x * sigmoid(x)).
    
    Args:
        x (float): Input value
        derivative (bool): Whether to compute derivative
        
    Returns:
        float: Activation output or derivative
    """
    sig = 1 / (1 + math.exp(-x))
    if derivative:
        return sig + x * sig * (1 - sig)
    return x * sig


def apply_activation(activation_type, x, derivative=False):
    """
    Apply activation function based on type.
    
    Args:
        activation_type (ActivationFunction): Type of activation function
        x (float): Input value
        derivative (bool): Whether to compute derivative
        
    Returns:
        float: Activation output or derivative
    """
    if activation_type == ActivationFunction.STEP:
        return step(x, derivative)
    elif activation_type == ActivationFunction.SIGMOID:
        return sigmoid(x, derivative)
    elif activation_type == ActivationFunction.TANH:
        return tanh(x, derivative)
    elif activation_type == ActivationFunction.RELU:
        return relu(x, derivative)
    elif activation_type == ActivationFunction.LEAKY_RELU:
        return leaky_relu(x, derivative)
    elif activation_type == ActivationFunction.ELU:
        return elu(x, derivative)
    elif activation_type == ActivationFunction.SWISH:
        return swish(x, derivative)
    else:
        raise ValueError(f"Unknown activation function: {activation_type}")
