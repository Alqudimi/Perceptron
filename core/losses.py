import math
from enum import Enum


class LossFunction(Enum):
    MSE = 'mse'
    BINARY_CROSSENTROPY = 'binary_crossentropy'
    CATEGORICAL_CROSSENTROPY = 'categorical_crossentropy'
    HINGE = 'hinge'


def mse_loss(prediction, target):
    """
    Mean Squared Error loss.
    
    Args:
        prediction (float): Model prediction
        target (float): True label
        
    Returns:
        float: Loss value
    """
    return (prediction - target) ** 2


def mse_derivative(prediction, target):
    """
    Derivative of MSE loss.
    
    Args:
        prediction (float): Model prediction
        target (float): True label
        
    Returns:
        float: Loss derivative
    """
    return 2 * (prediction - target)


def binary_crossentropy_loss(prediction, target):
    """
    Binary cross-entropy loss.
    
    Args:
        prediction (float): Model prediction
        target (float): True label
        
    Returns:
        float: Loss value
    """
    pred = max(min(prediction, 1 - 1e-7), 1e-7)
    return -(target * math.log(pred) + (1 - target) * math.log(1 - pred))


def binary_crossentropy_derivative(prediction, target):
    """
    Derivative of binary cross-entropy loss.
    
    Args:
        prediction (float): Model prediction
        target (float): True label
        
    Returns:
        float: Loss derivative
    """
    return (prediction - target) / (prediction * (1 - prediction) + 1e-7)


def hinge_loss(prediction, target):
    """
    Hinge loss for binary classification.
    
    Args:
        prediction (float): Model prediction
        target (float): True label (should be -1 or 1)
        
    Returns:
        float: Loss value
    """
    return max(0, 1 - target * prediction)


def hinge_derivative(prediction, target):
    """
    Derivative of hinge loss.
    
    Args:
        prediction (float): Model prediction
        target (float): True label
        
    Returns:
        float: Loss derivative
    """
    return -target if target * prediction < 1 else 0


def compute_loss(loss_type, predictions, targets):
    """
    Compute loss for a batch of predictions.
    
    Args:
        loss_type (LossFunction): Type of loss function
        predictions (list): Model predictions
        targets (list): True labels
        
    Returns:
        float: Average loss value
    """
    batch_size = len(predictions)
    loss = 0.0
    
    for pred, target in zip(predictions, targets):
        if loss_type == LossFunction.MSE:
            loss += mse_loss(pred, target)
        elif loss_type == LossFunction.BINARY_CROSSENTROPY:
            loss += binary_crossentropy_loss(pred, target)
        elif loss_type == LossFunction.HINGE:
            loss += hinge_loss(pred, target)
        else:
            raise ValueError(f"Unknown loss function: {loss_type}")
    
    return loss / batch_size


def compute_loss_derivative(loss_type, prediction, target):
    """
    Compute loss derivative for a single prediction.
    
    Args:
        loss_type (LossFunction): Type of loss function
        prediction (float): Model prediction
        target (float): True label
        
    Returns:
        float: Loss derivative
    """
    if loss_type == LossFunction.MSE:
        return mse_derivative(prediction, target)
    elif loss_type == LossFunction.BINARY_CROSSENTROPY:
        return binary_crossentropy_derivative(prediction, target)
    elif loss_type == LossFunction.HINGE:
        return hinge_derivative(prediction, target)
    else:
        raise ValueError(f"Unknown loss function: {loss_type}")
