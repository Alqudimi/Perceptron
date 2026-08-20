from enum import Enum


class Regularization(Enum):
    NONE = "none"
    L1 = "l1"
    L2 = "l2"
    ELASTIC_NET = "elastic_net"


def l1_loss(weights, reg_lambda):
    """
    Compute L1 regularization loss.

    Args:
        weights (list): Model weights
        reg_lambda (float): Regularization strength

    Returns:
        float: Regularization loss
    """
    return reg_lambda * sum(abs(w) for w in weights)


def l1_gradient(weight, reg_lambda):
    """
    Compute L1 regularization gradient for a single weight.

    Args:
        weight (float): Weight value
        reg_lambda (float): Regularization strength

    Returns:
        float: Regularization gradient
    """
    # The L1 subgradient at weight == 0 is set to 0 (any value in
    # [-1, 1] is a valid subgradient; 0 is the conventional choice
    # for proximal/coordinate methods).
    if weight > 0:
        return reg_lambda
    if weight < 0:
        return -reg_lambda
    return 0


def l2_loss(weights, reg_lambda):
    """
    Compute L2 regularization loss.

    Args:
        weights (list): Model weights
        reg_lambda (float): Regularization strength

    Returns:
        float: Regularization loss
    """
    return reg_lambda * sum(w * w for w in weights) / 2


def l2_gradient(weight, reg_lambda):
    """
    Compute L2 regularization gradient for a single weight.

    Args:
        weight (float): Weight value
        reg_lambda (float): Regularization strength

    Returns:
        float: Regularization gradient
    """
    return reg_lambda * weight


def elastic_net_loss(weights, reg_lambda, l1_ratio=0.5):
    """
    Compute Elastic Net regularization loss (combination of L1 and L2).

    Args:
        weights (list): Model weights
        reg_lambda (float): Regularization strength
        l1_ratio (float): Ratio of L1 to L2 (0.5 = equal mix)

    Returns:
        float: Regularization loss
    """
    l1_loss_val = sum(abs(w) for w in weights)
    l2_loss_val = sum(w * w for w in weights) / 2
    return reg_lambda * (l1_ratio * l1_loss_val + (1 - l1_ratio) * l2_loss_val)


def elastic_net_gradient(weight, reg_lambda, l1_ratio=0.5):
    """
    Compute Elastic Net regularization gradient for a single weight.

    Args:
        weight (float): Weight value
        reg_lambda (float): Regularization strength
        l1_ratio (float): Ratio of L1 to L2

    Returns:
        float: Regularization gradient
    """
    l1_grad = 1 if weight > 0 else (-1 if weight < 0 else 0)
    l2_grad = weight
    return reg_lambda * (l1_ratio * l1_grad + (1 - l1_ratio) * l2_grad)


def compute_regularization_loss(reg_type, weights, reg_lambda):
    """
    Compute regularization loss based on type.

    Args:
        reg_type (Regularization): Type of regularization
        weights (list): Model weights
        reg_lambda (float): Regularization strength

    Returns:
        float: Regularization loss
    """
    if reg_type == Regularization.NONE:
        return 0
    elif reg_type == Regularization.L1:
        return l1_loss(weights, reg_lambda)
    elif reg_type == Regularization.L2:
        return l2_loss(weights, reg_lambda)
    elif reg_type == Regularization.ELASTIC_NET:
        return elastic_net_loss(weights, reg_lambda)
    else:
        raise ValueError(f"Unknown regularization type: {reg_type}")


def compute_regularization_gradient(reg_type, weight, reg_lambda):
    """
    Compute regularization gradient for a single weight.

    Args:
        reg_type (Regularization): Type of regularization
        weight (float): Weight value
        reg_lambda (float): Regularization strength

    Returns:
        float: Regularization gradient
    """
    if reg_type == Regularization.NONE:
        return 0
    elif reg_type == Regularization.L1:
        return l1_gradient(weight, reg_lambda)
    elif reg_type == Regularization.L2:
        return l2_gradient(weight, reg_lambda)
    elif reg_type == Regularization.ELASTIC_NET:
        return elastic_net_gradient(weight, reg_lambda)
    else:
        raise ValueError(f"Unknown regularization type: {reg_type}")
