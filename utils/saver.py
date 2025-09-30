import json
from ..utils.logger import log_model_saved, log_model_loaded


def save_model(model, filepath):
    """
    Save model to file.
    
    Args:
        model: Perceptron model instance
        filepath (str): Path to save model
    """
    model_data = {
        'weights': model.weights,
        'bias': model.bias,
        'num_inputs': model.num_inputs,
        'learning_rate': model.learning_rate,
        'activation_type': model.activation_type.value,
        'optimizer_type': model.optimizer_type.value,
        'loss_type': model.loss_type.value,
        'regularization_type': model.regularization_type.value,
        'reg_lambda': model.reg_lambda,
        'use_batch_norm': model.use_batch_norm,
        'dropout_rate': model.dropout_rate,
        'training_history': model.training_history,
        'epoch_count': model.epoch_count
    }
    
    with open(filepath, 'w') as f:
        json.dump(model_data, f, indent=2)
    
    log_model_saved(filepath)


def load_model(filepath, perceptron_class):
    """
    Load model from file.
    
    Args:
        filepath (str): Path to model file
        perceptron_class: Perceptron class to instantiate
        
    Returns:
        Perceptron: Loaded model instance
    """
    from ..core.activations import ActivationFunction
    from ..core.optimizers import Optimizer
    from ..core.losses import LossFunction
    from ..core.regularizers import Regularization
    
    with open(filepath, 'r') as f:
        model_data = json.load(f)
    
    model = perceptron_class(
        num_inputs=model_data['num_inputs'],
        learning_rate=model_data['learning_rate'],
        activation=ActivationFunction(model_data['activation_type']),
        optimizer=Optimizer(model_data['optimizer_type']),
        loss_function=LossFunction(model_data['loss_type']),
        regularization=Regularization(model_data.get('regularization_type', 'none')),
        reg_lambda=model_data.get('reg_lambda', 0.01),
        use_batch_norm=model_data.get('use_batch_norm', False),
        dropout_rate=model_data.get('dropout_rate', 0.0)
    )
    
    model.weights = model_data['weights']
    model.bias = model_data['bias']
    model.training_history = model_data['training_history']
    model.epoch_count = model_data['epoch_count']
    
    log_model_loaded(filepath)
    return model


def export_weights(model, filepath):
    """
    Export only weights and bias to a lightweight format.
    
    Args:
        model: Perceptron model instance
        filepath (str): Path to save weights
    """
    weights_data = {
        'weights': model.weights,
        'bias': model.bias
    }
    
    with open(filepath, 'w') as f:
        json.dump(weights_data, f, indent=2)


def import_weights(model, filepath):
    """
    Import weights and bias into existing model.
    
    Args:
        model: Perceptron model instance
        filepath (str): Path to weights file
    """
    with open(filepath, 'r') as f:
        weights_data = json.load(f)
    
    model.weights = weights_data['weights']
    model.bias = weights_data['bias']
