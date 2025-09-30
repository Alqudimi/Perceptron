import time
from ..layers.perceptron import Perceptron
from ..core.activations import ActivationFunction
from ..core.optimizers import Optimizer
from ..utils.logger import logger


def performance_benchmark(test_data=None, test_labels=None, epochs=50, verbose=True):
    """
    Compare performance of different configurations.
    
    Args:
        test_data (list): Test data (uses XOR by default)
        test_labels (list): Test labels
        epochs (int): Number of training epochs
        verbose (bool): Whether to print detailed results
        
    Returns:
        list: Results for each configuration
    """
    if test_data is None:
        test_data = [[0, 0], [0, 1], [1, 0], [1, 1]]
        test_labels = [0, 0, 0, 1]
    
    configurations = [
        {'name': 'Sigmoid + SGD', 'activation': ActivationFunction.SIGMOID, 'optimizer': Optimizer.SGD},
        {'name': 'ReLU + Momentum', 'activation': ActivationFunction.RELU, 'optimizer': Optimizer.MOMENTUM},
        {'name': 'Swish + Adam', 'activation': ActivationFunction.SWISH, 'optimizer': Optimizer.ADAM},
        {'name': 'Tanh + RMSprop', 'activation': ActivationFunction.TANH, 'optimizer': Optimizer.RMSPROP},
    ]
    
    if verbose:
        logger.info("Performance comparison of advanced configurations:")
        logger.info("="*70)
    
    results = []
    for config in configurations:
        if verbose:
            logger.info(f"Testing: {config['name']}")
        
        start_time = time.time()
        model = Perceptron(
            num_inputs=len(test_data[0]),
            learning_rate=0.01,
            activation=config['activation'],
            optimizer=config['optimizer']
        )
        
        model.train(test_data, test_labels, epochs=epochs, verbose=False)
        training_time = time.time() - start_time
        accuracy = model.evaluate(test_data, test_labels, detailed=False)[1]
        
        result = {
            'name': config['name'],
            'config': config,
            'accuracy': accuracy,
            'time': training_time,
            'final_loss': model.training_history['train_loss'][-1] if model.training_history['train_loss'] else 0
        }
        results.append(result)
        
        if verbose:
            logger.info(f"  Accuracy: {accuracy:.2%}, Time: {training_time:.3f}s, Loss: {result['final_loss']:.4f}")
    
    if verbose:
        logger.info("="*70)
        best_result = max(results, key=lambda x: x['accuracy'])
        logger.info(f"Best configuration: {best_result['name']}")
        logger.info(f"  Accuracy: {best_result['accuracy']:.2%}, Time: {best_result['time']:.3f}s")
    
    return results


def optimizer_comparison(data, labels, epochs=100):
    """
    Compare different optimizers on the same problem.
    
    Args:
        data (list): Training data
        labels (list): Training labels
        epochs (int): Number of epochs
        
    Returns:
        dict: Comparison results
    """
    optimizers = [
        Optimizer.SGD,
        Optimizer.MOMENTUM,
        Optimizer.NESTEROV,
        Optimizer.ADAM,
        Optimizer.RMSPROP
    ]
    
    logger.info("Optimizer Comparison:")
    logger.info("="*70)
    
    results = {}
    for opt in optimizers:
        logger.info(f"Testing {opt.value}...")
        
        model = Perceptron(
            num_inputs=len(data[0]),
            learning_rate=0.01,
            activation=ActivationFunction.RELU,
            optimizer=opt
        )
        
        start = time.time()
        model.train(data, labels, epochs=epochs, verbose=False)
        train_time = time.time() - start
        
        accuracy = model.evaluate(data, labels, detailed=False)[1]
        
        results[opt.value] = {
            'accuracy': accuracy,
            'time': train_time,
            'convergence_epochs': model.epoch_count
        }
        
        logger.info(f"  Accuracy: {accuracy:.2%}, Time: {train_time:.3f}s")
    
    return results


def activation_comparison(data, labels, epochs=100):
    """
    Compare different activation functions on the same problem.
    
    Args:
        data (list): Training data
        labels (list): Training labels
        epochs (int): Number of epochs
        
    Returns:
        dict: Comparison results
    """
    activations = [
        ActivationFunction.SIGMOID,
        ActivationFunction.TANH,
        ActivationFunction.RELU,
        ActivationFunction.LEAKY_RELU,
        ActivationFunction.ELU,
        ActivationFunction.SWISH
    ]
    
    logger.info("Activation Function Comparison:")
    logger.info("="*70)
    
    results = {}
    for act in activations:
        logger.info(f"Testing {act.value}...")
        
        model = Perceptron(
            num_inputs=len(data[0]),
            learning_rate=0.01,
            activation=act,
            optimizer=Optimizer.ADAM
        )
        
        start = time.time()
        model.train(data, labels, epochs=epochs, verbose=False)
        train_time = time.time() - start
        
        accuracy = model.evaluate(data, labels, detailed=False)[1]
        
        results[act.value] = {
            'accuracy': accuracy,
            'time': train_time
        }
        
        logger.info(f"  Accuracy: {accuracy:.2%}, Time: {train_time:.3f}s")
    
    return results


def benchmark_scalability(base_size=2, max_size=100, step=10):
    """
    Benchmark model performance with increasing input dimensions.
    
    Args:
        base_size (int): Starting input size
        max_size (int): Maximum input size
        step (int): Step size for input dimension increase
        
    Returns:
        dict: Scalability results
    """
    import random
    
    logger.info("Scalability Benchmark:")
    logger.info("="*70)
    
    results = {}
    for size in range(base_size, max_size + 1, step):
        data = [[random.random() for _ in range(size)] for _ in range(100)]
        labels = [random.randint(0, 1) for _ in range(100)]
        
        model = Perceptron(
            num_inputs=size,
            learning_rate=0.01,
            activation=ActivationFunction.RELU,
            optimizer=Optimizer.ADAM
        )
        
        start = time.time()
        model.train(data, labels, epochs=50, verbose=False)
        train_time = time.time() - start
        
        results[size] = {
            'time': train_time,
            'time_per_epoch': train_time / 50
        }
        
        logger.info(f"Input size {size}: {train_time:.3f}s ({train_time/50:.3f}s/epoch)")
    
    return results
