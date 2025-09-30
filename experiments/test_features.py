from ..layers.perceptron import Perceptron
from ..core.activations import ActivationFunction
from ..core.optimizers import Optimizer
from ..core.losses import LossFunction
from ..core.regularizers import Regularization
from ..training.callbacks import EarlyStopping, LearningRateScheduler, ReduceLROnPlateau
from ..utils.logger import logger


def test_basic_training():
    """Test basic perceptron training on simple data."""
    logger.info("Testing basic training...")
    
    data = [[0, 0], [0, 1], [1, 0], [1, 1]]
    labels = [0, 0, 0, 1]
    
    model = Perceptron(num_inputs=2, learning_rate=0.1)
    model.train(data, labels, epochs=50, verbose=False)
    
    accuracy = model.evaluate(data, labels, detailed=False)[1]
    logger.info(f"Basic training accuracy: {accuracy:.2%}")
    
    return accuracy > 0.5


def test_all_activations():
    """Test all activation functions."""
    logger.info("Testing all activation functions...")
    
    data = [[0.1, 0.9], [0.9, 0.1], [0.2, 0.8], [0.8, 0.2]]
    labels = [0, 1, 0, 1]
    
    activations = [
        ActivationFunction.SIGMOID,
        ActivationFunction.TANH,
        ActivationFunction.RELU,
        ActivationFunction.LEAKY_RELU,
        ActivationFunction.ELU,
        ActivationFunction.SWISH
    ]
    
    results = {}
    for act in activations:
        model = Perceptron(num_inputs=2, activation=act, learning_rate=0.1)
        model.train(data, labels, epochs=30, verbose=False)
        accuracy = model.evaluate(data, labels, detailed=False)[1]
        results[act.value] = accuracy
        logger.info(f"  {act.value}: {accuracy:.2%}")
    
    return all(acc > 0 for acc in results.values())


def test_all_optimizers():
    """Test all optimizer implementations."""
    logger.info("Testing all optimizers...")
    
    data = [[0.1, 0.9], [0.9, 0.1], [0.2, 0.8], [0.8, 0.2]]
    labels = [0, 1, 0, 1]
    
    optimizers = [
        Optimizer.SGD,
        Optimizer.MOMENTUM,
        Optimizer.NESTEROV,
        Optimizer.ADAM,
        Optimizer.RMSPROP
    ]
    
    results = {}
    for opt in optimizers:
        model = Perceptron(num_inputs=2, optimizer=opt, learning_rate=0.1)
        model.train(data, labels, epochs=30, verbose=False)
        accuracy = model.evaluate(data, labels, detailed=False)[1]
        results[opt.value] = accuracy
        logger.info(f"  {opt.value}: {accuracy:.2%}")
    
    return all(acc > 0 for acc in results.values())


def test_regularization():
    """Test regularization techniques."""
    logger.info("Testing regularization...")
    
    data = [[0.1, 0.9, 0.5], [0.9, 0.1, 0.4], [0.2, 0.8, 0.6], [0.8, 0.2, 0.3]]
    labels = [0, 1, 0, 1]
    
    regularizations = [
        Regularization.NONE,
        Regularization.L1,
        Regularization.L2,
        Regularization.ELASTIC_NET
    ]
    
    results = {}
    for reg in regularizations:
        model = Perceptron(
            num_inputs=3,
            regularization=reg,
            reg_lambda=0.01,
            learning_rate=0.1
        )
        model.train(data, labels, epochs=30, verbose=False)
        accuracy = model.evaluate(data, labels, detailed=False)[1]
        results[reg.value] = accuracy
        logger.info(f"  {reg.value}: {accuracy:.2%}")
    
    return all(acc > 0 for acc in results.values())


def test_batch_normalization():
    """Test batch normalization."""
    logger.info("Testing batch normalization...")
    
    data = [[0.1, 0.9], [0.9, 0.1], [0.2, 0.8], [0.8, 0.2]]
    labels = [0, 1, 0, 1]
    
    model_without = Perceptron(num_inputs=2, use_batch_norm=False, learning_rate=0.1)
    model_without.train(data, labels, epochs=30, verbose=False)
    acc_without = model_without.evaluate(data, labels, detailed=False)[1]
    
    model_with = Perceptron(num_inputs=2, use_batch_norm=True, learning_rate=0.1)
    model_with.train(data, labels, epochs=30, verbose=False)
    acc_with = model_with.evaluate(data, labels, detailed=False)[1]
    
    logger.info(f"  Without batch norm: {acc_without:.2%}")
    logger.info(f"  With batch norm: {acc_with:.2%}")
    
    return acc_with > 0


def test_dropout():
    """Test dropout regularization."""
    logger.info("Testing dropout...")
    
    data = [[0.1, 0.9, 0.5], [0.9, 0.1, 0.4], [0.2, 0.8, 0.6], [0.8, 0.2, 0.3]]
    labels = [0, 1, 0, 1]
    
    model = Perceptron(
        num_inputs=3,
        dropout_rate=0.2,
        learning_rate=0.1
    )
    model.train(data, labels, epochs=30, verbose=False)
    accuracy = model.evaluate(data, labels, detailed=False)[1]
    
    logger.info(f"  Dropout accuracy: {accuracy:.2%}")
    return accuracy > 0


def test_callbacks():
    """Test training callbacks."""
    logger.info("Testing callbacks...")
    
    data = [[0.1, 0.9], [0.9, 0.1], [0.2, 0.8], [0.8, 0.2]]
    labels = [0, 1, 0, 1]
    val_data = ([[0.15, 0.85], [0.85, 0.15]], [0, 1])
    
    early_stop = EarlyStopping(patience=5, min_delta=0.001)
    lr_scheduler = LearningRateScheduler(lambda epoch, lr: lr * 0.95)
    reduce_lr = ReduceLROnPlateau(patience=3, factor=0.5)
    
    model = Perceptron(num_inputs=2, learning_rate=0.1)
    model.train(
        data, labels,
        epochs=100,
        validation_data=val_data,
        callbacks=[early_stop, lr_scheduler],
        verbose=False
    )
    
    logger.info(f"  Training stopped at epoch: {model.epoch_count}")
    return model.epoch_count < 100


def test_save_load():
    """Test model saving and loading."""
    logger.info("Testing save/load...")
    
    from ..utils.saver import save_model, load_model
    import os
    
    data = [[0.1, 0.9], [0.9, 0.1]]
    labels = [0, 1]
    
    model = Perceptron(num_inputs=2, learning_rate=0.1)
    model.train(data, labels, epochs=20, verbose=False)
    
    original_weights = model.weights.copy()
    original_bias = model.bias
    
    save_model(model, 'test_model.json')
    loaded_model = load_model('test_model.json', Perceptron)
    
    os.remove('test_model.json')
    
    weights_match = all(abs(w1 - w2) < 1e-6 for w1, w2 in zip(original_weights, loaded_model.weights))
    bias_match = abs(original_bias - loaded_model.bias) < 1e-6
    
    logger.info(f"  Weights match: {weights_match}")
    logger.info(f"  Bias match: {bias_match}")
    
    return weights_match and bias_match


def test_advanced_features():
    """Test all advanced features together."""
    logger.info("Testing advanced features...")
    
    complex_data = [
        [0.1, 0.9, 0.2], [0.2, 0.8, 0.3], [0.3, 0.7, 0.4],
        [0.8, 0.2, 0.7], [0.9, 0.1, 0.8], [0.7, 0.3, 0.9],
        [0.1, 0.2, 0.9], [0.2, 0.1, 0.8], [0.3, 0.3, 0.7]
    ]
    complex_labels = [0, 0, 0, 1, 1, 1, 0, 0, 0]
    
    model = Perceptron(
        num_inputs=3,
        learning_rate=0.01,
        activation=ActivationFunction.SWISH,
        optimizer=Optimizer.ADAM,
        loss_function=LossFunction.BINARY_CROSSENTROPY,
        regularization=Regularization.L2,
        reg_lambda=0.01,
        use_batch_norm=True,
        dropout_rate=0.2
    )
    
    callbacks = [
        EarlyStopping(patience=5, min_delta=0.001),
        LearningRateScheduler(lambda epoch, lr: lr * 0.99)
    ]
    
    model.train(
        training_inputs=complex_data,
        labels=complex_labels,
        epochs=100,
        batch_size=3,
        callbacks=callbacks,
        verbose=False
    )
    
    accuracy = model.evaluate(complex_data, complex_labels, detailed=False)[1]
    logger.info(f"  Advanced features accuracy: {accuracy:.2%}")
    
    return model


def run_all_tests():
    """Run all feature tests."""
    logger.info("="*70)
    logger.info("Running comprehensive feature tests...")
    logger.info("="*70)
    
    tests = [
        ("Basic Training", test_basic_training),
        ("All Activations", test_all_activations),
        ("All Optimizers", test_all_optimizers),
        ("Regularization", test_regularization),
        ("Batch Normalization", test_batch_normalization),
        ("Dropout", test_dropout),
        ("Callbacks", test_callbacks),
        ("Save/Load", test_save_load),
    ]
    
    results = {}
    for name, test_func in tests:
        try:
            result = test_func()
            results[name] = "PASS" if result else "FAIL"
            logger.info(f"{name}: {results[name]}\n")
        except Exception as e:
            results[name] = f"ERROR: {str(e)}"
            logger.error(f"{name}: {results[name]}\n")
    
    logger.info("="*70)
    logger.info("Test Summary:")
    for name, result in results.items():
        logger.info(f"  {name}: {result}")
    logger.info("="*70)
    
    passed = sum(1 for r in results.values() if r == "PASS")
    logger.info(f"Passed: {passed}/{len(tests)} tests")
    
    return results
