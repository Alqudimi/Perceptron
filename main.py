from perceptron.layers.perceptron import Perceptron
from perceptron.core.activations import ActivationFunction
from perceptron.core.optimizers import Optimizer
from perceptron.core.losses import LossFunction
from perceptron.core.regularizers import Regularization
from perceptron.training.callbacks import EarlyStopping, LearningRateScheduler, ModelCheckpoint
from perceptron.utils.saver import save_model, load_model
from perceptron.utils.logger import logger
from perceptron.experiments.benchmark import performance_benchmark
from perceptron.experiments.test_features import test_advanced_features


def main():
    """
    Main demonstration of the Advanced Perceptron system.
    
    This demonstrates:
    - Building a model with advanced features
    - Training with callbacks
    - Evaluation
    - Model persistence (save/load)
    - Benchmarking
    """
    logger.info("Advanced Perceptron System - Professional AI Library")
    logger.info("="*80)
    
    logger.info("\n1. Creating Advanced Perceptron Model")
    logger.info("-"*80)
    
    complex_data = [
        [0.1, 0.9, 0.2], [0.2, 0.8, 0.3], [0.3, 0.7, 0.4],
        [0.8, 0.2, 0.7], [0.9, 0.1, 0.8], [0.7, 0.3, 0.9],
        [0.1, 0.2, 0.9], [0.2, 0.1, 0.8], [0.3, 0.3, 0.7],
        [0.6, 0.4, 0.8], [0.5, 0.5, 0.6], [0.4, 0.6, 0.5]
    ]
    complex_labels = [0, 0, 0, 1, 1, 1, 0, 0, 0, 1, 0, 1]
    
    val_data = [[0.15, 0.85, 0.25], [0.75, 0.25, 0.75]]
    val_labels = [0, 1]
    
    model = Perceptron(
        num_inputs=3,
        learning_rate=0.01,
        activation=ActivationFunction.SWISH,
        optimizer=Optimizer.ADAM,
        loss_function=LossFunction.BINARY_CROSSENTROPY,
        regularization=Regularization.L2,
        reg_lambda=0.01,
        use_batch_norm=True,
        dropout_rate=0.1
    )
    
    logger.info("\n2. Training with Advanced Callbacks")
    logger.info("-"*80)
    
    callbacks = [
        EarlyStopping(patience=10, min_delta=0.001, restore_best_weights=True),
        LearningRateScheduler(lambda epoch, lr: lr * 0.99),
        ModelCheckpoint(filepath='best_model.json', monitor='val_loss', save_best_only=True)
    ]
    
    model.train(
        training_inputs=complex_data,
        labels=complex_labels,
        epochs=100,
        batch_size=4,
        validation_data=(val_data, val_labels),
        callbacks=callbacks,
        verbose=True
    )
    
    logger.info("\n3. Model Evaluation")
    logger.info("-"*80)
    
    test_loss, test_accuracy = model.evaluate(complex_data, complex_labels, detailed=True)
    
    logger.info("\n4. Making Predictions")
    logger.info("-"*80)
    
    test_samples = [
        [0.1, 0.9, 0.2],
        [0.9, 0.1, 0.8],
        [0.5, 0.5, 0.5]
    ]
    
    for sample in test_samples:
        prediction, confidence = model.predict(sample, return_confidence=True)
        probability = model.predict_proba(sample)
        logger.info(f"Input: {sample}")
        logger.info(f"  Prediction: {prediction}, Confidence: {confidence:.2%}, Probability: {probability:.4f}")
    
    logger.info("\n5. Saving Model")
    logger.info("-"*80)
    
    save_model(model, 'advanced_perceptron_model.json')
    
    logger.info("\n6. Loading Model")
    logger.info("-"*80)
    
    loaded_model = load_model('advanced_perceptron_model.json', Perceptron)
    loaded_accuracy = loaded_model.evaluate(complex_data, complex_labels, detailed=False)[1]
    logger.info(f"Loaded model accuracy: {loaded_accuracy:.2%}")
    
    logger.info("\n7. Model Summary")
    logger.info("-"*80)
    
    model.summary()
    
    logger.info("\n8. Performance Benchmark")
    logger.info("-"*80)
    
    benchmark_results = performance_benchmark(
        test_data=[[0, 0], [0, 1], [1, 0], [1, 1]],
        test_labels=[0, 0, 0, 1],
        epochs=50,
        verbose=True
    )
    
    logger.info("\n9. Testing Advanced Features")
    logger.info("-"*80)
    
    advanced_model = test_advanced_features()
    
    logger.info("\n" + "="*80)
    logger.info("Demonstration Complete!")
    logger.info("="*80)


if __name__ == "__main__":
    main()
