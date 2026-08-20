# Advanced Perceptron Neural Network Library

A professional-grade neural network library implementing an advanced single-layer perceptron from scratch in pure Python. This library provides a comprehensive machine learning framework with support for multiple activation functions, optimizers, loss functions, regularization techniques, and advanced training utilities.

## ًںŒں Features

### Core Components
- **8 Activation Functions**: Step, Sigmoid, Tanh, ReLU, Leaky ReLU, ELU, Swish, Softmax
- **6 Optimization Algorithms**: SGD, Momentum, Nesterov, AdaGrad, RMSprop, Adam
- **4 Loss Functions**: MSE, Binary Cross-Entropy, Categorical Cross-Entropy, Hinge
- **4 Regularization Techniques**: None, L1, L2, Elastic Net

### Advanced Features
- **Batch Normalization**: For training stability
- **Dropout Regularization**: To prevent overfitting
- **Smart Weight Initialization**: He initialization for ReLU, Xavier for sigmoid/tanh
- **Training Callbacks**: EarlyStopping, ModelCheckpoint, LearningRateScheduler, ReduceLROnPlateau
- **Training History Tracking**: Comprehensive metrics logging
- **Model Persistence**: Save/load models in JSON format
- **Performance Benchmarking**: Compare configurations and optimizers

## ًں“¦ Installation

This library has **no external dependencies** and uses only Python standard library. Simply clone or download the repository:

```bash
git clone https://github.com/Alqudimi/Perceptron.git
cd advanced_perceptron
```

**Requirements**: Python 3.7 or higher

## ًںڑ€ Quick Start

### Basic Usage

```python
from advanced_perceptron import Perceptron, ActivationFunction, Optimizer

# Create a perceptron
model = Perceptron(
    num_inputs=2,
    learning_rate=0.01,
    activation=ActivationFunction.RELU,
    optimizer=Optimizer.ADAM
)

# Training data (XOR problem)
data = [[0, 0], [0, 1], [1, 0], [1, 1]]
labels = [0, 0, 0, 1]

# Train the model
model.train(data, labels, epochs=100, batch_size=4)

# Make predictions
prediction = model.predict([1, 1])
print(f"Prediction: {prediction}")

# Evaluate the model
loss, accuracy = model.evaluate(data, labels)
print(f"Accuracy: {accuracy:.2%}")
```

### Advanced Usage with Callbacks

```python
from advanced_perceptron import Perceptron, ActivationFunction, Optimizer, LossFunction, Regularization
from advanced_perceptron.training.callbacks import EarlyStopping, ModelCheckpoint, LearningRateScheduler

# Create advanced model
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

# Setup callbacks
callbacks = [
    EarlyStopping(patience=10, min_delta=0.001),
    ModelCheckpoint(filepath='best_model.json', save_best_only=True),
    LearningRateScheduler(lambda epoch, lr: lr * 0.99)
]

# Train with validation data
model.train(
    training_inputs=train_data,
    labels=train_labels,
    epochs=100,
    batch_size=32,
    validation_data=(val_data, val_labels),
    callbacks=callbacks,
    verbose=True
)
```

### Model Persistence

```python
from advanced_perceptron.utils.saver import save_model, load_model

# Save trained model
save_model(model, 'my_model.json')

# Load model later
loaded_model = load_model('my_model.json', Perceptron)
```

## ًں“ٹ Running Examples

### Run Full Demonstration
```bash
python3 main.py
```
This demonstrates:
- Model creation with advanced features
- Training with callbacks
- Evaluation and predictions
- Model saving/loading
- Performance benchmarking

### Run Test Suite
```bash
python3 test.py
```
Comprehensive tests for all features including:
- Activation functions
- Optimizers
- Regularization
- Batch normalization
- Dropout
- Callbacks
- Model persistence
- Performance benchmarks

## ًں“پ Project Structure

```
advanced_perceptron/
â”œâ”€â”„1¤7 core/                   # Core neural network components
â”„1¤7   â”œâ”€â”„1¤7 activations.py     # Activation functions
â”„1¤7   â”œâ”€â”„1¤7 losses.py          # Loss functions
â”„1¤7   â”œâ”€â”„1¤7 optimizers.py      # Optimization algorithms
â”„1¤7   â””â”€â”„1¤7 regularizers.py    # Regularization techniques
â”œâ”€â”„1¤7 layers/                 # Model layers
â”„1¤7   â””â”€â”„1¤7 perceptron.py      # Perceptron implementation
â”œâ”€â”„1¤7 training/               # Training infrastructure
â”„1¤7   â”œâ”€â”„1¤7 trainer.py         # Training orchestration
â”„1¤7   â”œâ”€â”„1¤7 history.py         # Metrics tracking
â”„1¤7   â””â”€â”„1¤7 callbacks.py       # Training callbacks
â”œâ”€â”„1¤7 utils/                  # Utility functions
â”„1¤7   â”œâ”€â”„1¤7 initializer.py     # Weight initialization
â”„1¤7   â”œâ”€â”„1¤7 saver.py           # Model persistence
â”„1¤7   â””â”€â”„1¤7 logger.py          # Logging utilities
â””â”€â”„1¤7 experiments/            # Testing and benchmarking
    â”œâ”€â”„1¤7 benchmark.py       # Performance benchmarks
    â””â”€â”„1¤7 test_features.py   # Unit tests
```

## ًںژ¯ Key Concepts

### Activation Functions
Control the output of neurons and introduce non-linearity:
- **Sigmoid**: Smooth, outputs between 0 and 1
- **Tanh**: Similar to sigmoid, outputs between -1 and 1
- **ReLU**: Fast, avoids vanishing gradients
- **Leaky ReLU**: ReLU variant that doesn't "die"
- **Swish**: Self-gated activation function

### Optimizers
Algorithms for updating weights during training:
- **SGD**: Simple, stable baseline
- **Momentum**: Accelerates convergence
- **Adam**: Adaptive learning rates, often best default
- **RMSprop**: Good for recurrent architectures

### Regularization
Techniques to prevent overfitting:
- **L1**: Promotes sparsity in weights
- **L2**: Penalizes large weights
- **Dropout**: Randomly drops neurons during training
- **Batch Normalization**: Normalizes layer inputs

## ًں”¬ Performance Benchmarking

The library includes comprehensive benchmarking tools:

```python
from advanced_perceptron.experiments.benchmark import performance_benchmark

# Compare different configurations
results = performance_benchmark(
    test_data=data,
    test_labels=labels,
    epochs=50,
    verbose=True
)
```

## ًں“ڑ Documentation

Comprehensive documentation is available in the `docs/` folder (in Arabic):
- Architecture overview
- Core components guide
- Training system guide
- Usage examples
- API reference

## ًں§ھ Testing

All components are thoroughly tested:
- âœ„1¤7 All activation functions
- âœ„1¤7 All optimizers
- âœ„1¤7 All loss functions
- âœ„1¤7 Regularization techniques
- âœ„1¤7 Batch normalization
- âœ„1¤7 Dropout
- âœ„1¤7 Training callbacks
- âœ„1¤7 Model persistence

Run tests with:
```bash
python3 test.py
```

## ًں¤‌ Contributing

This is an educational implementation designed to demonstrate fundamental neural network concepts. Contributions for improvements are welcome!

## ًں“„ License

This project is provided as-is for educational purposes.

## ًںژ“ Educational Purpose

This library is built from scratch using only Python's standard library to demonstrate:
- How neural networks work under the hood
- Implementation of various optimization algorithms
- Training techniques and callbacks
- Best practices for ML library architecture

Perfect for students and researchers who want to understand the mathematics and implementation details behind neural networks!

## ًں“§ Support

For questions, issues, or suggestions, please refer to the documentation in the `docs/` folder.
