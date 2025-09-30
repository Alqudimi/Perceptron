Quick Start Guide

🚀 Installation

Requirements

· Python 3.7 or newer
· No external libraries required!

Download the Project

```bash
# Clone or download the project
cd advanced_perceptron
```

📝 Basic Example - Binary Classification

Step 1: Import the Library

```python
from advanced_perceptron import Perceptron, ActivationFunction, Optimizer
```

Step 2: Prepare Data

```python
# Simple training data (XOR problem)
training_data = [
    [0, 0],  # input 1
    [0, 1],  # input 2
    [1, 0],  # input 3
    [1, 1]   # input 4
]

# Corresponding labels
labels = [0, 0, 0, 1]  # XOR: only [1,1] gives 1
```

Step 3: Create Model

```python
model = Perceptron(
    num_inputs=2,              # number of inputs
    learning_rate=0.01,        # learning rate
    activation=ActivationFunction.RELU,  # activation function
    optimizer=Optimizer.ADAM   # optimization algorithm
)
```

Step 4: Training

```python
model.train(
    training_inputs=training_data,
    labels=labels,
    epochs=100,        # number of epochs
    batch_size=4,      # batch size
    verbose=True       # print progress
)
```

Step 5: Prediction

```python
# Test model on new data
prediction = model.predict([1, 1])
print(f"Prediction for [1, 1]: {prediction}")

# Get prediction probability
probability = model.predict_proba([1, 1])
print(f"Probability: {probability:.4f}")
```

Step 6: Evaluation

```python
loss, accuracy = model.evaluate(training_data, labels)
print(f"Accuracy: {accuracy:.2%}")
print(f"Loss: {loss:.4f}")
```

🎯 Intermediate Example - With Test Data

```python
from advanced_perceptron import Perceptron, ActivationFunction, Optimizer, LossFunction

# More complex data
train_data = [
    [0.1, 0.9, 0.5], [0.2, 0.8, 0.4], [0.3, 0.7, 0.6],
    [0.8, 0.2, 0.3], [0.9, 0.1, 0.2], [0.7, 0.3, 0.1]
]
train_labels = [0, 0, 0, 1, 1, 1]

# Validation data
val_data = [[0.15, 0.85, 0.45], [0.75, 0.25, 0.25]]
val_labels = [0, 1]

# Create advanced model
model = Perceptron(
    num_inputs=3,
    learning_rate=0.01,
    activation=ActivationFunction.SIGMOID,
    optimizer=Optimizer.ADAM,
    loss_function=LossFunction.BINARY_CROSSENTROPY
)

# Training with validation data
model.train(
    training_inputs=train_data,
    labels=train_labels,
    epochs=50,
    batch_size=3,
    validation_data=(val_data, val_labels),
    verbose=True
)

# Evaluation
train_loss, train_acc = model.evaluate(train_data, train_labels)
val_loss, val_acc = model.evaluate(val_data, val_labels)

print(f"\nTraining Accuracy: {train_acc:.2%}")
print(f"Validation Accuracy: {val_acc:.2%}")
```

🔧 Advanced Example - With All Features

```python
from advanced_perceptron import Perceptron, ActivationFunction, Optimizer, LossFunction, Regularization
from advanced_perceptron.training.callbacks import EarlyStopping, LearningRateScheduler

# Create model with advanced features
model = Perceptron(
    num_inputs=3,
    learning_rate=0.01,
    activation=ActivationFunction.SWISH,      # modern activation function
    optimizer=Optimizer.ADAM,                 # best optimizer
    loss_function=LossFunction.BINARY_CROSSENTROPY,
    regularization=Regularization.L2,         # L2 regularization
    reg_lambda=0.01,                          # regularization strength
    use_batch_norm=True,                      # batch normalization
    dropout_rate=0.2                          # dropout rate
)

# Setup Callbacks
callbacks = [
    # Stop training if model doesn't improve
    EarlyStopping(
        patience=10,              # wait 10 epochs
        min_delta=0.001,         # minimum improvement
        restore_best_weights=True # restore best weights
    ),
    
    # Gradually reduce learning rate
    LearningRateScheduler(
        lambda epoch, lr: lr * 0.99  # reduce 1% each epoch
    )
]

# Training
model.train(
    training_inputs=train_data,
    labels=train_labels,
    epochs=100,
    batch_size=3,
    validation_data=(val_data, val_labels),
    callbacks=callbacks,
    verbose=True
)

# Display model summary
model.summary()
```

💾 Save and Load Model

Save Model

```python
from advanced_perceptron.utils.saver import save_model

# Save trained model
save_model(model, 'my_trained_model.json')
```

Load Model

```python
from advanced_perceptron.utils.saver import load_model
from advanced_perceptron import Perceptron

# Load saved model
loaded_model = load_model('my_trained_model.json', Perceptron)

# Use loaded model
prediction = loaded_model.predict([0.5, 0.5, 0.5])
```

📊 Performance Measurement

```python
from advanced_perceptron.experiments.benchmark import performance_benchmark

# Compare different settings
results = performance_benchmark(
    test_data=train_data,
    test_labels=train_labels,
    epochs=50,
    verbose=True
)
```

🧪 Run Ready Examples

Run Full Demo

```bash
python3 main.py
```

Displays:

· Advanced model creation
· Training with callbacks
· Evaluation and prediction
· Save and load
· Performance measurement

Run Test Suite

```bash
python3 test.py
```

Tests:

· All activation functions
· All optimizers
· Regularization techniques
· Batch Normalization
· Dropout
· Callbacks
· Save/Load

🎨 Model Customization

Choose Activation Function

```python
# For binary classification
activation=ActivationFunction.SIGMOID

# For general problems
activation=ActivationFunction.RELU

# For best performance
activation=ActivationFunction.SWISH
```

Choose Optimizer

```python
# Simple and fast
optimizer=Optimizer.SGD

# Generally good performance
optimizer=Optimizer.MOMENTUM

# Best in most cases
optimizer=Optimizer.ADAM
```

Choose Loss Function

```python
# For regression
loss_function=LossFunction.MSE

# For binary classification
loss_function=LossFunction.BINARY_CROSSENTROPY

# For support vector machines
loss_function=LossFunction.HINGE
```

⚙️ Parameter Tuning

Learning Rate

· Too large: Model may not converge
· Too small: Very slow training
· Recommended: Start with 0.01 or 0.001

Batch Size

· Small (4-16): Frequent updates, may be noisy
· Medium (32-64): Good balance
· Large (128+): Stable updates, needs more memory

Number of Epochs

· Too few: Doesn't learn enough
· Too many: Potential overfitting
· Tip: Use EarlyStopping

🔍 Practical Tips

1. Start Simple: Try a simple model first
2. Monitor Loss: Should decrease over time
3. Use Validation: Prevent overfitting
4. Try Different Settings: Compare performance
5. Save Best Model: Use ModelCheckpoint

⚠️ Common Issues and Solutions

Problem: Model Not Learning

Solutions:

· Reduce learning rate
· Try different optimizer (Adam is usually good)
· Check data

Problem: Overfitting

Solutions:

· Use Dropout
· Add regularization (L1 or L2)
· Reduce number of epochs
· Use more training data

Problem: Slow Training

Solutions:

· Increase batch size
· Use ReLU instead of Sigmoid
· Reduce number of epochs

📖 Next Steps

1. Read 03_Core_Components.md for deeper understanding
2. Review 04_Training_System.md for training details
3. Try examples in 05_Advanced_Examples.md
4. Refer to 06_API_Reference.md when needed