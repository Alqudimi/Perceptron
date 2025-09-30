Complete API Reference

📚 Overview

This reference contains complete documentation for all classes and functions in the library.

🎯 Main Class: Perceptron

Location

```python
from advanced_perceptron import Perceptron
```

Constructor

```python
Perceptron(
    num_inputs: int,
    learning_rate: float = 0.01,
    activation: ActivationFunction = ActivationFunction.RELU,
    optimizer: Optimizer = Optimizer.ADAM,
    loss_function: LossFunction = LossFunction.MSE,
    regularization: Regularization = Regularization.L2,
    reg_lambda: float = 0.01,
    use_batch_norm: bool = False,
    dropout_rate: float = 0.0
)
```

Parameters:

· num_inputs (int): Number of inputs (required)
· learning_rate (float): Learning rate (default: 0.01)
· activation (ActivationFunction): Activation function (default: RELU)
· optimizer (Optimizer): Optimization algorithm (default: ADAM)
· loss_function (LossFunction): Loss function (default: MSE)
· regularization (Regularization): Regularization type (default: L2)
· reg_lambda (float): Regularization strength (default: 0.01)
· use_batch_norm (bool): Use batch normalization (default: False)
· dropout_rate (float): Dropout rate 0-1 (default: 0.0)

Example:

```python
model = Perceptron(
    num_inputs=10,
    learning_rate=0.001,
    activation=ActivationFunction.SWISH,
    optimizer=Optimizer.ADAM,
    use_batch_norm=True,
    dropout_rate=0.2
)
```

---

Methods

1. train()

Train the model on data.

```python
model.train(
    training_inputs: List[List[float]],
    labels: List[float],
    epochs: int = 100,
    batch_size: int = 32,
    validation_data: Tuple[List, List] = None,
    callbacks: List[Callback] = None,
    verbose: bool = True
) -> None
```

Parameters:

· training_inputs: Training data (list of lists)
· labels: Labels (list of numbers)
· epochs: Number of training epochs (default: 100)
· batch_size: Batch size (default: 32)
· validation_data: Optional validation data (default: None)
· callbacks: List of callbacks (default: None)
· verbose: Print progress (default: True)

Example:

```python
model.train(
    training_inputs=[[1, 2], [3, 4]],
    labels=[0, 1],
    epochs=100,
    batch_size=16,
    validation_data=(val_data, val_labels),
    callbacks=[EarlyStopping(patience=10)],
    verbose=True
)
```

---

2. predict()

Predict the class of input.

```python
model.predict(
    inputs: List[float],
    return_confidence: bool = False
) -> Union[int, Tuple[int, float]]
```

Parameters:

· inputs: List of inputs
· return_confidence: Also return confidence (default: False)

Return Value:

· If return_confidence=False: Predicted class (0 or 1)
· If return_confidence=True: (Class, confidence)

Example:

```python
# Simple prediction
prediction = model.predict([0.5, 0.8])
print(f"Class: {prediction}")  # 0 or 1

# With confidence
prediction, confidence = model.predict([0.5, 0.8], return_confidence=True)
print(f"Class: {prediction}, Confidence: {confidence:.2%}")
```

---

3. predict_proba()

Get raw probability.

```python
model.predict_proba(inputs: List[float]) -> float
```

Parameters:

· inputs: List of inputs

Return Value:

· Probability (0 to 1)

Example:

```python
probability = model.predict_proba([0.5, 0.8])
print(f"Probability: {probability:.4f}")
```

---

4. evaluate()

Evaluate model performance.

```python
model.evaluate(
    test_inputs: List[List[float]],
    test_labels: List[float],
    detailed: bool = True
) -> Tuple[float, float]
```

Parameters:

· test_inputs: Test data
· test_labels: Test labels
· detailed: Print detailed results (default: True)

Return Value:

· (Average loss, Accuracy)

Example:

```python
loss, accuracy = model.evaluate(test_data, test_labels)
print(f"Loss: {loss:.4f}, Accuracy: {accuracy:.2%}")
```

---

5. summary()

Print model summary.

```python
model.summary() -> None
```

Example:

```python
model.summary()
```

Output:

```
======================================================================
Advanced Perceptron Summary - Mini Neural Network System
======================================================================
Architecture:
  Inputs: 10 → Perceptron → Outputs: 1
  Batch Norm: True, Dropout: 0.2
Settings:
  Activation: swish
  Optimizer: adam
  Loss: binary_crossentropy
  Regularization: l2 (λ=0.01)
...
```

---

Properties

training_history

```python
model.training_history: Dict[str, List[float]]
```

Training history contains:

· train_loss: Training loss per epoch
· train_accuracy: Training accuracy per epoch
· val_loss: Validation loss per epoch
· val_accuracy: Validation accuracy per epoch
· learning_rates: Learning rates per epoch
· gradient_norms: Gradient norms
· weight_norms: Weight norms
· epoch_times: Time per epoch

Example:

```python
# Last loss
last_loss = model.training_history['train_loss'][-1]

# Plot learning curve
import matplotlib.pyplot as plt
plt.plot(model.training_history['train_loss'])
plt.title('Training Loss')
plt.show()
```

---

📊 Enumerations

ActivationFunction

```python
from advanced_perceptron import ActivationFunction

# Available values:
ActivationFunction.STEP
ActivationFunction.SIGMOID
ActivationFunction.TANH
ActivationFunction.RELU
ActivationFunction.LEAKY_RELU
ActivationFunction.ELU
ActivationFunction.SWISH
ActivationFunction.SOFTMAX
```

Example:

```python
model = Perceptron(
    num_inputs=5,
    activation=ActivationFunction.SWISH
)
```

---

Optimizer

```python
from advanced_perceptron import Optimizer

# Available values:
Optimizer.SGD
Optimizer.MOMENTUM
Optimizer.NESTEROV
Optimizer.ADAGRAD
Optimizer.RMSPROP
Optimizer.ADAM
```

Example:

```python
model = Perceptron(
    num_inputs=5,
    optimizer=Optimizer.ADAM
)
```

---

LossFunction

```python
from advanced_perceptron import LossFunction

# Available values:
LossFunction.MSE
LossFunction.BINARY_CROSSENTROPY
LossFunction.CATEGORICAL_CROSSENTROPY
LossFunction.HINGE
```

Example:

```python
model = Perceptron(
    num_inputs=5,
    loss_function=LossFunction.BINARY_CROSSENTROPY
)
```

---

Regularization

```python
from advanced_perceptron import Regularization

# Available values:
Regularization.NONE
Regularization.L1
Regularization.L2
Regularization.ELASTIC_NET
```

Example:

```python
model = Perceptron(
    num_inputs=5,
    regularization=Regularization.L2,
    reg_lambda=0.01
)
```

---

🔄 Callbacks

EarlyStopping

```python
from advanced_perceptron.training.callbacks import EarlyStopping

EarlyStopping(
    patience: int = 10,
    min_delta: float = 0.001,
    restore_best_weights: bool = True,
    monitor: str = 'val_loss'
)
```

Parameters:

· patience: Number of epochs to wait
· min_delta: Minimum improvement
· restore_best_weights: Restore best weights
· monitor: Metric to monitor

Example:

```python
early_stop = EarlyStopping(patience=15, min_delta=0.0001)
model.train(data, labels, callbacks=[early_stop])
```

---

ModelCheckpoint

```python
from advanced_perceptron.training.callbacks import ModelCheckpoint

ModelCheckpoint(
    filepath: str = 'checkpoint.json',
    monitor: str = 'val_loss',
    save_best_only: bool = True,
    mode: str = 'min'
)
```

Parameters:

· filepath: Save path
· monitor: Metric to monitor
· save_best_only: Save only the best
· mode: 'min' or 'max'

Example:

```python
checkpoint = ModelCheckpoint(
    filepath='best_model.json',
    monitor='val_accuracy',
    mode='max'
)
model.train(data, labels, callbacks=[checkpoint])
```

---

LearningRateScheduler

```python
from advanced_perceptron.training.callbacks import LearningRateScheduler

LearningRateScheduler(
    schedule: Callable[[int, float], float]
)
```

Parameters:

· schedule: Function that takes (epoch, lr) and returns new lr

Example:

```python
# Reduce 5% each epoch
scheduler = LearningRateScheduler(lambda epoch, lr: lr * 0.95)

# Step decay
from advanced_perceptron.training.callbacks import step_decay
scheduler = LearningRateScheduler(
    lambda e, lr: step_decay(e, lr, drop_rate=0.5, epochs_drop=10)
)

model.train(data, labels, callbacks=[scheduler])
```

---

ReduceLROnPlateau

```python
from advanced_perceptron.training.callbacks import ReduceLROnPlateau

ReduceLROnPlateau(
    monitor: str = 'val_loss',
    factor: float = 0.5,
    patience: int = 5,
    min_lr: float = 1e-7,
    mode: str = 'min'
)
```

Parameters:

· monitor: Metric to monitor
· factor: Reduction factor
· patience: Epochs before reduction
· min_lr: Minimum learning rate
· mode: 'min' or 'max'

Example:

```python
reduce_lr = ReduceLROnPlateau(factor=0.5, patience=10)
model.train(data, labels, callbacks=[reduce_lr])
```

---

💾 Saving and Loading

save_model()

```python
from advanced_perceptron.utils.saver import save_model

save_model(model: Perceptron, filepath: str) -> None
```

Parameters:

· model: Perceptron model
· filepath: Save path (JSON)

Example:

```python
save_model(model, 'my_model.json')
```

---

load_model()

```python
from advanced_perceptron.utils.saver import load_model

load_model(
    filepath: str,
    perceptron_class: Type[Perceptron]
) -> Perceptron
```

Parameters:

· filepath: File path
· perceptron_class: Perceptron class

Return Value:

· Loaded Perceptron model

Example:

```python
loaded_model = load_model('my_model.json', Perceptron)
```

---

🧪 Benchmarking and Testing

performance_benchmark()

```python
from advanced_perceptron.experiments.benchmark import performance_benchmark

performance_benchmark(
    test_data: List = None,
    test_labels: List = None,
    epochs: int = 50,
    verbose: bool = True
) -> List[Dict]
```

Parameters:

· test_data: Test data (default: XOR)
· test_labels: Labels
· epochs: Number of epochs
· verbose: Print results

Return Value:

· List of results for each configuration

Example:

```python
results = performance_benchmark(
    test_data=[[0, 0], [0, 1], [1, 0], [1, 1]],
    test_labels=[0, 0, 0, 1],
    epochs=100,
    verbose=True
)
```

---

run_all_tests()

```python
from advanced_perceptron.experiments.test_features import run_all_tests

run_all_tests() -> Dict[str, str]
```

Return Value:

· Dictionary with test results

Example:

```python
results = run_all_tests()
for test_name, status in results.items():
    print(f"{test_name}: {status}")
```

---

📝 Important Notes

1. Data Types

· All data should be Python lists
· Inputs: List[List[float]]
· Labels: List[float] (0 or 1 for classification)

2. Data Normalization

· Prefer normalizing inputs to range [0, 1] or [-1, 1]
· Especially with Sigmoid or Tanh

3. Batch Size

· Small batch: More updates, may be noisy
· Large batch: Stable updates, needs more memory

4. Learning Rate

· Too small: Slow
· Too large: May not converge
· Start with 0.01 or 0.001

5. Number of Epochs

· Use EarlyStopping instead of fixed number
· Monitor validation loss

---

🔗 Useful Links

· 01_Overview.md: Introduction and features
· 02_Quick_Start_Guide.md: Quick start
· 03_Core_Components.md: Component explanations
· 04_Training_System.md: Advanced training system
· 05_Advanced_Examples.md: Practical examples

---

📞 Support

For questions or problems:

1. Review examples in 05_Advanced_Examples.md
2. Check the source code
3. Run test.py to verify library functionality

---

Note: This documentation matches the current version of the library. Some details may change in future versions.