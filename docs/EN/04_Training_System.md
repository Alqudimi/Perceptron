Advanced Training System

📚 Overview

The training system in the library is designed to be flexible and robust, with support for advanced features like callbacks, batch normalization, and dropout.

🏗️ Training System Components

1. Trainer

Location: training/trainer.py

The trainer coordinates the entire training process.

Responsibilities:

· Managing the training loop
· Splitting data into batches
· Calculating loss and accuracy
· Executing callbacks
· Validation data handling

Usage Example:

```python
from advanced_perceptron.training.trainer import Trainer

trainer = Trainer(model)
trainer.train(
    training_inputs=data,
    labels=labels,
    epochs=100,
    batch_size=32
)
```

---

2. Training History

Location: training/history.py

Tracks all metrics during training.

Tracked Metrics:

· Train Loss
· Train Accuracy
· Validation Loss
· Validation Accuracy
· Learning Rates
· Gradient Norms
· Weight Norms
· Epoch Times

Accessing History:

```python
# Get complete history
history = model.training_history

# Last loss
last_loss = history['train_loss'][-1]

# Best accuracy
best_accuracy = max(history['train_accuracy'])

# Display progress
import matplotlib.pyplot as plt
plt.plot(history['train_loss'])
plt.title('Training Loss')
plt.show()
```

---

3. Callbacks

Location: training/callbacks.py

Callbacks allow advanced control over the training process.

🔧 Available Callbacks

1. EarlyStopping

Purpose: Automatically stop training when improvement stops

Parameters:

· patience: Number of epochs to wait before stopping
· min_delta: Minimum change to qualify as improvement
· restore_best_weights: Restore best weights
· monitor: Metric to monitor ('val_loss' or 'val_accuracy')

Example:

```python
from advanced_perceptron.training.callbacks import EarlyStopping

early_stop = EarlyStopping(
    patience=10,              # Wait 10 epochs
    min_delta=0.001,         # At least 0.001 improvement
    restore_best_weights=True, # Restore best weights
    monitor='val_loss'       # Monitor validation loss
)

model.train(
    data, labels,
    validation_data=(val_data, val_labels),
    callbacks=[early_stop]
)
```

When to use:

· Always! Prevents overfitting
· When you don't know the optimal number of epochs
· To save training time

---

2. ModelCheckpoint

Purpose: Automatically save model when it improves

Parameters:

· filepath: Save path
· monitor: Metric to monitor
· save_best_only: Save only the best
· mode: 'min' or 'max'

Example:

```python
from advanced_perceptron.training.callbacks import ModelCheckpoint

checkpoint = ModelCheckpoint(
    filepath='best_model.json',
    monitor='val_accuracy',
    save_best_only=True,
    mode='max'  # We want highest accuracy
)

model.train(
    data, labels,
    validation_data=(val_data, val_labels),
    callbacks=[checkpoint]
)
```

Benefits:

· Never lose your best model
· Automatic saving
· Can resume training

---

3. LearningRateScheduler

Purpose: Change learning rate during training

Schedule Types:

a) Step Decay

```python
from advanced_perceptron.training.callbacks import LearningRateScheduler, step_decay

scheduler = LearningRateScheduler(
    lambda epoch, lr: step_decay(epoch, lr, drop_rate=0.5, epochs_drop=10)
)
# Reduces learning rate by half every 10 epochs
```

b) Exponential Decay

```python
from advanced_perceptron.training.callbacks import exponential_decay

scheduler = LearningRateScheduler(
    lambda epoch, lr: exponential_decay(epoch, lr, decay_rate=0.96)
)
# Reduces learning rate by 4% each epoch
```

c) Cosine Annealing

```python
from advanced_perceptron.training.callbacks import cosine_annealing

scheduler = LearningRateScheduler(
    lambda epoch, lr: cosine_annealing(epoch, lr, T_max=100)
)
# Follows cosine curve
```

d) Custom

```python
scheduler = LearningRateScheduler(
    lambda epoch, lr: lr * 0.99  # Reduce 1% each epoch
)
```

When to use:

· For long training sessions
· When training plateaus
· To improve final performance

---

4. ReduceLROnPlateau

Purpose: Automatically reduce learning rate when improvement plateaus

Parameters:

· monitor: Metric to monitor
· factor: Reduction factor
· patience: Epochs before reduction
· min_lr: Minimum learning rate

Example:

```python
from advanced_perceptron.training.callbacks import ReduceLROnPlateau

reduce_lr = ReduceLROnPlateau(
    monitor='val_loss',
    factor=0.5,           # Reduce to half
    patience=5,           # After 5 epochs without improvement
    min_lr=1e-7          # Don't go below this
)

model.train(
    data, labels,
    validation_data=(val_data, val_labels),
    callbacks=[reduce_lr]
)
```

Benefits:

· Fully automatic
· Helps escape plateaus
· No manual tuning needed

---

🎯 Advanced Training Techniques

1. Batch Normalization

What is it?
A technique that normalizes inputs to each batch.

Benefits:

· Faster training
· Higher learning rates
· Less sensitive to initialization
· Light regularization

How to use:

```python
model = Perceptron(
    num_inputs=10,
    use_batch_norm=True  # Enable batch normalization
)
```

When to use:

· Deep networks
· When training is unstable
· To speed up training

Notes:

· Behaves differently during training and testing
· Adds learnable parameters (γ and β)

---

2. Dropout

What is it?
A technique that randomly drops some neurons during training.

Benefits:

· Effectively prevents overfitting
· Encourages learning of independent features
· Like training multiple networks simultaneously

How to use:

```python
model = Perceptron(
    num_inputs=10,
    dropout_rate=0.2  # Drop 20% of neurons
)
```

Recommended Dropout Rates:

· 0.2-0.3: For first layers
· 0.5: For middle layers
· 0.0-0.2: For last layers

When to use:

· When overfitting occurs
· With limited training data
· For large networks

Notes:

· Automatically disabled during testing
· Uses Inverted Dropout (divide by 1-rate)

---

📊 Training Strategies

1. Basic Training

```python
model.train(
    training_inputs=data,
    labels=labels,
    epochs=100,
    batch_size=32,
    verbose=True
)
```

2. Training with Validation

```python
model.train(
    training_inputs=train_data,
    labels=train_labels,
    epochs=100,
    batch_size=32,
    validation_data=(val_data, val_labels),
    verbose=True
)
```

3. Training with Callbacks

```python
callbacks = [
    EarlyStopping(patience=10),
    ModelCheckpoint('best_model.json'),
    ReduceLROnPlateau(patience=5)
]

model.train(
    training_inputs=train_data,
    labels=train_labels,
    epochs=200,
    batch_size=32,
    validation_data=(val_data, val_labels),
    callbacks=callbacks,
    verbose=True
)
```

4. Full Advanced Training

```python
# Model with all features
model = Perceptron(
    num_inputs=20,
    learning_rate=0.001,
    activation=ActivationFunction.SWISH,
    optimizer=Optimizer.ADAM,
    loss_function=LossFunction.BINARY_CROSSENTROPY,
    regularization=Regularization.L2,
    reg_lambda=0.01,
    use_batch_norm=True,
    dropout_rate=0.3
)

# Advanced callbacks
callbacks = [
    EarlyStopping(
        patience=15,
        min_delta=0.0001,
        restore_best_weights=True
    ),
    ModelCheckpoint(
        filepath='models/best_model_{epoch}.json',
        save_best_only=True
    ),
    LearningRateScheduler(
        lambda epoch, lr: lr * 0.98
    )
]

# Training
model.train(
    training_inputs=train_data,
    labels=train_labels,
    epochs=300,
    batch_size=64,
    validation_data=(val_data, val_labels),
    callbacks=callbacks,
    verbose=True
)
```

---

🔍 Monitoring Training

1. Training Output

```
Epoch   0 | Loss: 0.6931 | Acc: 50.00%, Val Loss: 0.7012, Val Acc: 48.50% | Time: 0.005s | LR: 0.010000
Epoch  10 | Loss: 0.4523 | Acc: 78.30%, Val Loss: 0.4891, Val Acc: 75.20% | Time: 0.004s | LR: 0.009512
Epoch  20 | Loss: 0.3245 | Acc: 85.60%, Val Loss: 0.3678, Val Acc: 82.10% | Time: 0.004s | LR: 0.009048
```

2. Examining History

```python
# Last 10 loss values
print(model.training_history['train_loss'][-10:])

# Plot learning curve
import matplotlib.pyplot as plt

plt.figure(figsize=(12, 4))

# Loss
plt.subplot(1, 2, 1)
plt.plot(model.training_history['train_loss'], label='Train')
plt.plot(model.training_history['val_loss'], label='Validation')
plt.title('Loss over Time')
plt.legend()

# Accuracy
plt.subplot(1, 2, 2)
plt.plot(model.training_history['train_accuracy'], label='Train')
plt.plot(model.training_history['val_accuracy'], label='Validation')
plt.title('Accuracy over Time')
plt.legend()

plt.show()
```

3. Model Summary

```python
model.summary()
```

Prints:

· Model structure
· Settings
· Training statistics

---

⚠️ Common Problems and Solutions

Problem 1: Overfitting

Symptoms:

· High training accuracy, low validation accuracy
· Gap increases over time

Solutions:

1. Use Dropout (0.2-0.5)
2. Add L2 regularization
3. Use EarlyStopping
4. Get more training data
5. Reduce model complexity

```python
model = Perceptron(
    num_inputs=10,
    dropout_rate=0.3,        # Dropout
    regularization=Regularization.L2,
    reg_lambda=0.01          # Regularization
)

callbacks = [
    EarlyStopping(patience=10)  # Early stopping
]
```

---

Problem 2: Underfitting

Symptoms:

· Low training accuracy
· Low validation accuracy too
· Not learning enough

Solutions:

1. Train for more epochs
2. Increase learning rate
3. Reduce regularization
4. Use more complex model
5. Try different activation function

```python
model = Perceptron(
    num_inputs=10,
    learning_rate=0.01,      # Higher rate
    regularization=Regularization.NONE,  # No regularization
    activation=ActivationFunction.RELU
)
```

---

Problem 3: No Convergence

Symptoms:

· Loss doesn't decrease
· Accuracy is random

Solutions:

1. Reduce learning rate
2. Try different optimizer (Adam is usually good)
3. Check data
4. Try different weight initialization

```python
model = Perceptron(
    num_inputs=10,
    learning_rate=0.001,     # Lower rate
    optimizer=Optimizer.ADAM  # Better optimizer
)
```

---

Problem 4: Slow Training

Solutions:

1. Increase batch size
2. Use ReLU instead of Sigmoid
3. Use Adam or RMSprop
4. Enable Batch Normalization

```python
model = Perceptron(
    num_inputs=10,
    activation=ActivationFunction.RELU,  # Faster
    optimizer=Optimizer.ADAM,
    use_batch_norm=True
)

model.train(
    data, labels,
    batch_size=64  # Larger batches
)
```

---

📈 Tips for Effective Training

1. Starting

· Start with simple model
· Use Adam as optimizer
· Learning rate 0.001 or 0.01
· Monitor loss first

2. Optimization

· Add Batch Normalization
· Try different settings
· Always use validation data
· Save best model

3. Preventing Overfitting

· Always use EarlyStopping
· Add Dropout (0.2-0.5)
· Use L2 regularization
· Get more data if possible

4. Speeding Up Training

· Increase batch size
· Use ReLU
· Enable Batch Normalization
· Use Adam or RMSprop

5. Final Tuning

· Gradually reduce learning rate
· Train longer
· Try precise settings
· Test on new data

---

🎓 Next Steps

Now that you understand the training system, review:

· 05_Advanced_Examples.md: To see complete examples
· 06_API_Reference.md: For details of all functions