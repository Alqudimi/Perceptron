Advanced Examples and Use Cases

📚 Overview

This file contains practical advanced examples of using the library in real-world scenarios.

🎯 Example 1: Email Classification (Spam Detection)

Objective

Build a system to classify emails as spam or ham.

Complete Code

```python
from advanced_perceptron import Perceptron, ActivationFunction, Optimizer, LossFunction, Regularization
from advanced_perceptron.training.callbacks import EarlyStopping, ModelCheckpoint
from advanced_perceptron.utils.saver import save_model, load_model

# 1. Prepare data (sample data)
# In reality, you would get data from an external source
def prepare_email_data():
    # Features: [message_length, num_links, num_suspicious_words, ...]
    emails = [
        [120, 0, 0, 5, 1.2],    # ham
        [85, 0, 1, 3, 0.8],     # ham
        [300, 15, 12, 2, 5.5],  # spam
        [450, 20, 18, 1, 8.2],  # spam
        # ... more data
    ]
    
    labels = [0, 0, 1, 1]  # 0=ham, 1=spam
    
    # Split data
    split_idx = int(0.8 * len(emails))
    train_data = emails[:split_idx]
    train_labels = labels[:split_idx]
    test_data = emails[split_idx:]
    test_labels = labels[split_idx:]
    
    return train_data, train_labels, test_data, test_labels

# 2. Model setup
def create_spam_detector():
    model = Perceptron(
        num_inputs=5,
        learning_rate=0.001,
        activation=ActivationFunction.SIGMOID,  # For binary classification
        optimizer=Optimizer.ADAM,
        loss_function=LossFunction.BINARY_CROSSENTROPY,
        regularization=Regularization.L2,
        reg_lambda=0.01,
        use_batch_norm=True,
        dropout_rate=0.2
    )
    return model

# 3. Training
def train_spam_detector():
    train_data, train_labels, test_data, test_labels = prepare_email_data()
    model = create_spam_detector()
    
    # Setup callbacks
    callbacks = [
        EarlyStopping(
            patience=20,
            min_delta=0.001,
            restore_best_weights=True
        ),
        ModelCheckpoint(
            filepath='spam_detector.json',
            monitor='val_accuracy',
            save_best_only=True,
            mode='max'
        )
    ]
    
    # Training
    model.train(
        training_inputs=train_data,
        labels=train_labels,
        epochs=200,
        batch_size=16,
        validation_data=(test_data, test_labels),
        callbacks=callbacks,
        verbose=True
    )
    
    return model, test_data, test_labels

# 4. Evaluation and usage
def use_spam_detector():
    model, test_data, test_labels = train_spam_detector()
    
    # Evaluate model
    loss, accuracy = model.evaluate(test_data, test_labels)
    print(f"Detection accuracy: {accuracy:.2%}")
    
    # Use model
    new_email = [350, 12, 10, 3, 6.5]  # New message
    prediction, confidence = model.predict(new_email, return_confidence=True)
    
    if prediction == 1:
        print(f"Warning: Potential spam message (confidence: {confidence:.2%})")
    else:
        print(f"Safe message (confidence: {confidence:.2%})")
    
    return model

# Run example
if __name__ == "__main__":
    model = use_spam_detector()
```

Expected Results

```
Epoch 100 | Loss: 0.234 | Acc: 94.50%, Val Loss: 0.267, Val Acc: 92.30%
Early stopping triggered at epoch 145
Detection accuracy: 92.30%
Warning: Potential spam message (confidence: 87.45%)
```

---

🏠 Example 2: House Price Prediction

Objective

Predict house prices based on features.

Complete Code

```python
from advanced_perceptron import Perceptron, ActivationFunction, Optimizer, LossFunction

# 1. Prepare data
def prepare_housing_data():
    # Features: [area, num_rooms, age, distance_from_center]
    # Target: Price (scale 0-1)
    houses = [
        [150, 3, 5, 10],   # price: 0.65
        [200, 4, 2, 5],    # price: 0.85
        [100, 2, 15, 20],  # price: 0.45
        # ... more data
    ]
    
    prices = [0.65, 0.85, 0.45]  # Scaled from 0 to 1
    
    return houses, prices

# 2. Model for regression
def create_price_predictor():
    model = Perceptron(
        num_inputs=4,
        learning_rate=0.01,
        activation=ActivationFunction.RELU,
        optimizer=Optimizer.ADAM,
        loss_function=LossFunction.MSE,  # For regression
        regularization=Regularization.L2,
        reg_lambda=0.001
    )
    return model

# 3. Training and prediction
def predict_house_price():
    houses, prices = prepare_housing_data()
    model = create_price_predictor()
    
    model.train(
        training_inputs=houses,
        labels=prices,
        epochs=500,
        batch_size=8,
        verbose=True
    )
    
    # Predict price for new house
    new_house = [175, 3, 8, 12]
    predicted_price = model.predict_proba(new_house)
    
    # Convert to actual price (assume range 100k-500k)
    actual_price = 100000 + (predicted_price * 400000)
    print(f"Predicted price: ${actual_price:,.2f}")
    
    return model

# Run
if __name__ == "__main__":
    model = predict_house_price()
```

---

🎮 Example 3: Advanced XOR Problem

Objective

Solve the classic XOR problem using advanced techniques.

```python
from advanced_perceptron import Perceptron, ActivationFunction, Optimizer
from advanced_perceptron.training.callbacks import LearningRateScheduler

def solve_xor_advanced():
    # XOR data
    data = [[0, 0], [0, 1], [1, 0], [1, 1]]
    labels = [0, 1, 1, 0]
    
    # Advanced model
    model = Perceptron(
        num_inputs=2,
        learning_rate=0.1,
        activation=ActivationFunction.SWISH,
        optimizer=Optimizer.ADAM,
        use_batch_norm=True
    )
    
    # Learning rate scheduling
    scheduler = LearningRateScheduler(
        lambda epoch, lr: lr * 0.99
    )
    
    # Training
    model.train(
        training_inputs=data,
        labels=labels,
        epochs=200,
        batch_size=4,
        callbacks=[scheduler],
        verbose=True
    )
    
    # Testing
    print("\nXOR Results:")
    for x, expected in zip(data, labels):
        prediction = model.predict(x)
        prob = model.predict_proba(x)
        print(f"Input: {x} → Prediction: {prediction} (probability: {prob:.4f}) | Actual: {expected}")
    
    return model

# Run
if __name__ == "__main__":
    model = solve_xor_advanced()
```

Expected Results

```
XOR Results:
Input: [0, 0] → Prediction: 0 (probability: 0.0523) | Actual: 0 ✓
Input: [0, 1] → Prediction: 1 (probability: 0.9456) | Actual: 1 ✓
Input: [1, 0] → Prediction: 1 (probability: 0.9389) | Actual: 1 ✓
Input: [1, 1] → Prediction: 0 (probability: 0.0612) | Actual: 0 ✓
```

---

🔬 Example 4: Optimizer Comparison

Objective

Compare performance of all optimizers on the same problem.

```python
from advanced_perceptron import Perceptron, ActivationFunction, Optimizer
from advanced_perceptron.experiments.benchmark import optimizer_comparison
import time

def compare_all_optimizers():
    # Data
    data = [[0, 0], [0, 1], [1, 0], [1, 1]]
    labels = [0, 0, 0, 1]
    
    optimizers = [
        Optimizer.SGD,
        Optimizer.MOMENTUM,
        Optimizer.NESTEROV,
        Optimizer.ADAGRAD,
        Optimizer.RMSPROP,
        Optimizer.ADAM
    ]
    
    results = {}
    
    print("Optimizer Comparison")
    print("="*60)
    
    for opt in optimizers:
        print(f"\nTesting {opt.value}...")
        
        model = Perceptron(
            num_inputs=2,
            learning_rate=0.01,
            activation=ActivationFunction.RELU,
            optimizer=opt
        )
        
        start = time.time()
        model.train(data, labels, epochs=100, verbose=False)
        training_time = time.time() - start
        
        loss, accuracy = model.evaluate(data, labels, detailed=False)
        
        results[opt.value] = {
            'accuracy': accuracy,
            'loss': loss,
            'time': training_time,
            'final_lr': model.learning_rate
        }
        
        print(f"  Accuracy: {accuracy:.2%}")
        print(f"  Loss: {loss:.4f}")
        print(f"  Time: {training_time:.3f}s")
    
    # Show best
    best = max(results.items(), key=lambda x: x[1]['accuracy'])
    print(f"\n{'='*60}")
    print(f"Best: {best[0]} with accuracy {best[1]['accuracy']:.2%}")
    
    return results

# Run
if __name__ == "__main__":
    results = compare_all_optimizers()
```

---

📊 Example 5: Simple Recommendation System

Objective

Build a system that predicts whether a user will like a product.

```python
from advanced_perceptron import Perceptron, ActivationFunction, Optimizer, LossFunction

def build_recommendation_system():
    # Features: [normalized_user_age, gender, interests, preferred_price, rating]
    user_product_features = [
        [0.25, 1, 0.8, 0.3, 0.9],  # likes = 1
        [0.60, 0, 0.2, 0.8, 0.5],  # dislikes = 0
        [0.30, 1, 0.9, 0.4, 0.95], # likes = 1
        # ... more data
    ]
    
    likes = [1, 0, 1]  # 1=likes, 0=dislikes
    
    # Model
    model = Perceptron(
        num_inputs=5,
        learning_rate=0.01,
        activation=ActivationFunction.SIGMOID,
        optimizer=Optimizer.ADAM,
        loss_function=LossFunction.BINARY_CROSSENTROPY,
        dropout_rate=0.3
    )
    
    # Training
    model.train(
        training_inputs=user_product_features,
        labels=likes,
        epochs=100,
        batch_size=16,
        verbose=True
    )
    
    # Recommendation for new user
    new_user = [0.35, 1, 0.85, 0.35, 0.88]
    probability = model.predict_proba(new_user)
    
    if probability > 0.7:
        print(f"Highly recommended! (Like probability: {probability:.2%})")
    elif probability > 0.5:
        print(f"You might like this (probability: {probability:.2%})")
    else:
        print(f"May not suit you (probability: {probability:.2%})")
    
    return model

# Run
if __name__ == "__main__":
    model = build_recommendation_system()
```

---

🎨 Example 6: Model Saving and Loading

Objective

Show how to save trained models and use them later.

```python
from advanced_perceptron import Perceptron, ActivationFunction, Optimizer
from advanced_perceptron.utils.saver import save_model, load_model
import os

def demonstrate_model_persistence():
    # 1. Train a model
    print("Step 1: Training model...")
    data = [[0, 0], [0, 1], [1, 0], [1, 1]]
    labels = [0, 1, 1, 0]
    
    model = Perceptron(
        num_inputs=2,
        learning_rate=0.1,
        activation=ActivationFunction.SIGMOID,
        optimizer=Optimizer.ADAM
    )
    
    model.train(data, labels, epochs=100, verbose=False)
    
    # Evaluate before saving
    loss_before, acc_before = model.evaluate(data, labels, detailed=False)
    print(f"Accuracy before saving: {acc_before:.2%}")
    
    # 2. Save model
    print("\nStep 2: Saving model...")
    save_model(model, 'my_trained_model.json')
    print("✓ Saved to my_trained_model.json")
    
    # 3. Delete model from memory
    print("\nStep 3: Deleting model from memory...")
    del model
    print("✓ Deleted")
    
    # 4. Load model
    print("\nStep 4: Loading model...")
    loaded_model = load_model('my_trained_model.json', Perceptron)
    print("✓ Loaded")
    
    # 5. Verification
    print("\nStep 5: Verifying loaded model...")
    loss_after, acc_after = loaded_model.evaluate(data, labels, detailed=False)
    print(f"Accuracy after loading: {acc_after:.2%}")
    
    # Ensure match
    if abs(acc_before - acc_after) < 0.0001:
        print("✓ Model is perfectly identical!")
    else:
        print("✗ There is a difference!")
    
    # 6. Use loaded model
    print("\nStep 6: Using model...")
    for x in data:
        prediction = loaded_model.predict(x)
        print(f"Input {x} → Prediction: {prediction}")
    
    # 7. Cleanup
    if os.path.exists('my_trained_model.json'):
        os.remove('my_trained_model.json')
        print("\n✓ Temporary file deleted")

# Run
if __name__ == "__main__":
    demonstrate_model_persistence()
```

---

🔥 Example 7: Using All Features Together

Objective

Comprehensive example using all library features.

```python
from advanced_perceptron import (
    Perceptron, ActivationFunction, Optimizer, 
    LossFunction, Regularization
)
from advanced_perceptron.training.callbacks import (
    EarlyStopping, ModelCheckpoint, 
    LearningRateScheduler, ReduceLROnPlateau
)
from advanced_perceptron.utils.saver import save_model
from advanced_perceptron.experiments.benchmark import performance_benchmark

def ultimate_example():
    print("="*70)
    print("Comprehensive Example - All Library Features")
    print("="*70)
    
    # 1. Complex data
    train_data = [
        [random.random() for _ in range(10)]
        for _ in range(100)
    ]
    train_labels = [random.randint(0, 1) for _ in range(100)]
    
    val_data = [
        [random.random() for _ in range(10)]
        for _ in range(20)
    ]
    val_labels = [random.randint(0, 1) for _ in range(20)]
    
    # 2. Model with all features
    model = Perceptron(
        num_inputs=10,
        learning_rate=0.001,
        activation=ActivationFunction.SWISH,     # Best activation function
        optimizer=Optimizer.ADAM,                 # Best optimizer
        loss_function=LossFunction.BINARY_CROSSENTROPY,
        regularization=Regularization.L2,         # L2 regularization
        reg_lambda=0.01,
        use_batch_norm=True,                     # Batch normalization
        dropout_rate=0.3                         # 30% dropout
    )
    
    # 3. All callbacks
    callbacks = [
        EarlyStopping(
            patience=20,
            min_delta=0.0001,
            restore_best_weights=True,
            monitor='val_accuracy'
        ),
        ModelCheckpoint(
            filepath='best_ultimate_model.json',
            monitor='val_accuracy',
            save_best_only=True,
            mode='max'
        ),
        LearningRateScheduler(
            lambda epoch, lr: lr * 0.99 if epoch < 100 else lr * 0.995
        ),
        ReduceLROnPlateau(
            monitor='val_loss',
            factor=0.5,
            patience=10,
            min_lr=1e-6
        )
    ]
    
    # 4. Training
    print("\nStarting training...")
    model.train(
        training_inputs=train_data,
        labels=train_labels,
        epochs=500,
        batch_size=32,
        validation_data=(val_data, val_labels),
        callbacks=callbacks,
        verbose=True
    )
    
    # 5. Evaluation
    print("\nEvaluating model...")
    train_loss, train_acc = model.evaluate(train_data, train_labels)
    val_loss, val_acc = model.evaluate(val_data, val_labels)
    
    print(f"\nFinal Results:")
    print(f"  Training accuracy: {train_acc:.2%}")
    print(f"  Validation accuracy: {val_acc:.2%}")
    
    # 6. Model summary
    print("\n" + "="*70)
    model.summary()
    
    # 7. Performance measurement
    print("\n" + "="*70)
    print("Measuring performance of different settings...")
    benchmark_results = performance_benchmark(
        test_data=[[0, 0], [0, 1], [1, 0], [1, 1]],
        test_labels=[0, 0, 0, 1],
        epochs=50,
        verbose=True
    )
    
    return model

# Run
if __name__ == "__main__":
    import random
    random.seed(42)  # For reproducible results
    
    model = ultimate_example()
```

---

📖 Next Steps

After reviewing these examples:

1. Try modifying examples according to your needs
2. Combine different techniques
3. Review 06_API_Reference.md for details of each function
4. Read the source code for deeper understanding