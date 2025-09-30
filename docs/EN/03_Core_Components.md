Core Components of the Library

📚 Overview

The core/ folder contains the fundamental mathematical components of the neural network. These components represent the heart of the library and provide all required computational operations.

🎯 Activation Functions

Location: core/activations.py

Activation functions transform linear outputs into nonlinear outputs, allowing the network to learn complex patterns.

1. Step Function

```python
ActivationFunction.STEP
```

Description: Simple function that outputs 0 or 1
Mathematical Formula:

· f(x) = 1 if x ≥ 0
· f(x) = 0 if x < 0

Use Cases:

· Simple binary classification
· Historical neural networks

Advantages:

· Very simple
· Fast computation

Disadvantages:

· Derivative = 0 (cannot be used for training in modern networks)

---

2. Sigmoid

```python
ActivationFunction.SIGMOID
```

Description: Smooth function that transforms values to range (0, 1)
Mathematical Formula: f(x) = 1 / (1 + e^(-x))

Use Cases:

· Binary classification
· Output layer for probabilities
· Recurrent neural networks

Advantages:

· Smooth and differentiable
· Outputs can be interpreted as probabilities

Disadvantages:

· Vanishing gradient problem
· Not zero-centered

Tip: Use it in the output layer for binary classification

---

3. Tanh (Hyperbolic Tangent)

```python
ActivationFunction.TANH
```

Description: Smooth function that transforms values to range (-1, 1)
Mathematical Formula: f(x) = tanh(x) = (e^x - e^(-x)) / (e^x + e^(-x))

Use Cases:

· Hidden layers
· Recurrent neural networks

Advantages:

· Zero-centered
· Better than Sigmoid for hidden layers

Disadvantages:

· Still suffers from vanishing gradient

---

4. ReLU (Rectified Linear Unit)

```python
ActivationFunction.RELU
```

Description: The most commonly used function in modern networks
Mathematical Formula: f(x) = max(0, x)

Use Cases:

· Hidden layers in most networks
· Deep networks

Advantages:

· Very fast computation
· No vanishing gradient problem
· Helps with fast convergence

Disadvantages:

· "Dying ReLU" problem
· Not symmetric

Tip: Best default choice for hidden layers

---

5. Leaky ReLU

```python
ActivationFunction.LEAKY_RELU
```

Description: Improved version of ReLU
Mathematical Formula:

· f(x) = x if x > 0
· f(x) = 0.01x if x ≤ 0

Use Cases:

· Alternative to ReLU
· When facing Dying ReLU problem

Advantages:

· Solves Dying ReLU problem
· Allows small gradient flow for negative values

---

6. ELU (Exponential Linear Unit)

```python
ActivationFunction.ELU
```

Description: Combines advantages of ReLU and smooth functions
Mathematical Formula:

· f(x) = x if x > 0
· f(x) = α(e^x - 1) if x ≤ 0

Advantages:

· Smooth everywhere
· Negative outputs help with zero-centering
· Less prone to Dying ReLU problem

Disadvantages:

· Slower than ReLU

---

7. Swish (Self-Gated)

```python
ActivationFunction.SWISH
```

Description: Modern activation function discovered by Google
Mathematical Formula: f(x) = x · sigmoid(x)

Advantages:

· Often better than ReLU
· Smooth and non-monotonic
· Works well in deep networks

Use Cases:

· Modern deep networks
· When you want the best performance

---

📉 Loss Functions

Location: core/losses.py

Loss functions measure how poorly the model is performing and guide the learning process.

1. MSE (Mean Squared Error)

```python
LossFunction.MSE
```

Description: Most commonly used for regression
Mathematical Formula: L = (y_pred - y_true)²

Use Cases:

· Regression problems
· Predicting continuous values

Advantages:

· Easy to understand
· Simple derivative
· Penalizes large errors heavily

When to use:

· When predicting numerical values
· When large errors are very important

---

2. Binary Cross-Entropy

```python
LossFunction.BINARY_CROSSENTROPY
```

Description: For binary classification (two classes)
Mathematical Formula: L = -[y·log(ŷ) + (1-y)·log(1-ŷ)]

Use Cases:

· Binary classification
· Yes/No problems

Advantages:

· Works excellently with Sigmoid
· Penalizes confident wrong predictions

When to use:

· When classifying between only two classes
· With Sigmoid in the output layer

---

3. Hinge Loss

```python
LossFunction.HINGE
```

Description: Used in Support Vector Machines (SVM)
Mathematical Formula: L = max(0, 1 - y·ŷ)

Use Cases:

· Binary classification
· SVM

Advantages:

· Encourages clear separation between classes
· Works well with SVM

---

⚡ Optimization Algorithms

Location: core/optimizers.py

Optimizers determine how model weights are updated based on gradients.

1. SGD (Stochastic Gradient Descent)

```python
Optimizer.SGD
```

Description: Basic and simplest algorithm
Update: w = w - learning_rate · gradient

Advantages:

· Simple and easy to understand
· Works well in many cases
· Low memory usage

Disadvantages:

· Can be slow
· Sensitive to learning rate
· May oscillate

When to use:

· For learning and experimentation
· When you want something simple
· With small datasets

---

2. Momentum

```python
Optimizer.MOMENTUM
```

Description: Adds "momentum" to updates
Idea: Continues in the same direction as previous updates

Advantages:

· Faster than SGD
· Less oscillation
· Helps escape shallow points

Parameters:

· momentum = 0.9 (common value)

When to use:

· When SGD is too slow
· For problems with narrow valleys

---

3. Nesterov

```python
Optimizer.NESTEROV
```

Description: "Smarter" version of Momentum
Idea: Looks ahead slightly before updating

Advantages:

· Better than regular Momentum
· Faster trajectory corrections

---

4. AdaGrad

```python
Optimizer.ADAGRAD
```

Description: Adaptive learning rates for each parameter
Idea: Smaller learning rate for frequently updated parameters

Advantages:

· Good for sparse data
· Doesn't require much learning rate tuning

Disadvantages:

· Learning rate decreases too much over time

---

5. RMSprop

```python
Optimizer.RMSPROP
```

Description: Solves AdaGrad's problem
Idea: Moving average of squared gradients

Advantages:

· Learning rate doesn't decrease too much
· Works well with recurrent networks

Parameters:

· decay_rate = 0.9 (common value)

---

6. Adam (Most Commonly Used)

```python
Optimizer.ADAM
```

Description: Combines Momentum and RMSprop
Idea: Best of both worlds

Advantages:

· Works well in most cases
· Adaptive learning rates
· Bias correction
· Best default choice

Parameters:

· beta1 = 0.9 (for momentum)
· beta2 = 0.999 (for RMSprop)
· epsilon = 1e-8

Tip: Always start with Adam if you're unsure!

---

🛡️ Regularization Techniques

Location: core/regularizers.py

Regularization prevents the model from overfitting.

1. L1 (Lasso)

```python
Regularization.L1
```

Description: Adds penalty based on absolute value of weights
Mathematical Formula: penalty = λ · Σ|w|

Advantages:

· Encourages sparsity
· May set some weights to 0
· Implicit feature selection

When to use:

· When you want feature selection
· When many inputs are unimportant

---

2. L2 (Ridge)

```python
Regularization.L2
```

Description: Adds penalty based on squared weights
Mathematical Formula: penalty = λ · Σw²

Advantages:

· Most commonly used
· Makes weights small
· Works well in most cases

When to use:

· Default choice for regularization
· When you want to prevent overfitting

Tip: Start with lambda = 0.01

---

3. Elastic Net

```python
Regularization.ELASTIC_NET
```

Description: Combines L1 and L2
Mathematical Formula: penalty = λ · (α·Σ|w| + (1-α)·Σw²)

Advantages:

· Combines advantages of L1 and L2
· More flexible

When to use:

· When you want benefits of both L1 and L2
· For complex problems

---

🎯 When to Use Which Component?

Activation Function

· ReLU: Default choice for hidden layers
· Sigmoid: Output layer for binary classification
· Swish: When you want the best performance

Loss Function

· MSE: Regression
· Binary Cross-Entropy: Binary classification
· Hinge: SVM

Optimizer

· Adam: Always the default choice
· SGD + Momentum: For simplicity
· RMSprop: For recurrent networks

Regularization

· L2: Default choice
· L1: When you want feature selection
· None: For large datasets or simple models

📖 Next Steps

After understanding the core components, proceed to:

· 04_Training_System.md: To understand how training works
· 05_Advanced_Examples.md: To see practical applications