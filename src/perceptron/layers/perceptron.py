import math
import random

from ..core.activations import ActivationFunction, apply_activation
from ..core.losses import LossFunction, compute_loss_derivative
from ..core.optimizers import Optimizer, OptimizerState, update_weights
from ..core.regularizers import Regularization, compute_regularization_gradient
from ..training.history import TrainingHistory
from ..utils.initializer import initialize_weights
from ..utils.logger import log_evaluation_results, log_model_summary


class Perceptron:
    """
    Advanced perceptron implementation with multiple activation functions,
    optimizers, regularization techniques, and training features.

    Args:
        num_inputs (int): Number of input features
        learning_rate (float): Learning rate for weight updates
        activation (ActivationFunction): Activation function type
        optimizer (Optimizer): Optimization algorithm
        loss_function (LossFunction): Loss function type
        regularization (Regularization): Regularization technique
        reg_lambda (float): Regularization strength
        use_batch_norm (bool): Whether to use batch normalization
        dropout_rate (float): Dropout rate for regularization
    """

    def __init__(
        self,
        num_inputs,
        learning_rate=0.01,
        activation=ActivationFunction.RELU,
        optimizer=Optimizer.ADAM,
        loss_function=LossFunction.MSE,
        regularization=Regularization.L2,
        reg_lambda=0.01,
        use_batch_norm=False,
        dropout_rate=0.0,
    ):

        self.num_inputs = num_inputs
        self.learning_rate = learning_rate
        self.activation_type = activation
        self.optimizer_type = optimizer
        self.loss_type = loss_function
        self.regularization_type = regularization
        self.reg_lambda = reg_lambda
        self.use_batch_norm = use_batch_norm
        self.dropout_rate = dropout_rate

        self.weights, self.bias = initialize_weights(num_inputs, activation)

        if self.use_batch_norm:
            self.gamma = 1.0
            self.beta = 0.0
            self.batch_mean = 0.0
            self.batch_variance = 1.0
            self.moving_mean = 0.0
            self.moving_variance = 1.0
            self.bn_momentum = 0.9

        self.optimizer_state = OptimizerState(num_inputs, optimizer)
        self.history = TrainingHistory()

        self.best_weights = None
        self.best_bias = None
        self.best_score = float("inf")
        self.callbacks = []

    def batch_norm_forward(self, x, training=True):
        """
        Apply batch normalization during training or inference.

        Args:
            x (float): Input value
            training (bool): Whether in training mode

        Returns:
            float: Normalized output
        """
        if not self.use_batch_norm:
            return x

        if training:
            # Track per-sample statistics for the running averages.
            self.batch_mean = x
            self.batch_variance = x * x

            self.moving_mean = (
                self.bn_momentum * self.moving_mean
                + (1 - self.bn_momentum) * self.batch_mean
            )
            self.moving_variance = (
                self.bn_momentum * self.moving_variance
                + (1 - self.bn_momentum) * self.batch_variance
            )

            # Normalize against the smoothed (moving) statistics. With a
            # single scalar input, the sample variance equals x*x and the
            # sample mean equals x, so (x - batch_mean) / sqrt(batch_variance)
            # would always be zero and collapse every training forward pass.
            x_hat = (x - self.moving_mean) / math.sqrt(self.moving_variance + 1e-8)
        else:
            x_hat = (x - self.moving_mean) / math.sqrt(self.moving_variance + 1e-8)

        return self.gamma * x_hat + self.beta

    def dropout(self, x, training=True):
        """
        Apply dropout regularization.

        Args:
            x (float): Input value
            training (bool): Whether in training mode

        Returns:
            float: Output after dropout
        """
        if not training or self.dropout_rate == 0:
            return x

        # A dropout rate of 1.0 drops every unit; return 0 directly to
        # avoid a division-by-zero in the inverted-dropout scaling.
        if self.dropout_rate >= 1.0:
            return 0

        if random.random() > self.dropout_rate:
            return x / (1 - self.dropout_rate)
        else:
            return 0

    def forward_pass(self, inputs, training=True):
        """
        Perform forward pass through the perceptron.

        Args:
            inputs (list): Input features
            training (bool): Whether in training mode

        Returns:
            tuple: (pre_activation, output)
        """
        weighted_sum = self.bias
        for i in range(len(inputs)):
            weighted_sum += inputs[i] * self.weights[i]

        if self.use_batch_norm:
            weighted_sum = self.batch_norm_forward(weighted_sum, training)

        weighted_sum = self.dropout(weighted_sum, training)
        output = apply_activation(self.activation_type, weighted_sum)

        return weighted_sum, output

    def compute_gradients(self, inputs, target, prediction, pre_activation):
        """
        Compute gradients with respect to weights and bias.

        Args:
            inputs (list): Input features
            target (float): True label
            prediction (float): Model prediction
            pre_activation (float): Value before activation

        Returns:
            tuple: (grad_weights, grad_bias)
        """
        dloss_dout = compute_loss_derivative(self.loss_type, prediction, target)
        dout_dpreact = apply_activation(
            self.activation_type, pre_activation, derivative=True
        )
        delta = dloss_dout * dout_dpreact

        grad_weights = [delta * x for x in inputs]
        grad_bias = delta

        for i in range(len(grad_weights)):
            reg_grad = compute_regularization_gradient(
                self.regularization_type, self.weights[i], self.reg_lambda
            )
            grad_weights[i] += reg_grad

        return grad_weights, grad_bias

    def update_weights(self, grad_weights, grad_bias):
        """
        Update weights using the configured optimizer.

        Args:
            grad_weights (list): Weight gradients
            grad_bias (float): Bias gradient
        """
        self.weights, self.bias = update_weights(
            self.weights,
            self.bias,
            grad_weights,
            grad_bias,
            self.learning_rate,
            self.optimizer_state,
        )

    def train(
        self,
        training_inputs,
        labels,
        epochs=100,
        batch_size=32,
        validation_data=None,
        callbacks=None,
        verbose=True,
    ):
        """
        Train the perceptron with mini-batch gradient descent.

        Args:
            training_inputs (list): Training data
            labels (list): Training labels
            epochs (int): Number of training epochs
            batch_size (int): Size of mini-batches
            validation_data (tuple): Validation data and labels
            callbacks (list): Training callbacks
            verbose (bool): Whether to print progress
        """
        from ..training.trainer import Trainer

        trainer = Trainer(self)
        trainer.train(
            training_inputs,
            labels,
            epochs,
            batch_size,
            validation_data,
            callbacks,
            verbose,
        )

    def evaluate(self, test_inputs, test_labels, detailed=True):
        """
        Evaluate model performance on test data.

        Args:
            test_inputs (list): Test data
            test_labels (list): Test labels
            detailed (bool): Whether to print detailed results

        Returns:
            tuple: (average_loss, accuracy)
        """
        from ..core.losses import compute_loss
        from ..core.regularizers import compute_regularization_loss

        total_loss = 0.0
        correct = 0

        for inputs, label in zip(test_inputs, test_labels):
            _, prediction = self.forward_pass(inputs, training=False)

            loss = compute_loss(self.loss_type, [prediction], [label])
            reg_loss = compute_regularization_loss(
                self.regularization_type, self.weights, self.reg_lambda
            )
            total_loss += loss + reg_loss

            pred_class = 1 if prediction >= 0.5 else 0
            if pred_class == label:
                correct += 1

        accuracy = correct / len(test_labels)
        avg_loss = total_loss / len(test_labels)

        if detailed:
            log_evaluation_results(len(test_labels), avg_loss, accuracy, correct)

        return avg_loss, accuracy

    def predict(self, inputs, return_confidence=False):
        """
        Make prediction for input data.

        Args:
            inputs (list): Input features
            return_confidence (bool): Whether to return confidence score

        Returns:
            int or tuple: Prediction or (prediction, confidence)
        """
        _, prediction = self.forward_pass(inputs, training=False)

        if return_confidence:
            confidence = abs(prediction - 0.5) * 2
            return 1 if prediction >= 0.5 else 0, confidence
        return 1 if prediction >= 0.5 else 0

    def predict_proba(self, inputs):
        """
        Return probability score for binary classification.

        Args:
            inputs (list): Input features

        Returns:
            float: Probability score
        """
        _, prediction = self.forward_pass(inputs, training=False)
        return prediction

    def summary(self):
        """Print detailed model summary."""
        log_model_summary(
            self.num_inputs,
            self.use_batch_norm,
            self.dropout_rate,
            self.activation_type.value,
            self.optimizer_type.value,
            self.loss_type.value,
            self.regularization_type.value,
            self.reg_lambda,
            self.history.epoch_count,
            self.history.get_history(),
        )

    @property
    def training_history(self):
        """Get training history dict for backward compatibility."""
        return self.history.get_history()

    @training_history.setter
    def training_history(self, value):
        """Set training history for backward compatibility."""
        self.history.history = value

    @property
    def epoch_count(self):
        """Get epoch count for backward compatibility."""
        return self.history.epoch_count

    @epoch_count.setter
    def epoch_count(self, value):
        """Set epoch count for backward compatibility."""
        self.history.epoch_count = value
