import time

from ..utils.logger import log_epoch_info, log_training_complete, log_training_start


class Trainer:
    """
    Trainer class to handle model training with mini-batch gradient descent.
    """

    def __init__(self, model):
        """
        Initialize trainer with a model.

        Args:
            model: Perceptron model instance
        """
        self.model = model
        self.callbacks = []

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
        if callbacks:
            self.callbacks = callbacks

        # Clear the early-stopping flag so a model that was previously
        # stopped can be trained again without exiting immediately.
        if hasattr(self.model, "stop_training"):
            self.model.stop_training = False

        for callback in self.callbacks:
            if hasattr(callback, "on_training_start"):
                callback.on_training_start(self.model)

        log_training_start(
            len(training_inputs),
            batch_size,
            self.model.activation_type.value,
            self.model.optimizer_type.value,
            self.model.loss_type.value,
            self.model.regularization_type.value,
        )

        for epoch in range(epochs):
            epoch_start = time.time()
            epoch_loss, accuracy = self._train_epoch(
                training_inputs, labels, batch_size
            )
            epoch_time = time.time() - epoch_start

            val_loss, val_accuracy = 0.0, 0.0
            if validation_data:
                val_loss, val_accuracy = self._evaluate(
                    validation_data[0], validation_data[1]
                )

            self.model.history.record_epoch(
                epoch_loss,
                accuracy,
                val_loss,
                val_accuracy,
                epoch_time,
                self.model.learning_rate,
                self.model.weights,
            )

            self._execute_callbacks(epoch, epoch_loss, accuracy, val_loss, val_accuracy)

            if verbose and (epoch % 10 == 0 or epoch == epochs - 1):
                log_epoch_info(
                    epoch,
                    epoch_loss,
                    accuracy,
                    val_loss,
                    val_accuracy,
                    epoch_time,
                    self.model.learning_rate,
                )

            if hasattr(self.model, "stop_training") and self.model.stop_training:
                break

        for callback in self.callbacks:
            if hasattr(callback, "on_training_end"):
                callback.on_training_end(self.model)

        log_training_complete(self.model.history.epoch_count)

    def _train_epoch(self, training_inputs, labels, batch_size):
        """
        Train for one epoch with mini-batches.

        Args:
            training_inputs (list): Training data
            labels (list): Training labels
            batch_size (int): Batch size

        Returns:
            tuple: (average_loss, accuracy)
        """
        epoch_loss = 0.0
        correct_predictions = 0
        total_batches = 0

        for batch_start in range(0, len(training_inputs), batch_size):
            batch_end = min(batch_start + batch_size, len(training_inputs))
            batch_inputs = training_inputs[batch_start:batch_end]
            batch_labels = labels[batch_start:batch_end]

            batch_loss, batch_correct = self._train_batch(batch_inputs, batch_labels)

            epoch_loss += batch_loss
            correct_predictions += batch_correct
            total_batches += 1

        avg_loss = epoch_loss / total_batches if total_batches > 0 else 0
        accuracy = correct_predictions / len(training_inputs)

        return avg_loss, accuracy

    def _train_batch(self, batch_inputs, batch_labels):
        """
        Train on a single mini-batch.

        Args:
            batch_inputs (list): Batch input data
            batch_labels (list): Batch labels

        Returns:
            tuple: (batch_loss, correct_count)
        """
        batch_size = len(batch_inputs)
        batch_loss = 0.0
        batch_grad_weights = [0.0] * self.model.num_inputs
        batch_grad_bias = 0.0
        correct = 0

        for inputs, label in zip(batch_inputs, batch_labels):
            pre_activation, prediction = self.model.forward_pass(inputs, training=True)

            from ..core.losses import compute_loss
            from ..core.regularizers import compute_regularization_loss

            loss = compute_loss(self.model.loss_type, [prediction], [label])
            reg_loss = compute_regularization_loss(
                self.model.regularization_type,
                self.model.weights,
                self.model.reg_lambda,
            )
            batch_loss += loss + reg_loss

            if round(prediction) == label:
                correct += 1

            grad_weights, grad_bias = self.model.compute_gradients(
                inputs, label, prediction, pre_activation
            )

            for i in range(len(batch_grad_weights)):
                batch_grad_weights[i] += grad_weights[i]
            batch_grad_bias += grad_bias

        for i in range(len(batch_grad_weights)):
            batch_grad_weights[i] /= batch_size
        batch_grad_bias /= batch_size

        self.model.update_weights(batch_grad_weights, batch_grad_bias)

        return batch_loss / batch_size, correct

    def _evaluate(self, test_inputs, test_labels):
        """
        Evaluate model on test data.

        Args:
            test_inputs (list): Test data
            test_labels (list): Test labels

        Returns:
            tuple: (average_loss, accuracy)
        """
        from ..core.losses import compute_loss
        from ..core.regularizers import compute_regularization_loss

        total_loss = 0.0
        correct = 0

        for inputs, label in zip(test_inputs, test_labels):
            _, prediction = self.model.forward_pass(inputs, training=False)

            loss = compute_loss(self.model.loss_type, [prediction], [label])
            reg_loss = compute_regularization_loss(
                self.model.regularization_type,
                self.model.weights,
                self.model.reg_lambda,
            )
            total_loss += loss + reg_loss

            pred_class = 1 if prediction >= 0.5 else 0
            if pred_class == label:
                correct += 1

        accuracy = correct / len(test_labels)
        avg_loss = total_loss / len(test_labels)

        return avg_loss, accuracy

    def _execute_callbacks(self, epoch, loss, accuracy, val_loss, val_accuracy):
        """
        Execute all callbacks at epoch end.

        Args:
            epoch (int): Current epoch
            loss (float): Training loss
            accuracy (float): Training accuracy
            val_loss (float): Validation loss
            val_accuracy (float): Validation accuracy
        """
        for callback in self.callbacks:
            if hasattr(callback, "on_epoch_end"):
                callback.on_epoch_end(
                    epoch, loss, accuracy, val_loss, val_accuracy, self.model
                )
