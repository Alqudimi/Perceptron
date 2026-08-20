import logging
from datetime import datetime


def setup_logger(name="advanced_perceptron", level=logging.INFO):
    """
    Set up and configure logger for the perceptron system.

    Args:
        name (str): Logger name
        level: Logging level

    Returns:
        logging.Logger: Configured logger instance
    """
    logger = logging.getLogger(name)
    logger.setLevel(level)

    if not logger.handlers:
        handler = logging.StreamHandler()
        handler.setLevel(level)

        formatter = logging.Formatter("%(asctime)s - %(levelname)s - %(message)s")
        handler.setFormatter(formatter)

        logger.addHandler(handler)

    return logger


logger = setup_logger()


def log_training_start(
    num_samples, batch_size, activation, optimizer, loss, regularization
):
    """
    Log training session start information.

    Args:
        num_samples (int): Number of training samples
        batch_size (int): Batch size
        activation (str): Activation function name
        optimizer (str): Optimizer name
        loss (str): Loss function name
        regularization (str): Regularization type
    """
    logger.info(
        f"Starting advanced training - {datetime.now(tz=__import__('datetime').timezone.utc).strftime('%Y-%m-%d %H:%M:%S')}"
    )
    logger.info(f"Data: {num_samples} samples, Batch size: {batch_size}")
    logger.info(f"Settings: {activation}, {optimizer}")
    logger.info(f"Loss: {loss}, Regularization: {regularization}")


def log_epoch_info(
    epoch, loss, accuracy, val_loss, val_accuracy, epoch_time, learning_rate
):
    """
    Log epoch training information.

    Args:
        epoch (int): Current epoch number
        loss (float): Training loss
        accuracy (float): Training accuracy
        val_loss (float): Validation loss
        val_accuracy (float): Validation accuracy
        epoch_time (float): Epoch duration in seconds
        learning_rate (float): Current learning rate
    """
    val_info = (
        f", Val Loss: {val_loss:.4f}, Val Acc: {val_accuracy:.2%}"
        if val_loss > 0
        else ""
    )
    logger.info(
        f"Epoch {epoch:3d} | Loss: {loss:.4f} | Acc: {accuracy:.2%}{val_info} | "
        f"Time: {epoch_time:.3f}s | LR: {learning_rate:.6f}"
    )


def log_evaluation_results(num_samples, avg_loss, accuracy, correct):
    """
    Log model evaluation results.

    Args:
        num_samples (int): Number of test samples
        avg_loss (float): Average loss
        accuracy (float): Accuracy score
        correct (int): Number of correct predictions
    """
    logger.info(f"Model evaluation on {num_samples} samples:")
    logger.info(f"  Average loss: {avg_loss:.4f}")
    logger.info(f"  Accuracy: {accuracy:.2%}")
    logger.info(f"  Correct predictions: {correct}/{num_samples}")


def log_model_summary(
    num_inputs,
    use_batch_norm,
    dropout_rate,
    activation,
    optimizer,
    loss,
    regularization,
    reg_lambda,
    epoch_count,
    training_history,
):
    """
    Log detailed model summary.

    Args:
        num_inputs (int): Number of inputs
        use_batch_norm (bool): Whether batch normalization is used
        dropout_rate (float): Dropout rate
        activation (str): Activation function
        optimizer (str): Optimizer type
        loss (str): Loss function
        regularization (str): Regularization type
        reg_lambda (float): Regularization strength
        epoch_count (int): Number of epochs trained
        training_history (dict): Training history data
    """
    logger.info("=" * 70)
    logger.info("Advanced Perceptron Summary - Mini Neural Network System")
    logger.info("=" * 70)

    logger.info("Architecture:")
    logger.info(f"  Inputs: {num_inputs} → Perceptron → Outputs: 1")
    logger.info(f"  Batch Norm: {use_batch_norm}, Dropout: {dropout_rate}")

    logger.info("Settings:")
    logger.info(f"  Activation: {activation}")
    logger.info(f"  Optimizer: {optimizer}")
    logger.info(f"  Loss: {loss}")
    logger.info(f"  Regularization: {regularization} (λ={reg_lambda})")

    logger.info("Training Statistics:")
    if training_history["train_loss"]:
        final_loss = training_history["train_loss"][-1]
        final_acc = training_history["train_accuracy"][-1]
        avg_time = sum(training_history["epoch_times"]) / len(
            training_history["epoch_times"]
        )

        logger.info(f"  Epochs: {epoch_count}")
        logger.info(f"  Final Loss: {final_loss:.4f}")
        logger.info(f"  Final Accuracy: {final_acc:.2%}")
        logger.info(f"  Average Epoch Time: {avg_time:.3f}s")

        if training_history["val_loss"] and training_history["val_loss"][-1] > 0:
            final_val_loss = training_history["val_loss"][-1]
            final_val_acc = training_history["val_accuracy"][-1]
            logger.info(f"  Validation Loss: {final_val_loss:.4f}")
            logger.info(f"  Validation Accuracy: {final_val_acc:.2%}")


def log_training_complete(epoch_count):
    """
    Log training completion message.

    Args:
        epoch_count (int): Total number of epochs trained
    """
    logger.info(f"Training completed after {epoch_count} epochs")


def log_model_saved(filepath):
    """
    Log model save confirmation.

    Args:
        filepath (str): Path where model was saved
    """
    logger.info(f"Model saved to: {filepath}")


def log_model_loaded(filepath):
    """
    Log model load confirmation.

    Args:
        filepath (str): Path from where model was loaded
    """
    logger.info(f"Model loaded from: {filepath}")


def log_early_stopping(epoch):
    """
    Log early stopping trigger.

    Args:
        epoch (int): Epoch at which early stopping triggered
    """
    logger.info(f"Early stopping triggered at epoch {epoch}")
