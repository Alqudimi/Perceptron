from ..utils.logger import log_early_stopping


class Callback:
    """Base callback class for training callbacks."""
    
    def on_epoch_end(self, epoch, loss, accuracy, val_loss, val_accuracy, model):
        """
        Called at the end of each epoch.
        
        Args:
            epoch (int): Current epoch number
            loss (float): Training loss
            accuracy (float): Training accuracy
            val_loss (float): Validation loss
            val_accuracy (float): Validation accuracy
            model: Perceptron model instance
        """
        pass
    
    def on_training_start(self, model):
        """
        Called at the start of training.
        
        Args:
            model: Perceptron model instance
        """
        pass
    
    def on_training_end(self, model):
        """
        Called at the end of training.
        
        Args:
            model: Perceptron model instance
        """
        pass


class EarlyStopping(Callback):
    """
    Early stopping callback to halt training when validation loss stops improving.
    
    Args:
        patience (int): Number of epochs to wait before stopping
        min_delta (float): Minimum change to qualify as improvement
        restore_best_weights (bool): Whether to restore best weights
        monitor (str): Metric to monitor ('val_loss' or 'val_accuracy')
    """
    
    def __init__(self, patience=10, min_delta=0.001, restore_best_weights=True, monitor='val_loss'):
        self.patience = patience
        self.min_delta = min_delta
        self.restore_best_weights = restore_best_weights
        self.monitor = monitor
        self.best_score = float('inf') if monitor == 'val_loss' else float('-inf')
        self.wait = 0
        self.best_weights = None
        self.best_bias = None
    
    def on_epoch_end(self, epoch, loss, accuracy, val_loss, val_accuracy, model):
        """Check for improvement and trigger early stopping if needed."""
        current_score = val_loss if self.monitor == 'val_loss' else val_accuracy
        
        if self.monitor == 'val_loss':
            improved = current_score < self.best_score - self.min_delta
        else:
            improved = current_score > self.best_score + self.min_delta
        
        if improved:
            self.best_score = current_score
            self.wait = 0
            if self.restore_best_weights:
                self.best_weights = model.weights.copy()
                self.best_bias = model.bias
        else:
            self.wait += 1
        
        if self.wait >= self.patience:
            log_early_stopping(epoch)
            if self.restore_best_weights and self.best_weights:
                model.weights = self.best_weights
                model.bias = self.best_bias
            model.stop_training = True


class ModelCheckpoint(Callback):
    """
    Save model checkpoint when validation performance improves.
    
    Args:
        filepath (str): Path to save model
        monitor (str): Metric to monitor
        save_best_only (bool): Only save when metric improves
        mode (str): 'min' or 'max' for the monitored metric
    """
    
    def __init__(self, filepath='checkpoint.json', monitor='val_loss', 
                 save_best_only=True, mode='min'):
        self.filepath = filepath
        self.monitor = monitor
        self.save_best_only = save_best_only
        self.mode = mode
        self.best_score = float('inf') if mode == 'min' else float('-inf')
    
    def on_epoch_end(self, epoch, loss, accuracy, val_loss, val_accuracy, model):
        """Save model checkpoint if conditions are met."""
        from ..utils.saver import save_model
        
        current_score = val_loss if self.monitor == 'val_loss' else val_accuracy
        
        should_save = False
        if not self.save_best_only:
            should_save = True
        elif self.mode == 'min' and current_score < self.best_score:
            should_save = True
            self.best_score = current_score
        elif self.mode == 'max' and current_score > self.best_score:
            should_save = True
            self.best_score = current_score
        
        if should_save:
            save_model(model, self.filepath)


class LearningRateScheduler(Callback):
    """
    Learning rate scheduler callback.
    
    Args:
        schedule: Function that takes epoch and current lr, returns new lr
    """
    
    def __init__(self, schedule):
        self.schedule = schedule
    
    def on_epoch_end(self, epoch, loss, accuracy, val_loss, val_accuracy, model):
        """Update learning rate according to schedule."""
        new_lr = self.schedule(epoch, model.learning_rate)
        model.learning_rate = new_lr


class ReduceLROnPlateau(Callback):
    """
    Reduce learning rate when metric stops improving.
    
    Args:
        monitor (str): Metric to monitor
        factor (float): Factor to reduce learning rate by
        patience (int): Number of epochs to wait before reducing
        min_lr (float): Minimum learning rate
        mode (str): 'min' or 'max' for the monitored metric
    """
    
    def __init__(self, monitor='val_loss', factor=0.5, patience=5, 
                 min_lr=1e-7, mode='min'):
        self.monitor = monitor
        self.factor = factor
        self.patience = patience
        self.min_lr = min_lr
        self.mode = mode
        self.wait = 0
        self.best_score = float('inf') if mode == 'min' else float('-inf')
    
    def on_epoch_end(self, epoch, loss, accuracy, val_loss, val_accuracy, model):
        """Reduce learning rate if metric hasn't improved."""
        current_score = val_loss if self.monitor == 'val_loss' else val_accuracy
        
        if self.mode == 'min':
            improved = current_score < self.best_score
        else:
            improved = current_score > self.best_score
        
        if improved:
            self.best_score = current_score
            self.wait = 0
        else:
            self.wait += 1
        
        if self.wait >= self.patience:
            new_lr = max(model.learning_rate * self.factor, self.min_lr)
            if new_lr != model.learning_rate:
                model.learning_rate = new_lr
                self.wait = 0


def step_decay(epoch, initial_lr, drop_rate=0.5, epochs_drop=10):
    """
    Step decay learning rate schedule.
    
    Args:
        epoch (int): Current epoch
        initial_lr (float): Initial learning rate
        drop_rate (float): Rate to drop learning rate by
        epochs_drop (int): Drop learning rate every N epochs
        
    Returns:
        float: New learning rate
    """
    return initial_lr * (drop_rate ** (epoch // epochs_drop))


def exponential_decay(epoch, initial_lr, decay_rate=0.96):
    """
    Exponential decay learning rate schedule.
    
    Args:
        epoch (int): Current epoch
        initial_lr (float): Initial learning rate
        decay_rate (float): Decay rate per epoch
        
    Returns:
        float: New learning rate
    """
    return initial_lr * (decay_rate ** epoch)


def cosine_annealing(epoch, initial_lr, T_max, eta_min=0):
    """
    Cosine annealing learning rate schedule.
    
    Args:
        epoch (int): Current epoch
        initial_lr (float): Initial learning rate
        T_max (int): Maximum number of iterations
        eta_min (float): Minimum learning rate
        
    Returns:
        float: New learning rate
    """
    import math
    return eta_min + (initial_lr - eta_min) * (1 + math.cos(math.pi * epoch / T_max)) / 2
