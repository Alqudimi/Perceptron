import math


class TrainingHistory:
    """
    Track and manage training history metrics.
    """
    
    def __init__(self):
        """Initialize training history storage."""
        self.history = {
            'train_loss': [],
            'train_accuracy': [],
            'val_loss': [],
            'val_accuracy': [],
            'learning_rates': [],
            'gradient_norms': [],
            'weight_norms': [],
            'epoch_times': [],
            'convergence_data': []
        }
        self.epoch_count = 0
    
    def record_epoch(self, loss, accuracy, val_loss, val_accuracy, epoch_time, 
                    learning_rate, weights):
        """
        Record metrics for current epoch.
        
        Args:
            loss (float): Training loss
            accuracy (float): Training accuracy
            val_loss (float): Validation loss
            val_accuracy (float): Validation accuracy
            epoch_time (float): Epoch duration in seconds
            learning_rate (float): Current learning rate
            weights (list): Model weights
        """
        self.history['train_loss'].append(loss)
        self.history['train_accuracy'].append(accuracy)
        self.history['val_loss'].append(val_loss)
        self.history['val_accuracy'].append(val_accuracy)
        self.history['epoch_times'].append(epoch_time)
        self.history['learning_rates'].append(learning_rate)
        
        grad_norm = math.sqrt(sum(w * w for w in weights)) / len(weights)
        self.history['gradient_norms'].append(grad_norm)
        
        weight_norm = math.sqrt(sum(w * w for w in weights))
        self.history['weight_norms'].append(weight_norm)
        
        self.epoch_count += 1
    
    def get_history(self):
        """
        Get complete training history.
        
        Returns:
            dict: Training history data
        """
        return self.history
    
    def get_latest_metrics(self):
        """
        Get metrics from the most recent epoch.
        
        Returns:
            dict: Latest metrics or None if no history
        """
        if not self.history['train_loss']:
            return None
        
        return {
            'train_loss': self.history['train_loss'][-1],
            'train_accuracy': self.history['train_accuracy'][-1],
            'val_loss': self.history['val_loss'][-1],
            'val_accuracy': self.history['val_accuracy'][-1],
            'learning_rate': self.history['learning_rates'][-1],
            'epoch_time': self.history['epoch_times'][-1]
        }
    
    def get_best_metrics(self):
        """
        Get best metrics achieved during training.
        
        Returns:
            dict: Best metrics
        """
        if not self.history['train_loss']:
            return None
        
        best_train_acc = max(self.history['train_accuracy'])
        best_val_acc = max(self.history['val_accuracy']) if any(self.history['val_accuracy']) else 0
        best_train_loss = min(self.history['train_loss'])
        best_val_loss = min([l for l in self.history['val_loss'] if l > 0], default=0)
        
        return {
            'best_train_accuracy': best_train_acc,
            'best_val_accuracy': best_val_acc,
            'best_train_loss': best_train_loss,
            'best_val_loss': best_val_loss
        }
    
    def get_average_epoch_time(self):
        """
        Get average time per epoch.
        
        Returns:
            float: Average epoch time in seconds
        """
        if not self.history['epoch_times']:
            return 0
        return sum(self.history['epoch_times']) / len(self.history['epoch_times'])
    
    def clear(self):
        """Clear all training history."""
        self.__init__()
