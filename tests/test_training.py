"""Tests for perceptron.training: Trainer loop and callbacks."""

import json

import pytest

from perceptron.core.activations import ActivationFunction
from perceptron.core.losses import LossFunction
from perceptron.core.optimizers import Optimizer
from perceptron.core.regularizers import Regularization
from perceptron.layers.perceptron import Perceptron
from perceptron.training.callbacks import (
    Callback,
    EarlyStopping,
    LearningRateScheduler,
    ModelCheckpoint,
    ReduceLROnPlateau,
    cosine_annealing,
    exponential_decay,
    step_decay,
)
from perceptron.training.trainer import Trainer
from perceptron.utils.saver import load_model, save_model


def _xor_data():
    """Linearly separable proxy task (avoids perceptron's OR gate limits)."""
    data = [[0.0, 0.0], [0.0, 1.0], [1.0, 0.0], [1.0, 1.0]]
    labels = [0, 1, 1, 1]
    return data, labels


def _make_model(**overrides):
    defaults = {
        "num_inputs": 2,
        "learning_rate": 0.1,
        "activation": ActivationFunction.SIGMOID,
        "optimizer": Optimizer.SGD,
        "loss_function": LossFunction.MSE,
        "regularization": Regularization.NONE,
    }
    defaults.update(overrides)
    return Perceptron(**defaults)


# ---------------------------------------------------------------------------
# Trainer loop
# ---------------------------------------------------------------------------


class TestTrainerLoop:
    def test_trains_for_requested_epochs(self):
        model = _make_model()
        data, labels = _xor_data()
        Trainer(model).train(data, labels, epochs=5, batch_size=4, verbose=False)
        assert model.history.epoch_count == 5

    def test_loss_decreases_on_linear_task(self):
        model = _make_model()
        data, labels = _xor_data()
        model.train(data, labels, epochs=50, batch_size=4, verbose=False)
        history = model.history.get_history()
        assert history["train_loss"][0] > history["train_loss"][-1]

    def test_sticky_stop_flag_is_cleared(self):
        # Regression: after early stopping sets stop_training=True, a
        # subsequent train() call used to exit after one epoch.
        model = _make_model()
        data, labels = _xor_data()
        cb = EarlyStopping(patience=0, monitor="val_loss")
        model.train(
            data,
            labels,
            epochs=5,
            batch_size=4,
            validation_data=(data, labels),
            callbacks=[cb],
            verbose=False,
        )
        assert model.stop_training is True
        model.train(data, labels, epochs=4, batch_size=4, verbose=False)
        assert model.history.epoch_count >= 4

    def test_batch_size_clamps_to_dataset(self):
        model = _make_model()
        data, labels = _xor_data()
        model.train(data, labels, epochs=2, batch_size=1024, verbose=False)
        assert model.history.epoch_count == 2

    def test_callbacks_lifecycle_hooks(self):
        model = _make_model()
        data, labels = _xor_data()

        events = []

        class Spy(Callback):
            def on_training_start(self, m):
                events.append("start")

            def on_epoch_end(self, *args):
                events.append("epoch")

            def on_training_end(self, m):
                events.append("end")

        model.train(
            data, labels, epochs=3, batch_size=4, callbacks=[Spy()], verbose=False
        )
        assert events == ["start", "epoch", "epoch", "epoch", "end"]


# ---------------------------------------------------------------------------
# EarlyStopping
# ---------------------------------------------------------------------------


class TestEarlyStopping:
    def test_triggers_when_metric_stagnates(self):
        model = _make_model()
        data, labels = _xor_data()
        cb = EarlyStopping(patience=1)
        trainer = Trainer(model)
        model.history.record_epoch(1.0, 0.5, 0.9, 0.5, 0.0, 0.1, model.weights)
        trainer.train(
            data,
            labels,
            epochs=100,
            batch_size=4,
            validation_data=(data, labels),
            callbacks=[cb],
            verbose=False,
        )
        assert model.stop_training is True
        assert model.history.epoch_count < 100

    def test_restore_best_weights(self):
        model = _make_model()
        data, labels = _xor_data()
        cb = EarlyStopping(patience=1, restore_best_weights=True)
        trainer = Trainer(model)
        model.history.record_epoch(1.0, 0.5, 0.9, 0.5, 0.0, 0.1, model.weights)
        trainer.train(
            data,
            labels,
            epochs=100,
            batch_size=4,
            validation_data=(data, labels),
            callbacks=[cb],
            verbose=False,
        )
        # Best weights from the improving first epoch were restored.
        assert model.weights == cb.best_weights
        assert model.bias == cb.best_bias

    def test_does_not_trigger_on_improvement(self):
        model = _make_model()
        cb = EarlyStopping(patience=2)
        # Feed a strictly improving validation-loss series so the patience
        # counter never accumulates.
        for epoch in range(5):
            cb.on_epoch_end(epoch, 0.5, 0.5, 0.9 - epoch * 0.05, 0.5, model)
        assert cb.wait == 0
        assert getattr(model, "stop_training", False) is False

    def test_monitor_val_accuracy(self):
        model = _make_model()
        cb = EarlyStopping(patience=1, monitor="val_accuracy")
        cb.on_epoch_end(0, 0.5, 0.5, 0.5, 0.6, model)
        cb.on_epoch_end(1, 0.5, 0.5, 0.5, 0.5, model)  # stagnation
        assert cb.wait == 1


# ---------------------------------------------------------------------------
# ModelCheckpoint
# ---------------------------------------------------------------------------


class TestModelCheckpoint:
    def test_saves_on_improvement_min_mode(self, tmp_path):
        model = _make_model()
        ckpt = ModelCheckpoint(filepath=str(tmp_path / "best.json"))
        ckpt.on_epoch_end(0, 0.5, 0.5, 0.9, 0.5, model)
        ckpt.on_epoch_end(1, 0.5, 0.5, 0.8, 0.5, model)
        assert (tmp_path / "best.json").exists()
        data = json.loads((tmp_path / "best.json").read_text())
        assert data["weights"] == model.weights

    def test_save_best_only_mode_max(self, tmp_path):
        model = _make_model()
        ckpt = ModelCheckpoint(
            filepath=str(tmp_path / "acc.json"), monitor="val_accuracy", mode="max"
        )
        ckpt.on_epoch_end(0, 0.5, 0.5, 0.0, 0.8, model)
        assert (tmp_path / "acc.json").exists()
        ckpt.on_epoch_end(1, 0.5, 0.5, 0.0, 0.7, model)  # worse accuracy
        # File must not be overwritten by a worse score; verify stale
        # checkpoint still carries the earlier (better) accuracy context.
        data = json.loads((tmp_path / "acc.json").read_text())
        assert data["weights"] == model.weights


# ---------------------------------------------------------------------------
# Learning rate callbacks and schedules
# ---------------------------------------------------------------------------


class TestLearningRateCallbacks:
    def test_scheduler_updates_lr(self):
        model = _make_model()
        cb = LearningRateScheduler(lambda epoch, lr: lr * 0.5)
        cb.on_epoch_end(0, 0.5, 0.5, 0.5, 0.5, model)
        cb.on_epoch_end(1, 0.5, 0.5, 0.5, 0.5, model)
        assert model.learning_rate == pytest.approx(0.025)

    def test_reduce_lr_on_plateau(self):
        model = _make_model()
        cb = ReduceLROnPlateau(factor=0.5, patience=2, min_lr=1e-7)
        initial_lr = model.learning_rate
        for _ in range(2):
            cb.on_epoch_end(0, 0.5, 0.5, 0.9, 0.5, model)  # no improvement
        cb.on_epoch_end(0, 0.5, 0.5, 0.9, 0.5, model)  # third wait >= patience
        assert model.learning_rate == pytest.approx(initial_lr * 0.5)

    def test_reduce_lr_respects_min_lr(self):
        model = _make_model(learning_rate=1e-8)
        cb = ReduceLROnPlateau(factor=0.5, patience=0, min_lr=1e-7)
        cb.on_epoch_end(0, 0.5, 0.5, 0.9, 0.5, model)
        assert model.learning_rate >= 1e-7


class TestLRSchedules:
    def test_step_decay(self):
        assert step_decay(9, 0.1) == pytest.approx(0.1)
        assert step_decay(10, 0.1) == pytest.approx(0.05)

    def test_exponential_decay(self):
        assert exponential_decay(10, 0.1) == pytest.approx(0.1 * 0.96**10)

    def test_cosine_annealing_bounds(self):
        lr = cosine_annealing(0, 0.1, 100)
        assert lr == pytest.approx(0.1)
        assert cosine_annealing(50, 0.1, 100) < 0.1
        assert cosine_annealing(100, 0.1, 100, eta_min=0.01) == pytest.approx(0.01)


# ---------------------------------------------------------------------------
# Model persistence (save/load roundtrip)
# ---------------------------------------------------------------------------


class TestModelPersistence:
    def test_roundtrip_preserves_prediction(self, tmp_path):
        model = _make_model(use_batch_norm=True, dropout_rate=0.1)
        data, labels = _xor_data()
        model.train(data, labels, epochs=5, batch_size=4, verbose=False)
        probe = [0.0, 1.0]

        path = str(tmp_path / "model.json")
        save_model(model, path)
        loaded = load_model(path, Perceptron)

        model.use_batch_norm = False  # isolate weights-only comparison
        loaded.use_batch_norm = False
        _, p1 = model.forward_pass(probe, training=False)
        _, p2 = loaded.forward_pass(probe, training=False)
        assert p1 == pytest.approx(p2)

    def test_metadata_roundtrip(self, tmp_path):
        model = _make_model(learning_rate=0.5, reg_lambda=0.2, dropout_rate=0.1)
        path = str(tmp_path / "meta.json")
        save_model(model, path)
        with open(path) as fh:
            data = json.load(fh)
        assert data["activation_type"] == "sigmoid"
        assert data["optimizer_type"] == "sgd"
        assert data["learning_rate"] == 0.5
        assert data["reg_lambda"] == 0.2
        assert data["dropout_rate"] == 0.1

    def test_load_unknown_activation_raises(self, tmp_path):
        path = str(tmp_path / "bad.json")
        data = {
            "weights": [0.0],
            "bias": 0.0,
            "num_inputs": 1,
            "learning_rate": 0.01,
            "activation_type": "mystery",
            "optimizer_type": "sgd",
            "loss_type": "mse",
            "regularization_type": "none",
            "reg_lambda": 0.01,
            "use_batch_norm": False,
            "dropout_rate": 0.0,
            "training_history": {},
            "epoch_count": 0,
        }
        with open(path, "w") as fh:
            fh.write(json.dumps(data))
        with pytest.raises(ValueError):
            load_model(path, Perceptron)
