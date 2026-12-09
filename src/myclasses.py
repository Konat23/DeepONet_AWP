import torch
import numpy as np
import pickle
import os
from pathlib import Path

from deepxde.data.data import Data
from deepxde.data.sampler import BatchSampler
from deepxde.nn.pytorch.mionet import MIONetCartesianProd
from deepxde.callbacks import Callback
from deepxde import utils

class FullCartesianProd(Data):
    """Dataset for the full Cartesian product of two branch inputs and a trunk input.

    X_train and X_test each contain three arrays:
        branch1_inputs: (n_branch1, branch1_input_dim)
        branch2_inputs: (n_branch2, branch2_input_dim)
        trunk_inputs:   (n_trunk, trunk_input_dim)

    Within each split, targets must have shape (n_branch1, n_branch2, n_trunk).
    targets[i, j, k] corresponds to the input combination
    (branch1_inputs[i], branch2_inputs[j], trunk_inputs[k]).

    Batch sizes:
        None: Return the full training set.
        int: Sample the first branch and keep the other two axes complete.
        tuple or list: Sample each axis independently using the three sizes
            (branch1_batch_size, branch2_batch_size, trunk_batch_size).
    """

    def __init__(self, X_train, y_train, X_test, y_test):
        self.train_x, self.train_y = self._validate_split(
            X_train, y_train, "training"
        )
        self.test_x, self.test_y = self._validate_split(
            X_test, y_test, "test"
        )

        n_branch1, n_branch2, n_trunk = self.train_y.shape
        self.branch1_sampler = BatchSampler(n_branch1, shuffle=True)
        self.branch2_sampler = BatchSampler(n_branch2, shuffle=True)
        self.trunk_sampler = BatchSampler(n_trunk, shuffle=True)

    @staticmethod
    def _validate_split(inputs, targets, split):
        if not isinstance(inputs, (tuple, list)) or len(inputs) != 3:
            raise ValueError(
                f"The {split} inputs must contain three arrays in the order "
                "(branch1_inputs, branch2_inputs, trunk_inputs)."
            )

        inputs = tuple(np.asarray(array) for array in inputs)
        targets = np.asarray(targets)

        for axis, array in zip(("branch1", "branch2", "trunk"), inputs):
            if array.ndim != 2 or array.shape[0] == 0:
                raise ValueError(
                    f"The {split} {axis} input must be a two-dimensional "
                    f"array with at least one row. Got shape {array.shape}."
                )

        expected_shape = tuple(array.shape[0] for array in inputs)
        if targets.shape != expected_shape:
            raise ValueError(
                f"The {split} targets must have shape {expected_shape} "
                f"in (branch1, branch2, trunk) order. Got {targets.shape}."
            )

        return inputs, targets

    @staticmethod
    def _validate_batch_size(size, available, axis):
        if (
            isinstance(size, (bool, np.bool_))
            or not isinstance(size, (int, np.integer))
            or not 1 <= size <= available
        ):
            raise ValueError(
                f"The batch size for {axis} must be an integer between "
                f"1 and {available}. Got {size!r}."
            )

    def losses(self, targets, outputs, loss_fn, inputs, model, aux=None):
        return loss_fn(targets, outputs)

    def train_next_batch(self, batch_size=None):
        if batch_size is None:
            return self.train_x, self.train_y

        branch1_inputs, branch2_inputs, trunk_inputs = self.train_x

        if not isinstance(batch_size, (tuple, list)):
            self._validate_batch_size(batch_size, len(branch1_inputs), "branch1")
            branch1_idx = self.branch1_sampler.get_next(batch_size)
            batch_inputs = (branch1_inputs[branch1_idx], branch2_inputs, trunk_inputs)
            return batch_inputs, self.train_y[branch1_idx]

        if len(batch_size) != 3:
            raise ValueError(
                "Expected three batch sizes in (branch1, branch2, trunk) order."
            )

        # Validate every axis before advancing any sampler.
        for size, available, axis in zip(
            batch_size, self.train_y.shape, ("branch1", "branch2", "trunk")
        ):
            self._validate_batch_size(size, available, axis)

        branch1_idx = self.branch1_sampler.get_next(batch_size[0])
        branch2_idx = self.branch2_sampler.get_next(batch_size[1])
        trunk_idx = self.trunk_sampler.get_next(batch_size[2])

        batch_inputs = (
            branch1_inputs[branch1_idx],
            branch2_inputs[branch2_idx],
            trunk_inputs[trunk_idx],
        )
        batch_targets = self.train_y[np.ix_(branch1_idx, branch2_idx, trunk_idx)]
        return batch_inputs, batch_targets

    def test(self):
        return self.test_x, self.test_y

class MIONetFullCartesianProd(MIONetCartesianProd):
    """Evaluate a MIONet over the full Cartesian product of three input sets.

    Input shapes:
        branch1_inputs: (n_branch1, branch1_input_dim)
        branch2_inputs: (n_branch2, branch2_input_dim)
        trunk_inputs:   (n_trunk, trunk_input_dim)

    Output shape:
        (n_branch1, n_branch2, n_trunk)

    All three networks must produce feature vectors of the same width.
    This variant uses multiplicative fusion with no optional merger networks.
    """

    def forward(self, inputs):
        if (
            self.merge_operation != "mul"
            or self.merger is not None
            or self.output_merger is not None
        ):
            raise ValueError(
                "MIONetFullCartesianProd requires merge_operation='mul', "
                "layer_sizes_merger=None, and layer_sizes_output_merger=None."
            )

        branch1_inputs, branch2_inputs, trunk_inputs = inputs

        branch1_features = self.branch1(branch1_inputs)
        branch2_features = self.branch2(branch2_inputs)

        if self._input_transform is not None:
            trunk_inputs = self._input_transform(trunk_inputs)

        trunk_features = self.trunk(trunk_inputs)
        if self.trunk_last_activation:
            trunk_features = self.activation_trunk(trunk_features)

        if not (
            branch1_features.shape[-1]
            == branch2_features.shape[-1]
            == trunk_features.shape[-1]
        ):
            raise ValueError(
                "Both branch networks and the trunk network "
                "must have the same output width."
            )

        # Keep the three input axes independent and sum over the feature axis.
        outputs = torch.einsum(
            "ip,jp,kp->ijk",
            branch1_features,
            branch2_features,
            trunk_features,
        ) + self.b

        if self._output_transform is not None:
            outputs = self._output_transform(inputs, outputs)

        return outputs

class ModelCheckpointWithLossHistory(Callback):
    """Save checkpoints, loss history, training state, and the best epoch.

    Args:
        filepath (str): Prefix of filenames to save the model file.
        verbose (int): Verbosity mode, 0 or 1.
        save_better_only (bool): Only save when the monitored loss improves.
        period (int): Interval between checkpoints.
        monitor (str): Either 'train loss' or 'test loss'.
        loss_history_path (str): Optional path to save loss history.
    """

    def __init__(
        self,
        filepath,
        verbose=0,
        save_better_only=False,
        period=1,
        monitor="train loss",
        loss_history_path=None,
    ):
        super().__init__()

        self.filepath = filepath
        self.verbose = verbose
        self.save_better_only = save_better_only
        self.period = period
        self.monitor = monitor
        self.loss_history_path = loss_history_path

        self.monitor_op = np.less
        self.epochs_since_last_save = 0
        self.best = np.inf
        self.best_epoch = None

        self._restored = False

    def save_loss_history(self, loss_history, fname):
        """Save training and testing loss history to a text file."""

        loss = np.hstack(
            (
                np.array(loss_history.steps)[:, None],
                np.array(loss_history.loss_train),
                np.array(loss_history.loss_test),
                np.array(loss_history.metrics_test),
            )
        )

        np.savetxt(
            fname,
            loss,
            header="step, loss_train, loss_test, metrics_test",
        )

    def save_training_state(self, model_path):
        """Save the complementary training state."""

        state_path = Path(model_path).with_suffix(".state.pkl")

        scheduler = getattr(self.model, "lr_scheduler", None)

        # Exclude large datasets and temporary predictions.
        excluded_keys = {
            "X_train",
            "y_train",
            "train_aux_vars",
            "X_test",
            "y_test",
            "test_aux_vars",
            "y_pred_train",
            "y_pred_test",
            "y_std_test",
        }

        train_state = {
            key: value
            for key, value in vars(self.model.train_state).items()
            if key not in excluded_keys
        }

        state = {
            "train_state": train_state,
            "loss_history": vars(self.model.losshistory).copy(),
            "scheduler": (
                scheduler.state_dict()
                if scheduler is not None
                else None
            ),
            "callback_state": {
                "best": self.best,
                "best_epoch": self.best_epoch,
                "epochs_since_last_save": self.epochs_since_last_save,
            },
        }

        # Write to a temporary file before replacing the destination.
        temp_path = state_path.with_suffix(".pkl.tmp")

        with open(temp_path, "wb") as file:
            pickle.dump(
                state,
                file,
                protocol=pickle.HIGHEST_PROTOCOL,
            )

        os.replace(temp_path, state_path)

        if self.verbose > 0:
            print(f"Training state saved to {state_path}")

    def restore_training_state(
        self,
        model,
        model_path,
        device=None,
    ):
        """Restore the native checkpoint and training state."""

        state_path = Path(model_path).with_suffix(".state.pkl")

        if not state_path.exists():
            raise FileNotFoundError(
                f"Training state file not found: {state_path}"
            )

        with open(state_path, "rb") as file:
            state = pickle.load(file)

        scheduler = getattr(model, "lr_scheduler", None)

        if state["scheduler"] is not None and scheduler is None:
            raise ValueError(
                "The checkpoint contains a scheduler, "
                "but the current model does not."
            )

        # Restore native DeepXDE checkpoint.
        model.restore(
            str(model_path),
            device=device,
            verbose=self.verbose,
        )

        # Restore training state.
        vars(model.train_state).update(state["train_state"])

        # Restore loss history.
        vars(model.losshistory).update(state["loss_history"])

        # Restore learning rate scheduler.
        if state["scheduler"] is not None:
            scheduler.load_state_dict(state["scheduler"])

        # Restore callback state.
        self.best = state["callback_state"]["best"]
        self.best_epoch = state["callback_state"].get("best_epoch")

        if self.best_epoch is None and np.isfinite(self.best):
            self.best_epoch = model.train_state.epoch

        if self.best_epoch is not None:
            self.save_best_model_epoch(self.best_epoch)

        self.epochs_since_last_save = state[
            "callback_state"
        ]["epochs_since_last_save"]

        self._restored = True

        if self.verbose > 0:
            print(f"Training state restored from {state_path}")
            print(
                f"Current step: {model.train_state.step}"
            )
            print(
                f"Loss history records: "
                f"{len(model.losshistory.steps)}"
            )

    def on_train_begin(self):
        """Remove duplicate loss records after restoring."""

        if not self._restored:
            return

        history = self.model.losshistory

        # DeepXDE evaluates the model at the start of train().
        # Preserve the original record if the step is duplicated.
        if (
            len(history.steps) >= 2
            and history.steps[-1] == history.steps[-2]
        ):
            history.steps.pop()
            history.loss_train.pop()
            history.loss_test.pop()
            history.metrics_test.pop()

        self._restored = False

    def on_epoch_end(self):
        """Save the model and training state periodically."""

        self.epochs_since_last_save += 1

        if self.epochs_since_last_save < self.period:
            return

        self.epochs_since_last_save = 0

        current = self.get_monitor_value()
        improved = self.monitor_op(current, self.best)

        should_save = not self.save_better_only or improved

        if should_save:
            previous_best = self.best
            save_path = self.model.save(
                self.filepath,
                verbose=0 if self.save_better_only else self.verbose,
            )

            if improved:
                self.best = current
                self.best_epoch = self.model.train_state.epoch
                self.save_best_model_epoch(self.best_epoch)

            if self.save_better_only and self.verbose > 0:
                print(
                    "Step {}: {} improved from {:.2e} "
                    "to {:.2e}, saving model to {} ...\n"
                    .format(
                        self.model.train_state.step,
                        self.monitor,
                        previous_best,
                        current,
                        save_path,
                    )
                )

        # Save training state only when a checkpoint is saved.
        if should_save:
            self.save_training_state(save_path)

        # Save the text loss history independently.
        if self.loss_history_path is not None:
            self.save_loss_history(
                self.model.losshistory,
                self.loss_history_path,
            )

            if self.verbose > 0:
                print(
                    f"Loss history saved to "
                    f"{self.loss_history_path}"
                )

    def save_best_model_epoch(self, epoch):
        """Save the best model's epoch number next to the checkpoint."""

        best_model_path = Path(self.filepath).parent / "best_step"
        temp_path = best_model_path.with_suffix(".tmp")

        with open(temp_path, "w", encoding="utf-8") as file:
            file.write(f"{epoch}\n")

        os.replace(temp_path, best_model_path)

    def get_monitor_value(self):
        """Return the monitored loss."""

        if self.monitor == "train loss":
            result = sum(self.model.train_state.loss_train)

        elif self.monitor == "test loss":
            result = sum(self.model.train_state.loss_test)

        else:
            raise ValueError(
                "The specified monitor function is incorrect."
            )

        return result