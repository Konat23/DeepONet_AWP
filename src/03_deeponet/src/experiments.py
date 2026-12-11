import multiprocessing
import os
import sys

import numpy as np

SOURCE_DIR = os.path.dirname(os.path.abspath(__file__))
PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(SOURCE_DIR)))
sys.path.insert(0, SOURCE_DIR)
sys.path.insert(0, PROJECT_ROOT)

from src.constants import DATA_NAME, EXPERIMENT, SAMPLER
from src.utils import save_config


SOURCE_DATA_PATH = os.path.join(
    "data", "processed", DATA_NAME, "train_val", SAMPLER
)
OUTPUT_DATA_PATH = "output"
MAX_POINTS = 2**17


def load_experiment_dimensions(data_path):
    with np.load(os.path.join(data_path, "train.npz")) as data:
        n_locs, n_train, n_points = data["y_train"].shape
        m = data["X_train0"].shape[1]
        dim_loc = data["X_train2"].shape[1]
        dim_x = data["X_train1"].shape[1]

    return n_locs, n_train, n_points, m, dim_loc, dim_x


def worker_iterate_network_size(
    layer_size,
    num_layers,
    gpu_id,
    m,
    epochs,
    dim_loc,
    dim_x,
    optimizer,
    lr,
    dropout,
    batch_size,
    activation,
    initializer,
    n_locs,
    n_train,
    n_points,
):
    os.environ["CUDA_DEVICE_ORDER"] = "PCI_BUS_ID"
    os.environ["CUDA_VISIBLE_DEVICES"] = str(gpu_id)

    import main

    print(
        f"\033[32m Ejecutando capas={num_layers}, "
        f"tamaño={layer_size} en GPU {gpu_id} \033[0m"
    )

    branch_net1 = [dim_loc] + [layer_size] * (num_layers + 1)
    branch_net2 = [m] + [layer_size] * (num_layers + 1)
    trunk_net = [dim_x] + [layer_size] * (num_layers + 1)
    net = main.MIONetFullCartesianProd(
        branch_net1,
        branch_net2,
        trunk_net,
        activation,
        initializer,
    )

    parameter = f"size_{layer_size}_layers_{num_layers}"
    result_dir = os.path.join(
        OUTPUT_DATA_PATH, "experiments", EXPERIMENT, parameter
    )
    model_dir = os.path.join(OUTPUT_DATA_PATH, "models", EXPERIMENT, parameter)
    os.makedirs(result_dir, exist_ok=True)

    save_config(
        model_dir,
        activation,
        initializer,
        layer_size,
        num_layers,
        dropout,
        optimizer,
        lr,
    )
    train_state, elapsed_time = main.run(
        m,
        net,
        optimizer,
        lr,
        batch_size,
        epochs,
        data_path=SOURCE_DATA_PATH,
        model_path=model_dir,
        result_path=result_dir,
        loss_history_path=result_dir,
        n_train=n_train,
        n_points=n_points,
        n_locs=n_locs,
    )

    print(
        f"\033[34m Finalizado capas={num_layers}, tamaño={layer_size}. "
        f"Tiempo: {elapsed_time:.2f}s, "
        f"Loss train: {train_state.best_loss_train:.3e}, "
        f"loss test: {train_state.best_loss_test} "
        f"at step {train_state.best_step} \033[0m"
    )


def worker_iterate_data_size(
    n_train,
    n_points,
    gpu_id,
    m,
    epochs,
    dim_loc,
    dim_x,
    optimizer,
    lr,
    dropout,
    batch_size,
    activation,
    initializer,
    layer_size,
    num_layers,
    n_locs,
    random_seed,
    restore_checkpoint
):
    os.environ["CUDA_DEVICE_ORDER"] = "PCI_BUS_ID"
    os.environ["CUDA_VISIBLE_DEVICES"] = str(gpu_id)

    import main

    main.dde.config.set_random_seed(random_seed)

    print(
        f"\033[32m Ejecutando n_train={n_train}, "
        f"n_points={n_points} en GPU {gpu_id} \033[0m"
    )

    branch_net1 = [dim_loc] + [layer_size] * (num_layers + 1)
    branch_net2 = [m] + [layer_size] * (num_layers + 1)
    trunk_net = [dim_x] + [layer_size] * (num_layers + 1)
    net = main.MIONetFullCartesianProd(
        branch_net1,
        branch_net2,
        trunk_net,
        activation,
        initializer,
    )

    parameter = f"data_ntrain_{n_train}_npoints_{n_points}"
    result_dir = os.path.join(
        OUTPUT_DATA_PATH, "experiments", EXPERIMENT, parameter
    )
    model_dir = os.path.join(OUTPUT_DATA_PATH, "models", EXPERIMENT, parameter)
    os.makedirs(result_dir, exist_ok=True)

    save_config(
        model_dir,
        activation,
        initializer,
        layer_size,
        num_layers,
        dropout,
        optimizer,
        lr,
    )
    train_state, elapsed_time = main.run(
        m,
        net,
        optimizer,
        lr,
        batch_size,
        epochs,
        data_path=SOURCE_DATA_PATH,
        model_path=model_dir,
        result_path=result_dir,
        loss_history_path=result_dir,
        n_train=n_train,
        n_points=n_points,
        n_locs=n_locs,
        restore_checkpoint=restore_checkpoint,
    )

    print(
        f"\033[34m Finalizado n_train={n_train}, n_points={n_points}. "
        f"Tiempo: {elapsed_time:.2f}s, "
        f"Loss train: {train_state.best_loss_train:.3e}, "
        f"loss test: {train_state.best_loss_test:.3e} "
        f"at step {train_state.best_step} \033[0m"
    )


def write_experiment_hyperparameters(path, parameters):
    os.makedirs(path, exist_ok=True)
    with open(
        os.path.join(path, "hyperparameters.txt"),
        "w",
        encoding="utf-8",
    ) as file:
        for key, value in parameters.items():
            file.write(f"{key}: {value}\n")


def iterate_network_size():
    multiprocessing.set_start_method("spawn", force=True)

    n_locs, n_train, available_points, m, dim_loc, dim_x = (
        load_experiment_dimensions(SOURCE_DATA_PATH)
    )
    n_points = min(MAX_POINTS, available_points)
    epochs = 100_000
    optimizer = "adam"
    lr = 0.0001
    dropout = 0
    batch_size = 4096
    activation = "relu"
    initializer = "Glorot normal"

    layer_sizes = [60, 330, 600]
    num_layers_list = [2, 6, 10]
    gpu_indices = [5, 6, 7]
    combinations = [
        (size, layers)
        for size in layer_sizes
        for layers in num_layers_list
    ]

    experiment_dir = os.path.join(OUTPUT_DATA_PATH, "experiments", EXPERIMENT)
    write_experiment_hyperparameters(
        experiment_dir,
        {
            "experiment": EXPERIMENT,
            "sampler": SAMPLER,
            "data": DATA_NAME,
            "m": m,
            "dim_loc": dim_loc,
            "dim_x": dim_x,
            "n_locs": n_locs,
            "n_train": n_train,
            "n_points": n_points,
            "iterations": epochs,
            "optimizer": optimizer,
            "lr": lr,
            "batch_size": batch_size,
            "activation": activation,
            "initializer": initializer,
            "dropout": dropout,
            "layer_sizes_list": layer_sizes,
            "num_layers_list": num_layers_list,
        },
    )

    processes = []
    for i, (layer_size, num_layers) in enumerate(combinations):
        gpu_id = gpu_indices[i % len(gpu_indices)]
        process = multiprocessing.Process(
            target=worker_iterate_network_size,
            args=(
                layer_size,
                num_layers,
                gpu_id,
                m,
                epochs,
                dim_loc,
                dim_x,
                optimizer,
                lr,
                dropout,
                batch_size,
                activation,
                initializer,
                n_locs,
                n_train,
                n_points,
            ),
        )
        process.start()
        processes.append(process)

    for process in processes:
        process.join()


def iterate_data_size():
    multiprocessing.set_start_method("spawn", force=True)

    n_locs, total_n_train, available_points, m, dim_loc, dim_x = (
        load_experiment_dimensions(SOURCE_DATA_PATH)
    )
    total_n_points = min(MAX_POINTS, available_points)
    epochs = 100_000
    optimizer = "adam"
    lr = 0.001
    batch_size = 2**14  # 16384
    activation = "relu"
    initializer = "Glorot normal"
    dropout = 0
    random_seed = 1234
    layer_size = 600
    num_layers = 10
    restore_checkpoint = True

    n_train_sizes = [
        int(total_n_train * fraction) for fraction in (0.375, 0.6825, 1)
    ]
    n_points_sizes = [
        int(total_n_points * fraction) for fraction in (0.25, 0.5, 1)
    ]
    combinations = [
        (n_train, n_points)
        for n_train in n_train_sizes
        for n_points in n_points_sizes
    ]
    gpu_assignment = [5] * 4 + [6] * 3 + [7] * 2
    if len(gpu_assignment) != len(combinations):
        raise ValueError(
            "The GPU grouping requires exactly nine data-size experiments."
        )

    experiment_dir = os.path.join(OUTPUT_DATA_PATH, "experiments", EXPERIMENT)
    write_experiment_hyperparameters(
        experiment_dir,
        {
            "experiment": EXPERIMENT,
            "sampler": SAMPLER,
            "data": DATA_NAME,
            "m": m,
            "dim_loc": dim_loc,
            "dim_x": dim_x,
            "n_locs": n_locs,
            "iterations": epochs,
            "optimizer": optimizer,
            "lr": lr,
            "batch_size": batch_size,
            "activation": activation,
            "initializer": initializer,
            "layer_size": layer_size,
            "num_layers": num_layers,
            "dropout": dropout,
            "random_seed": random_seed,
            "restore_checkpoint": restore_checkpoint,
            "n_train_list": n_train_sizes,
            "n_points_list": n_points_sizes,
        },
    )

    processes = []
    for i, (n_train, n_points) in enumerate(combinations):
        gpu_id = gpu_assignment[i]
        process = multiprocessing.Process(
            target=worker_iterate_data_size,
            args=(
                n_train,
                n_points,
                gpu_id,
                m,
                epochs,
                dim_loc,
                dim_x,
                optimizer,
                lr,
                dropout,
                batch_size,
                activation,
                initializer,
                layer_size,
                num_layers,
                n_locs,
                random_seed,
                restore_checkpoint,
            ),
        )
        process.start()
        processes.append(process)

    for process in processes:
        process.join()


if __name__ == "__main__":
    # iterate_network_size()
    iterate_data_size()
    print("Todos los experimentos han finalizado.")
