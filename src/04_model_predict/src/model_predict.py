"""
Predict a propagation using the DeepONet model
"""

import os
import time
import joblib
import numpy as np
from sklearn.preprocessing import MaxAbsScaler
import sys
sys.path.append(os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(__file__)))))
os.environ["DDE_BACKEND"] = "pytorch"
from src.utils import mean_squared_error_outlier,  quick_save, trim_to_65535_cartesian_vel, sorting_key
from src.myclasses import FullCartesianProd, MIONetFullCartesianProd
from src.constants import EXPERIMENT, SAMPLER, NORMALIZE_BY, DATA_NAME
import json
import glob
#import tensorflow as tf


# ========== PATH CONFIGURATION ==========
INPUT_PATH = os.path.join("data")
OUTPUT_PATH = os.path.join("output")
#os.path.join("/mnt/compartida/sguerrero_cps/kioto_backup/deeponet_acustic_wave")
DATA_PATH = os.path.join(INPUT_PATH, "processed",DATA_NAME,"train_val", SAMPLER)
REF_PATH =  os.path.join(INPUT_PATH, "processed",DATA_NAME, "ref")
SCALER_DIR = os.path.join(INPUT_PATH,"processed",DATA_NAME, "train_val")
MODEL_PATH = os.path.join(OUTPUT_PATH,"models", EXPERIMENT)
RESULTS_PATH = os.path.join(OUTPUT_PATH, "experiments", EXPERIMENT)

# Number of Models to test
N_test = 100
# ========== TF CONFIGURATION ==========

os.environ["CUDA_DEVICE_ORDER"] = "PCI_BUS_ID"
os.environ["CUDA_VISIBLE_DEVICES"] = "7"
import deepxde as dde

# ========== DATA LOADING ==========
def get_data(path):
    print(f"[DATA] Loading data from {path}")
    with np.load(os.path.join(path, "train.npz")) as data:
            y_train = data["y_train"].astype(np.float32)            
            X_train = (
                data["X_train2"].astype(np.float32),
                data["X_train0"].astype(np.float32),
                data["X_train1"].astype(np.float32),
            )

    with np.load(os.path.join(path, "val.npz")) as data:
            x_val = (
                data["X_val2"].astype(np.float32),
                data["X_val0"].astype(np.float32),
                data["X_val1"].astype(np.float32),
            )
            y_val = data["y_val"].astype(np.float32)

    print(f"[DATA] X_train shapes: {X_train[2].shape}, {X_train[0].shape}, {X_train[1].shape}")
    print(f"[DATA] y_train shape: {y_train.shape}")
    print(f"[DATA] X_val shapes: {x_val[2].shape}, {x_val[0].shape}, {x_val[1].shape}")
    print(f"[DATA] y_val shape: {y_val.shape}")

    data = FullCartesianProd(X_train=X_train, y_train=y_train, X_test=x_val, y_test=y_val)
    
    y_test = np.load(os.path.join(REF_PATH, "yref_test.npy"))[:,:N_test] 
    x_test = np.load(os.path.join(REF_PATH, "xref_test.npy"))[:N_test] 
    
    if y_test.ndim == 4:
        y_test = y_test.reshape(10,1,-1, 100, 100)
    if x_test.ndim == 2:
        x_test = x_test.reshape(1,100,100)

    print(f"[DATA] y_ref shape: {y_test.shape}")
    print(f"[DATA] x_ref shape: {x_test.shape}")
    

    return data, y_test, x_test

# ========== MODEL SETUP ==========
def get_model_name(checkpoint_file):
    with open(checkpoint_file, 'r') as f:
        for line in f:
            if line.startswith('model_checkpoint_path:'):
                return line.split('"')[1]
    return None

def get_model_architecture(problem, config):
    m = 100*100
    dim_x = 3
    dim_loc = 2
    layer_size = config["layer_sizes"]
    num_layers = config["num_layers"]
    branch_net1 = [dim_loc] + [layer_size//2] * (num_layers//2) + [layer_size]# branch1 is smaller than branch2
    branch_net2 = [m] + [layer_size] * num_layers + [layer_size]
    trunk_net = [dim_x] + [layer_size] * num_layers
    dim_x = 3
    net = MIONetFullCartesianProd(
            branch_net1,
            branch_net2,
            trunk_net,
            config["activation"],
            config["initializer"]
        )
    return net

def get_model_config(path):
  config_path = os.path.join(path, "config.json")
  with open(config_path, "r") as f:
    config = json.load(f)
  return config

def safe_predict(
    model,
    x,
    batch_size_source=None,
    batch_size_speedwave=None,
    batch_size_locations=None,
):
    if batch_size_source is None:
        batch_size_source = len(x[0])
    if batch_size_speedwave is None:
        batch_size_speedwave = len(x[1])
    if batch_size_locations is None:
        batch_size_locations = len(x[2])
    if len(x) != 3:
        raise ValueError(
            "Expected inputs in (source locations, speedwaves, locations) order."
        )

    source_locs, vel_models, locations = x
    inputs = (source_locs, vel_models, locations)
    batch_sizes = (
        batch_size_source,
        batch_size_speedwave,
        batch_size_locations,
    )
    for name, array in zip(("source locations", "speedwaves", "locations"), inputs):
        if array.ndim != 2 or array.shape[0] == 0:
            raise ValueError(
                f"Each input must be a non-empty 2D array; "
                f"{name} has shape {array.shape}."
            )
    for name, batch_size in zip(
        ("source locations", "speedwaves", "locations"), batch_sizes
    ):
        if not isinstance(batch_size, (int, np.integer)) or batch_size < 1:
            raise ValueError(
                f"Batch size for {name} must be a positive integer; got {batch_size!r}."
            )

    n_sources, n_speedwaves, n_locations = (len(array) for array in inputs)
    output_shape = (n_sources, n_speedwaves, n_locations)
    y_pred = None

    print(
        "[RUN] Using manual batch sizes: "
        f"sources={batch_size_source}, speedwaves={batch_size_speedwave}, "
        f"locations={batch_size_locations}"
    )

    start_time = time.time()
    total_combinations = 0

    for i in range(0, n_sources, batch_size_source):
        source_batch = source_locs[i:i + batch_size_source]

        for j in range(0, n_speedwaves, batch_size_speedwave):
            speedwave_batch = vel_models[j:j + batch_size_speedwave]

            for k in range(0, n_locations, batch_size_locations):
                locations_batch = locations[k:k + batch_size_locations]
                batch_inputs = (source_batch, speedwave_batch, locations_batch)
                batch_pred = np.asarray(model.predict(batch_inputs))
                expected_shape = (
                    len(source_batch),
                    len(speedwave_batch),
                    len(locations_batch),
                )
                if batch_pred.shape != expected_shape:
                    raise ValueError(
                        f"Model returned shape {batch_pred.shape}; "
                        f"expected {expected_shape} for this batch."
                    )

                if y_pred is None:
                    y_pred = np.empty(output_shape, dtype=batch_pred.dtype)
                y_pred[
                    i:i + len(source_batch),
                    j:j + len(speedwave_batch),
                    k:k + len(locations_batch),
                ] = batch_pred

                total_combinations += int(np.prod(expected_shape))

    total_time = time.time() - start_time
    print(f"[RUN] Total: {total_combinations:,} combinations in {total_time:.2f} seconds")
    return y_pred, total_time

def prepare_input_data(xref, is_cartesian, shapes=(1000,100,100)):
    t_range, x_range, z_range = np.arange(shapes[0]), np.arange(shapes[1]), np.arange(shapes[2])
    tt, xx, zz = np.meshgrid(t_range, x_range, z_range, indexing='ij')
    locations = np.column_stack((tt.ravel(), xx.ravel(), zz.ravel()))

    #scaler_wave_loc = joblib.load(os.path.join(SCALER_DIR, "scaler_wave_loc.pkl")) ya no se usa
    scaler_speed = joblib.load(os.path.join(SCALER_DIR, "scaler_velmodel.pkl"))
    locations = locations.astype(np.float32)#/ np.max(locations, axis=0)
    vel_models = scaler_speed.transform(xref.reshape(-1, 1)).reshape(xref.shape[0],-1)
    
    total_points = locations.shape[0]
    if not is_cartesian:
        vel_models = np.tile(vel_models, (1, total_points)).T
    else:
      pass
    nz, nx = shapes[-2], shapes[-1]
    Ix0 = np.arange(0, nz, 10) + 5
    Iz0 = np.ones_like(Ix0)
    source_locs = np.column_stack((Ix0.reshape(-1, 1), Iz0.reshape(-1, 1)))
    print(f"[INPUT] Speedwave shape: {vel_models.shape}")
    print(f"[INPUT] Locations shape: {locations.shape}")
    print(f"[INPUT] Source locations shape: {source_locs.shape}")
    return (source_locs, vel_models, locations)

def prepare_output_data(y_ref, is_cartesian):
  if NORMALIZE_BY == "by_sample":
    y_max = np.max(y_ref, axis=(1, 2, 3))
    y_ref = y_ref / y_max[:, None, None, None]
  elif NORMALIZE_BY == "by_all":
    scaler_wavefield = joblib.load(os.path.join(SCALER_DIR, "scaler_wavefield.pkl"))
    y_ref = scaler_wavefield.transform(y_ref.reshape(-1,1)).reshape(y_ref.shape)
  print(f"[OUTPUT] y_ref shape: {y_ref.shape}")
  return y_ref
    
# ========== MAIN PIPELINE ==========

def main():
    problem = "prop"
    save_prediction = True
    model_dirs = glob.glob(os.path.join(MODEL_PATH, "*"))
    print(MODEL_PATH)
    print(model_dirs)  
    print(f"[INFO] Experiment: {EXPERIMENT}, Sampler: {SAMPLER}, Normalize by: {NORMALIZE_BY}")
    print(f"[INFO] Found {len(model_dirs)} model directories.")
    
    print("[INFO] Loading data...")
    data, y_test, x_test = get_data(DATA_PATH)       
    x_test = prepare_input_data(
        x_test, is_cartesian=True, shapes=y_test.shape[2:]
    )
    y_test = prepare_output_data(y_test, is_cartesian=True)
    
    for n, model_dir in enumerate(model_dirs[:]):
        PARAMETER = os.path.basename(model_dir)
        MODEL_P_PATH = os.path.join(MODEL_PATH, PARAMETER)
        RESULTS_P_PATH = os.path.join(RESULTS_PATH, PARAMETER)

        if not os.path.exists(RESULTS_P_PATH):
          respuesta = input(f"La ruta '{RESULTS_P_PATH}' no existe. ¿Deseas crearla? (s/n): ").strip().lower()
          
          if respuesta == "s":
              os.makedirs(RESULTS_P_PATH, exist_ok=True)
              print(f"Ruta creada: {RESULTS_P_PATH}")
          else:
              raise ValueError(f"[ERROR] Results path does not exist: {RESULTS_P_PATH}")

        # Clear TensorFlow session to reset the graph
        #tf.keras.backend.clear_session() #TODO: borrar esto si no se va usar mas tensorflow

        model_name = "model.ckpt-90000.pt" #TODO: Load best model #get_model_name(os.path.join(MODEL_P_PATH, "checkpoint"))
        print("="*100)
        print(f"[INFO] Problem type: {problem}")
        print(f"[INFO] Model checkpoint: {model_name}")
        print(f"[INFO] Paths:\n  Data: {DATA_PATH}\n  Model: {MODEL_P_PATH}\n  Results: {RESULTS_P_PATH}")

        print("[INFO] Building model architecture...")
        config = get_model_config(MODEL_P_PATH)
        print(f"[INFO] Model configuration: {config}")
        net = get_model_architecture(problem, config)
        model = dde.Model(data, net) #TODO: Como compilar el modelo sin tener que cargar data(?)
        model.compile(config["optimizer"], lr=config["lr"],loss="MSE", metrics=[mean_squared_error_outlier]) #TODO: mse o parametrizar
        model.restore(os.path.join(MODEL_P_PATH, model_name), verbose=1)

        print("="*100)
        print("[INFO] Running prediction...")
        
        y_pred, total_time = safe_predict(
            model, x_test, batch_size_locations=40_000
        )
        expected_prediction_shape = (
            y_test.shape[0],
            y_test.shape[1],
            int(np.prod(y_test.shape[2:])),
        )
        if y_pred.shape != expected_prediction_shape:
            raise ValueError(
                f"Prediction shape {y_pred.shape} does not match the target "
                f"axes; expected {expected_prediction_shape} before reshape."
            )
        y_pred = y_pred.reshape(y_test.shape)
        print("[INFO] Prediction done")
        print(f"[TIMING] Total prediction time: {total_time:.2f} seconds")
        if n != 0: #TODO: Quitar condicion
          quick_save("timing.txt",PARAMETER, total_time, path=RESULTS_PATH)
        print(f"[RESULT] y_pred shape: {y_pred.shape}")
        print(f"[RESULT] y_ref shape: {y_test.shape}")
        
        output_path = os.path.join(RESULTS_P_PATH, "ypred_test.npy") #
        
        if save_prediction: #and n != 0:  # Skip saving for the first run
            np.save(output_path, y_pred)
            print(f"Saved at {output_path}")

if __name__ == "__main__":
    main()
