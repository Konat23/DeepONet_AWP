import numpy as np
import sys
import os
import joblib
from joblib import Parallel, delayed

sys.path.append(os.path.dirname(os.path.dirname(os.path.dirname(__file__))))
from src.utils import ssim_4d, ssim_3d
from src.utils import timing
from src.constants import EXPERIMENT, DATA_NAME
EXPERIMENT = "V6_exp03_long_train" # Borrar
@timing
def compute_ssim_by_model(y_ref, ypred):
    ssim_values = Parallel(n_jobs=-1)(
        delayed(ssim_4d)(y_ref[:, i], ypred[:, i])
        for i in range(ypred.shape[1])
    )
    ssim_values = np.array(ssim_values)
    return np.array(ssim_values)

@timing
def compute_ssim_by_model_and_source(y_ref, ypred):
    ssim_values = Parallel(n_jobs=-1)(
        delayed(ssim_3d)(y_ref[i, j], ypred[i, j])
        for i in range(ypred.shape[0])
        for j in range(ypred.shape[1])
    )
    return np.array(ssim_values).reshape(ypred.shape[:2])

@timing
def this_load( args):
    return np.load(args)

def main():
    PARAMETER = "iter_12000"

    reference_folder = os.path.join( "data","processed",DATA_NAME,"ref")
    prediction_folder = os.path.join("output","experiments", EXPERIMENT, PARAMETER)
    results_folder = os.path.join("output","experiments", EXPERIMENT, PARAMETER, "results")

    #x_ref = this_load(os.path.join(reference_folder, "xref_test.npy"))
    print("[INFO] Loading y_ref.")
    y_ref = this_load(os.path.join(reference_folder, "yref_test.npy"))

    scaler_path = os.path.join( "data","processed",DATA_NAME,"train_val")
    scaler_wavefield = joblib.load(os.path.join(scaler_path, "scaler_wavefield.pkl"))

    print("[INFO] Loading y_pred.")
    y_pred = this_load(os.path.join(prediction_folder, "ypred_test.npy"))
    y_pred = scaler_wavefield.inverse_transform(y_pred.reshape(-1, 1)).reshape(y_pred.shape)
    print(f"[DATA] ypred.shape: {y_pred.shape}. y_ref.shape: {y_ref.shape}"), 
    print(f"[INFO] Reference folder: {reference_folder}")
    print(f"[INFO] Prediction folder: {prediction_folder}")

    mse_by_model = np.mean((y_ref - y_pred)**2, axis=(0,2,3,4))
    print(f"[INFO] MSE by model: {mse_by_model.shape}")

    mse_by_source = np.mean((y_ref - y_pred)**2, axis=(1,2,3,4))
    print(f"[INFO] MSE by source: {mse_by_source.shape}")

    mae_by_model = np.mean(np.abs(y_ref - y_pred), axis=(0,2,3,4))
    print(f"[INFO] MAE by model: {mae_by_model.shape}")

    mae_by_source = np.mean(np.abs(y_ref - y_pred), axis=(1,2,3,4))
    print(f"[INFO] MAE by source: {mae_by_source.shape}")

    mae_by_model_and_source = np.mean(np.abs(y_ref - y_pred), axis=(2,3,4))
    print(f"[INFO] MAE by model and source: {mae_by_model_and_source.shape}")

    max_error_by_model = np.max(np.abs(y_ref - y_pred), axis=(0,2,3,4))
    print(f"[INFO] Max error by model: {max_error_by_model.shape}")

    max_error_by_source = np.max(np.abs(y_ref - y_pred), axis=(1,2,3,4))
    print(f"[INFO] Max error by source: {max_error_by_source.shape}")

    ssim_by_model = compute_ssim_by_model(y_ref, y_pred)
    print(f"[INFO] SSIM by model: {ssim_by_model.shape}")

    ssim_by_model_and_source = compute_ssim_by_model_and_source(y_ref, y_pred)
    print(f"[INFO] SSIM by model and source: {ssim_by_model_and_source.shape}")

    print(f"[INFO] Saving results to {results_folder}")
    os.makedirs(results_folder, exist_ok=True)
    np.savez(os.path.join(results_folder, "results.npz"), 
            mse_by_model=mse_by_model, 
            mse_by_source=mse_by_source, 
            mae_by_model_and_source=mae_by_model_and_source,
            mae_by_model=mae_by_model,
            mae_by_source=mae_by_source, 
            max_error_by_model=max_error_by_model, 
            max_error_by_source=max_error_by_source,
            ssim_by_model=ssim_by_model,
            ssim_by_model_and_source=ssim_by_model_and_source,
            )
    print("[INFO] Results saved successfully.")

if __name__ == "__main__":
    main()