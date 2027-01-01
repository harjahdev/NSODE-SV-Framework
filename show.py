import io
import math
import os
import pickle
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch

import sys
import numpy.core.numeric

sys.modules["numpy._core"] = numpy.core
sys.modules["numpy._core.numeric"] = numpy.core.numeric

# ---------------- Configuration ----------------
results_dir = Path("results")
experiment_mode = "Training"  # 'Tuning', 'Training', 'Testing'
experiment_code = "SB"        # damped pendulum system
prefix = os.path.join(results_dir, f"{experiment_mode}_{experiment_code}")

# ---------------- Safe Pickle Loader ----------------
class CPUUnpickler(pickle.Unpickler):
    """Allows loading CUDA-saved PyTorch tensors (like test_q.pkl) on CPU-only machines."""
    def find_class(self, module, name):
        if module == "torch.storage" and name == "_load_from_bytes":
            return lambda b: torch.load(io.BytesIO(b), map_location="cpu", weights_only=False)
        return super().find_class(module, name)


def load_pkl(name, required=True):
    path = Path(f"{prefix}_{name}.pkl")
    if not path.exists():
        if required:
            raise FileNotFoundError(f"Required file not found: {path}")
        print(f"[Warning] Optional file not found, skipping: {path}")
        return None
    with open(path, "rb") as f:
        try:
            return pickle.load(f)
        except (RuntimeError, ModuleNotFoundError):
            f.seek(0)
            return CPUUnpickler(f).load()


# ---------------- Load Stored Results ----------------
train_loss = load_pkl("train_loss")
val_loss = load_pkl("val_loss")
optimal_epoch = load_pkl("optimal_epoch")
nfe_evolution = load_pkl("nfe_evolution")
iter_average_latency = load_pkl("iter_average_latency")
test_pred_q = load_pkl("test_pred_q")
test_loss = load_pkl("test_loss")
test_latency = load_pkl("test_latency")
test_q = load_pkl("test_q")
test_t_np = load_pkl("test_t_np")
test_nfe = load_pkl("test_nfe", required=False)  # Not dumped in original DP.py

# Convert test_q to NumPy safely whether it is a Tensor or ndarray
if isinstance(test_q, torch.Tensor):
    true_np = test_q.detach().cpu().numpy()
else:
    true_np = np.asarray(test_q)

feature_size = true_np.shape[1]

# Dynamically detect all neuron counts present in the saved dicts
neurons = sorted({nrn for m in train_loss for nrn in train_loss[m]})


def get_test_nfe(model_name, nrn, af, lr, rn):
    if test_nfe is None:
        return np.nan
    try:
        return test_nfe[model_name][nrn][af][lr][rn]
    except KeyError:
        return np.nan


# ---------------- 1. Training & Validation Summary Per Run ----------------
for nrn in neurons:
    model_list, nrn_list, af_list, lr_list, rn_list = [], [], [], [], []
    epoch_list, train_loss_list, val_loss_list, nfe_list, latency_list = [], [], [], [], []

    for model_name in train_loss:
        if nrn in train_loss[model_name]:
            for af in train_loss[model_name][nrn]:
                for lr in train_loss[model_name][nrn][af]:
                    for rn in train_loss[model_name][nrn][af][lr]:
                        model_list.append(model_name)
                        nrn_list.append(nrn)
                        af_list.append(af)
                        lr_list.append(lr)
                        rn_list.append(rn + 1)
                        opt_ep = optimal_epoch[model_name][nrn][af][lr][rn]
                        epoch_list.append(opt_ep)
                        train_loss_list.append(train_loss[model_name][nrn][af][lr][rn][opt_ep - 1])
                        val_loss_list.append(val_loss[model_name][nrn][af][lr][rn][opt_ep - 1])
                        nfe_list.append(nfe_evolution[model_name][nrn][af][lr][rn][opt_ep - 1])
                        latency_list.append(iter_average_latency[model_name][nrn][af][lr][rn])

    df = pd.DataFrame({
        "Model": model_list,
        "Neurons": nrn_list,
        "Activation Function": af_list,
        "Learning Rate": lr_list,
        "Run #": rn_list,
        "Optimal Epoch": epoch_list,
        "Optimal Train Loss": train_loss_list,
        "Optimal Val Loss": val_loss_list,
        "NFE": nfe_list,
        "Average Latency": latency_list,
    })
    print("########################################################")
    print(df)
    file_path = results_dir / f"{experiment_code}_train_{nrn:04d}_optimal.csv"
    df.to_csv(file_path)


# ---------------- 2. Training & Validation Summary Per LR ----------------
for nrn in neurons:
    model_list, nrn_list, af_list, lr_list = [], [], [], []
    epoch_list, train_loss_list, val_loss_list, nfe_list, latency_list = [], [], [], [], []

    for model_name in train_loss:
        if nrn in train_loss[model_name]:
            for af in train_loss[model_name][nrn]:
                for lr in train_loss[model_name][nrn][af]:
                    model_list.append(model_name)
                    nrn_list.append(nrn)
                    af_list.append(af)
                    lr_list.append(lr)

                    train_loss_temp, val_loss_temp, nfe_temp, epoch_temp, latency_temp = [], [], [], [], []
                    for rn in train_loss[model_name][nrn][af][lr]:
                        opt_ep = optimal_epoch[model_name][nrn][af][lr][rn]
                        train_loss_temp.append(train_loss[model_name][nrn][af][lr][rn][opt_ep - 1])
                        val_loss_temp.append(val_loss[model_name][nrn][af][lr][rn][opt_ep - 1])
                        nfe_temp.append(nfe_evolution[model_name][nrn][af][lr][rn][opt_ep - 1])
                        epoch_temp.append(opt_ep)
                        latency_temp.append(iter_average_latency[model_name][nrn][af][lr][rn])

                    train_loss_temp = np.array(train_loss_temp)
                    val_loss_temp = np.array(val_loss_temp)
                    nfe_temp = np.array(nfe_temp)
                    epoch_temp = np.array(epoch_temp)
                    latency_temp = np.array(latency_temp)

                    ddof = 1 if len(train_loss_temp) > 1 else 0
                    train_loss_list.append(f"{train_loss_temp.mean():.8f} +/- {train_loss_temp.std(ddof=ddof):.8f}")
                    val_loss_list.append(f"{val_loss_temp.mean():.8f} +/- {val_loss_temp.std(ddof=ddof):.8f}")
                    nfe_list.append(f"{nfe_temp.mean():.8f} +/- {nfe_temp.std(ddof=ddof):.8f}")
                    epoch_list.append(f"{epoch_temp.mean():.8f} +/- {epoch_temp.std(ddof=ddof):.8f}")
                    latency_list.append(f"{latency_temp.mean():.8f} +/- {latency_temp.std(ddof=ddof):.8f}")

    df = pd.DataFrame({
        "Model": model_list,
        "Neurons": nrn_list,
        "Activation Function": af_list,
        "Learning Rate": lr_list,
        "Average Optimal Epoch": epoch_list,
        "Average Train Loss": train_loss_list,
        "Average Val Loss": val_loss_list,
        "Average NFE": nfe_list,
        "Average Latency": latency_list,
    })
    print("########################################################")
    print(df)
    file_path = results_dir / f"{experiment_code}_train_{nrn:04d}_optimal_average.csv"
    df.to_csv(file_path)


# ---------------- 3. Testing Results Summary Per Run ----------------
for nrn in neurons:
    model_list, nrn_list, af_list, lr_list, rn_list = [], [], [], [], []
    loss_list, nfe_list, latency_list = [], [], []

    for model_name in test_loss:
        if nrn in test_loss[model_name]:
            for af in test_loss[model_name][nrn]:
                for lr in test_loss[model_name][nrn][af]:
                    for rn in test_loss[model_name][nrn][af][lr]:
                        model_list.append(model_name)
                        nrn_list.append(nrn)
                        af_list.append(af)
                        lr_list.append(lr)
                        rn_list.append(rn + 1)
                        loss_list.append(test_loss[model_name][nrn][af][lr][rn])
                        nfe_list.append(get_test_nfe(model_name, nrn, af, lr, rn))
                        latency_list.append(test_latency[model_name][nrn][af][lr][rn])

    df = pd.DataFrame({
        "Model": model_list,
        "Neurons": nrn_list,
        "Activation Function": af_list,
        "Learning Rate": lr_list,
        "Run #": rn_list,
        "Test Loss": loss_list,
        "Test NFE": nfe_list,
        "Test Latency": latency_list,
    })
    print("########################################################")
    print(df)
    file_path = results_dir / f"{experiment_code}_test_{nrn:04d}_optimal.csv"
    df.to_csv(file_path)


# ---------------- 4. Testing Results Summary Per LR ----------------
for nrn in neurons:
    model_list, nrn_list, af_list, lr_list = [], [], [], []
    loss_list, nfe_list, latency_list = [], [], []

    for model_name in test_loss:
        if nrn in test_loss[model_name]:
            for af in test_loss[model_name][nrn]:
                for lr in test_loss[model_name][nrn][af]:
                    model_list.append(model_name)
                    nrn_list.append(nrn)
                    af_list.append(af)
                    lr_list.append(lr)

                    loss_temp, nfe_temp, latency_temp = [], [], []
                    for rn in test_loss[model_name][nrn][af][lr]:
                        loss_temp.append(test_loss[model_name][nrn][af][lr][rn])
                        nfe_temp.append(get_test_nfe(model_name, nrn, af, lr, rn))
                        latency_temp.append(test_latency[model_name][nrn][af][lr][rn])

                    loss_temp = np.array(loss_temp)
                    nfe_temp = np.array(nfe_temp, dtype=float)
                    latency_temp = np.array(latency_temp)

                    ddof = 1 if len(loss_temp) > 1 else 0
                    loss_list.append(f"{loss_temp.mean():.8f} +/- {loss_temp.std(ddof=ddof):.8f}")
                    if np.isnan(nfe_temp).all():
                        nfe_list.append("N/A (test_nfe.pkl missing)")
                    else:
                        nfe_list.append(f"{nfe_temp.mean():.8f} +/- {nfe_temp.std(ddof=ddof):.8f}")
                    latency_list.append(f"{latency_temp.mean():.8f} +/- {latency_temp.std(ddof=ddof):.8f}")

    df = pd.DataFrame({
        "Model": model_list,
        "Neurons": nrn_list,
        "Activation Function": af_list,
        "Learning Rate": lr_list,
        "Average Test Loss": loss_list,
        "Average Test NFE": nfe_list,
        "Average Test Latency": latency_list,
    })
    print("########################################################")
    print(df)
    file_path = results_dir / f"{experiment_code}_test_{nrn:04d}_optimal_average.csv"
    df.to_csv(file_path)


# ---------------- 5. Plotting Section ----------------
model_color = {"SONODE_Euler": "m", "SONODE_RK4": "b", "SONODE_Dopri5": "g", "NSODE_SV": "r"}
model_linewidth = {"SONODE_Euler": 0.7, "SONODE_RK4": 1, "SONODE_Dopri5": 1.3, "NSODE_SV": 1.6}
model_alpha = {'SONODE_Euler':0.3, 'SONODE_RK4':0.5, 'SONODE_Dopri5':0.5, 'NSODE_SV':0.7}

if experiment_mode == "Training":
    active_models = list(test_pred_q.keys())
    n_models = len(active_models)

    model_to_col = {m: idx for idx, m in enumerate(active_models)}
    col_to_model = {idx: m for idx, m in enumerate(active_models)}

    row_meta = {
        0: {"name": "Trajectories", "ylabel": r"Position ($q$)", "xlabel": r"Time ($t$)"},
        1: {"name": "Residuals", "ylabel": r"Error ($q_{r} - \hat{q}$)", "xlabel": r"Time ($t$)"},
        2: {"name": "Convergence", "ylabel": "Loss", "xlabel": "#Epoch"},
        3: {"name": "NFEs", "ylabel": "NFEs", "xlabel": "#Epoch"},
    }

    for nrn in neurons:
        row_figs, row_axes = {}, {}

        for r_idx in range(4):
            fig, axes = plt.subplots(1, n_models, figsize=(15, 5), gridspec_kw={"wspace": 0.3})
            axes = np.atleast_1d(axes)
            row_figs[r_idx] = fig
            row_axes[r_idx] = axes

        for model_name in active_models:
            col = model_to_col[model_name]
            m_color = model_color.get(model_name, "b")
            m_alpha = model_alpha.get(model_name, 0.3)

            for af in test_pred_q[model_name][nrn]:
                for lr in test_pred_q[model_name][nrn][af]:
                    best_run, best_loss = float("nan"), float("inf")

                    for rn in test_pred_q[model_name][nrn][af][lr]:
                        opt_ep = optimal_epoch[model_name][nrn][af][lr][rn]
                        optimal_loss = val_loss[model_name][nrn][af][lr][rn][opt_ep - 1]
                        if math.isnan(best_run) or optimal_loss < best_loss:
                            best_run, best_loss = rn, optimal_loss

                    best_pred_q = test_pred_q[model_name][nrn][af][lr][best_run]
                    t_np = test_t_np
                    num_points = 1000

                    if feature_size == 1:
                        row_meta[0]["ylabel"] = r"Position ($q$)"
                        row_meta[0]["xlabel"] = r"Time ($t$)"

                        row_axes[0][col].plot(
                            t_np[:num_points], true_np[:num_points, 0],
                            label="Reference", linestyle="-", c="k", alpha=0.7
                        )
                        row_axes[0][col].plot(
                            t_np[:num_points], best_pred_q[:num_points, 0],
                            label=f"Best Pred ({model_name})", c=m_color
                        )

                        row_axes[1][col].plot(
                            t_np[:num_points], true_np[:num_points, 0] - best_pred_q[:num_points, 0],
                            label="Residual (Best Run)", c=m_color, alpha=m_alpha
                        )
                        row_axes[1][col].axhline(0, color="red", linestyle="--", linewidth=0.8)

                    elif feature_size == 2:
                        row_meta[0]["ylabel"] = r"Position ($q_2$)"
                        row_meta[0]["xlabel"] = r"Position ($q_1$)"

                        row_axes[0][col].plot(
                            true_np[:num_points, 0], true_np[:num_points, 1],
                            label="Reference", linestyle="-", c="k", alpha=0.7
                        )
                        row_axes[0][col].plot(
                            best_pred_q[:num_points, 0], best_pred_q[:num_points, 1],
                            label=f"Best Pred ({model_name})", c=m_color
                        )

                        row_axes[1][col].plot(
                            t_np[:num_points], true_np[:num_points, 0] - best_pred_q[:num_points, 0],
                            label="Residual q1 (Best Run)", c=m_color, alpha=m_alpha
                        )
                        row_axes[1][col].plot(
                            t_np[:num_points], true_np[:num_points, 1] - best_pred_q[:num_points, 1],
                            label="Residual q2 (Best Run)", c=m_color, alpha=m_alpha
                        )
                        row_axes[1][col].axhline(0, color="red", linestyle="--", linewidth=0.8)

                    # Row 2: Train & Validation Loss Evolution
                    opt_ep = optimal_epoch[model_name][nrn][af][lr][best_run]
                    epoch_idx = list(range(1, opt_ep + 1))
                    train_loss_vals = train_loss[model_name][nrn][af][lr][best_run][:opt_ep]
                    val_loss_vals = val_loss[model_name][nrn][af][lr][best_run][:opt_ep]
                    row_axes[2][col].plot(
                        epoch_idx, train_loss_vals, c=m_color, linestyle="-",
                        label=f"Train Loss ({train_loss_vals[-1]:,.2e})"
                    )
                    row_axes[2][col].plot(
                        epoch_idx, val_loss_vals, c=m_color, linestyle="--",
                        label=f"Val Loss ({val_loss_vals[-1]:,.2e})"
                    )

                    # Row 3: NFE
                    nfe_vals = nfe_evolution[model_name][nrn][af][lr][best_run][:opt_ep]
                    row_axes[3][col].plot(
                        nfe_vals, c=m_color, label=f"Final NFE ({nfe_vals[-1]:,.1f})"
                    )

        for r_idx in range(4):
            fig = row_figs[r_idx]
            axes = row_axes[r_idx]
            meta = row_meta[r_idx]

            for j in range(n_models):
                axes[j].set_title(col_to_model[j], fontsize=10, fontweight="bold")
                axes[j].set_ylabel(meta["ylabel"], fontsize=9)
                axes[j].set_xlabel(meta["xlabel"], fontsize=9)
                axes[j].grid(True, linestyle=":", alpha=0.6)

                handles, labels = axes[j].get_legend_handles_labels()
                if labels:
                    axes[j].legend(loc="upper right", fontsize=8)

            fig.subplots_adjust(top=0.88, bottom=0.15, left=0.08, right=0.95, wspace=0.25)
            file_path = results_dir / f"{experiment_code}_{nrn:04d}_test_{meta['name'].lower()}.png"
            fig.savefig(file_path, dpi=300, bbox_inches="tight")
            plt.close(fig)

print("Done! All CSVs and PNG plots have been recreated in:", results_dir.resolve())