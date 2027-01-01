# Required Python Packages
import time
import math
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import matplotlib.pyplot as plt

from torchdiffeq import odeint
from torchdiffeq import odeint2nd

device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

experiment_codes = ['UDP', 'DP', 'HH']

for experiment_code in experiment_codes:

    if experiment_code == 'UDP':
        ti = 0.0
        tf = 10000.0
        dt = 0.01  # sampling dt
        generation_dt = 0.001

        def Func(t):
            step = int(dt / generation_dt)  # 10
            data = torch.from_numpy(
                pd.read_csv('UDP_dataset.csv', dtype='float32')
                .iloc[::step]
                .reset_index(drop=True)
                .to_numpy()
            ).to(device)
            return data[:, 1:2], data[:, 2:3]

        # Exact First-Order ODE System: [theta_dot, omega_dot] = [omega, -sin(theta)]
        class ODE1Func(nn.Module):
            def forward(self, t, q_):
                theta, omega = q_[:, 0:1], q_[:, 1:2]
                return torch.cat((omega, -torch.sin(theta)), dim=1)

        # Exact Second-Order ODE: theta_ddot = -sin(theta)
        class ODE2Func(nn.Module):
            def forward(self, t, q, q_dot):
                theta = q
                return -torch.sin(theta)

    elif experiment_code == 'DP':
        ti = 0.0
        tf = 10000.0
        dt = 0.01  # sampling dt
        generation_dt = 0.001
        beta = 0.1  # Exact damping coefficient from GenerateDP.py

        def Func(t):
            step = int(dt / generation_dt)  # 10
            data = torch.from_numpy(
                pd.read_csv('DP_dataset.csv', dtype='float32')
                .iloc[::step]
                .reset_index(drop=True)
                .to_numpy()
            ).to(device)
            return data[:, 1:2], data[:, 2:3]

        # Exact First-Order ODE System: [theta_dot, omega_dot] = [omega, -sin(theta) - beta * omega]
        class ODE1Func(nn.Module):
            def forward(self, t, q_):
                theta, omega = q_[:, 0:1], q_[:, 1:2]
                return torch.cat((omega, -torch.sin(theta) - beta * omega), dim=1)

        # Exact Second-Order ODE: theta_ddot = -sin(theta) - beta * theta_dot
        class ODE2Func(nn.Module):
            def forward(self, t, q, q_dot):
                theta, omega = q, q_dot
                return -torch.sin(theta) - beta * omega

    elif experiment_code == 'HH':
        ti = 0.0
        tf = 10000.0
        dt = 0.01  # sampling dt
        generation_dt = 0.001
        lmbda = 1.0

        def Func(t):
            step = int(dt / generation_dt)  # 10
            data = torch.from_numpy(
                pd.read_csv('HH_dataset.csv', dtype='float32')
                .iloc[::step]
                .reset_index(drop=True)
                .to_numpy()
            ).to(device)
            return data[:, 1:3], data[:, 3:5]

        # Exact First-Order ODE System: [q0_dot, q1_dot, p0_dot, p1_dot]
        class ODE1Func(nn.Module):
            def forward(self, t, q_):
                q0, q1, p0, p1 = q_[:, 0:1], q_[:, 1:2], q_[:, 2:3], q_[:, 3:]
                a0 = -q0 - 2.0 * lmbda * q0 * q1
                a1 = -q1 - lmbda * (q0**2 - q1**2)
                return torch.cat((p0, p1, a0, a1), dim=1)

        # Exact Second-Order ODE: [q0_ddot, q1_ddot]
        class ODE2Func(nn.Module):
            def forward(self, t, q, q_dot):
                q0, q1 = q[:, 0:1], q[:, 1:]
                a0 = -q0 - 2.0 * lmbda * q0 * q1
                a1 = -q1 - lmbda * (q0**2 - q1**2)
                return torch.cat((a0, a1), dim=1)

    t = torch.arange(ti, tf + dt, dt, device=device)
    t_np = t.cpu().numpy()

    # Load Numerical Reference trajectory
    q, q_dot = Func(t)
    feature_size = q.shape[1]

    # Initial states
    q0 = q[0].unsqueeze(0)
    q1 = q[1].unsqueeze(0)
    q_dot0 = q_dot[0].unsqueeze(0)
    q_aug0 = torch.cat((q0, q_dot0), dim=1)  # augmented state [q(t0), v(t0)]

    model_list = []

    with torch.no_grad():
        print(f'\n================ {experiment_code} ================')

        print('Run Coupled 1st-Order Euler')
        start_time = time.time()
        q_hat_euler = odeint(ODE1Func(), q_aug0, t, method="euler")
        print('Latency (s): ', f'{time.time() - start_time:.4f}')
        q_hat = q_hat_euler[:, 0, 0:feature_size]
        loss = torch.sqrt(torch.mean((q_hat - q) ** 2))
        print('Loss (RMSE): ', loss.item())
        print('')
        model_list.append({
            'label': 'Coupled 1st-Order Euler',
            'array': q_hat.detach().cpu().numpy()
        })

        print('Run Coupled 1st-Order RK4')
        start_time = time.time()
        q_hat_rk4 = odeint(ODE1Func(), q_aug0, t, method="rk4")
        print('Latency (s): ', f'{time.time() - start_time:.4f}')
        q_hat = q_hat_rk4[:, 0, 0:feature_size]
        loss = torch.sqrt(torch.mean((q_hat - q) ** 2))
        print('Loss (RMSE): ', loss.item())
        print('')
        model_list.append({
            'label': 'Coupled 1st-Order RK4',
            'array': q_hat.detach().cpu().numpy()
        })

        print('Run Direct 2nd-Order Störmer-Verlet')
        start_time = time.time()
        q_hat_sv = odeint2nd(ODE2Func(), q0, q1, t, method="sv")
        print('Latency (s): ', f'{time.time() - start_time:.4f}')
        q_hat = q_hat_sv[:, 0, 0:feature_size]
        loss = torch.sqrt(torch.mean((q_hat - q) ** 2))
        print('Loss (RMSE): ', loss.item())
        print('')
        model_list.append({
            'label': 'Direct 2nd-Order Störmer–Verlet',
            'array': q_hat.detach().cpu().numpy()
        })

    q_np = q.cpu().numpy()

    # 3 rows (Euler, RK4, SV) x 2 columns (Trajectory | Residual Error)
    fig, axes = plt.subplots(
        len(model_list), 2,
        figsize=(14, 12),
        gridspec_kw={'wspace': 0.25, 'hspace': 0.35}
    )

    # First 1,000 points correspond to t in [0, 10] s at dt = 0.01
    num_points = 1000
    sl = slice(0, num_points)

    if feature_size == 1:
        for idx, item in enumerate(model_list):
            # Left column: Trajectory reconstruction
            axes[idx][0].plot(t_np[sl], q_np[sl], label='Numerical Reference', linestyle='-', c='k', alpha=0.6)
            axes[idx][0].plot(t_np[sl], item['array'][sl], label=item['label'], linestyle='--', c='b')
            axes[idx][0].set_xlabel('Time $t$ (s)')
            axes[idx][0].set_ylabel('Position $q(t)$')
            axes[idx][0].legend(loc='upper right', fontsize=8)
            axes[idx][0].ticklabel_format(useOffset=False, style='plain')

            # Right column: Residual errors
            axes[idx][1].plot(t_np[sl], (q_np - item['array'])[sl], label='Residual: ' + item['label'])
            axes[idx][1].axhline(0, color='red', linestyle='--', linewidth=0.8)
            axes[idx][1].set_xlabel('Time $t$ (s)')
            axes[idx][1].set_ylabel('Residual Error $q(t) - \\hat{q}(t)$')
            axes[idx][1].legend(loc='upper right', fontsize=8)
            axes[idx][1].ticklabel_format(useOffset=False, style='plain')

    elif feature_size == 2:
        for idx, item in enumerate(model_list):
            # Left column: Configuration-space trajectory (q1 vs q2)
            axes[idx][0].plot(q_np[sl, 0], q_np[sl, 1], label='Numerical Reference', linestyle='-', c='k', alpha=0.6)
            axes[idx][0].plot(item['array'][sl, 0], item['array'][sl, 1], label=item['label'], linestyle='--', c='b')
            axes[idx][0].set_xlabel('Coordinate $q_1(t)$')
            axes[idx][0].set_ylabel('Coordinate $q_2(t)$')
            axes[idx][0].legend(loc='upper right', fontsize=8)

            # Right column: Residual errors for q1 and q2
            axes[idx][1].plot(t_np[sl], (q_np[sl, 0] - item['array'][sl, 0]), label='$q_1$ Residual: ' + item['label'])
            axes[idx][1].plot(t_np[sl], (q_np[sl, 1] - item['array'][sl, 1]), label='$q_2$ Residual: ' + item['label'])
            axes[idx][1].axhline(0, color='red', linestyle='--', linewidth=0.8)
            axes[idx][1].set_xlabel('Time $t$ (s)')
            axes[idx][1].set_ylabel('Residual Error')
            axes[idx][1].legend(loc='upper right', fontsize=8)
            axes[idx][1].ticklabel_format(useOffset=False, style='plain')

    plt.savefig(experiment_code + "0.png", dpi=300, bbox_inches='tight')
    plt.close()