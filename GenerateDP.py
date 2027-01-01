import numpy as np
import pandas as pd
from scipy.integrate import solve_ivp
import sys


def undamped_pendulum(t, state):
    theta, omega = state    
    beta = 0.1 # Damping coefficient
    return [omega, -np.sin(theta) - beta * omega]

# Simulation settings
initial_state = [np.deg2rad(45.0), 0.0]
ti = 0.0
tf = 10000.0
dt = 0.001
t_span = (ti, tf)
t_eval = np.arange(ti, tf + dt, dt)

num_points = int(round((tf - ti) / dt)) + 1
t_eval = np.linspace(ti, tf, num_points)

# Solve system ODEs
solution = solve_ivp(
    undamped_pendulum, t_span, initial_state, t_eval=t_eval, method="DOP853", rtol=1e-12, atol=1e-12
)

# Save dataset with columns ['t', 'theta', 'omega'] to DP_datatset_1.csv
df_gen = pd.DataFrame(solution.y.T, columns=["theta", "omega"])
df_gen.insert(0, "t", t_eval)
df_gen.to_csv("DP_dataset.csv", index=False)

print(f"Dataset successfully generated ({len(df_gen)} rows) and saved to DP_dataset_1.csv")