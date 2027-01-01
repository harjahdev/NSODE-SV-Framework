import numpy as np
import pandas as pd
from scipy.integrate import solve_ivp


def henon_heiles(t, state, lmbda=1.0):
    x, y, px, py = state
    dxdt = px
    dydt = py
    dpxdt = -x - 2 * lmbda * x * y
    dpydt = -y - lmbda * (x**2 - y**2)
    return [dxdt, dydt, dpxdt, dpydt]


# Simulation settings
initial_state = [0.1, -0.1, 0.2, 0.1]
ti = 0.0
tf = 10000.0
dt = 0.001
t_span = (ti, tf)
t_eval = np.arange(ti, tf + dt, dt)

# Solve system ODEs
solution = solve_ivp(
    henon_heiles, t_span, initial_state, t_eval=t_eval, method="DOP853", rtol=1e-12, atol=1e-12
)

# Save dataset with columns ['t', 'x', 'y', 'px', 'py'] to HH_datatset_1.csv
df_gen = pd.DataFrame(solution.y.T, columns=["x", "y", "px", "py"])
df_gen.insert(0, "t", t_eval)
df_gen.to_csv("HH_dataset.csv", index=False)

print(f"Dataset successfully generated ({len(df_gen)} rows) and saved to HH_datatset_1.csv")