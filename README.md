<div align="center">
  <h1>NSODE-SV-Framework (NSODE-SV)</h1>
  <p>
    <strong>Direct Second-Order Integration in Neural Ordinary Differential Equations: A Störmer-Verlet Approach</strong>
  </p>
  <p>
    An extension of <strong>Neural Ordinary Differential Equations</strong> (Chen et al., 2018) that natively integrates second-order acceleration fields directly in position space using two consecutive initial position observations.
  </p>
</div>

<hr>

<h2>Overview</h2>
<p>
  Standard Neural ODE frameworks (and coupled first-order reductions like SONODE) convert second-order systems into <code>2d</code>-dimensional first-order systems, requiring separate velocity-state propagation and initial velocity inference or derivative preprocessing. <strong>NSODE-SV</strong> embeds a differentiable, position-based Störmer-Verlet solver (<code>SVSolver</code>) directly into the training loop—initializing from <code>(q<sub>t₀</sub>, q<sub>t₁</sub>)</code> and evaluating the acceleration network <code>f<sub>a</sub>(q<sub>t</sub>, v<sub>t</sub>, t; θ)</code> once per step (1 NFE/step).
</p>

<h2>Key Features</h2>
<ul>
  <li>
    <strong>Native Second-Order Dynamics:</strong> Directly parameterizes and learns acceleration fields without requiring coupled velocity-state propagation, auxiliary velocity encoders, or external derivative preprocessing.
  </li>
  <li>
    <strong>Position-Only Störmer-Verlet Solver (<code>SVSolver</code>):</strong> Implements a specialized differentiable Störmer-Verlet scheme initialized from two consecutive position observations (<code>q<sub>t₀</sub>, q<sub>t₁</sub></code>), reconstructing velocity internally via backward difference when needed.
  </li>
  <li>
    <strong>Custom <code>torchdiffeq</code> Integration:</strong> Built on a modified version of <code>torchdiffeq</code> (v0.2.5), exposing <code>odeint2nd(..., method="sv")</code> for direct second-order fixed-step integration.
  </li>
  <li>
    <strong>Computational Efficiency:</strong> Requires only 1 NFE/step and one fewer integration interval per window (14 vs. 15 in a 16-point window)
  </li>
  <li>
    <strong>Theoretical Characterization:</strong> Second-order accurate (<code>O(Δt²)</code>) for velocity-independent acceleration fields (<code>∂f<sub>a</sub>/∂v = 0</code>) and symplectic for potential fields (<code>f<sub>a</sub> = −∇<sub>q</sub>U</code>); first-order accurate (<code>O(Δt)</code>) and non-symplectic in general for velocity-dependent black-box parameterizations with backward-difference velocity reconstruction.
  </li>
</ul>

<h2>Usage</h2>
<p>
  You can invoke the custom Störmer-Verlet integrator directly through the extended <code>torchdiffeq</code> interface by passing the neural acceleration model, two consecutive initial position observations, and the evaluation time grid:
</p>

<pre><code>from torchdiffeq import odeint2nd

# model: neural acceleration field f_a(q, v, t; theta)
# test_q0, test_q1: consecutive initial position tensors
# test_t: uniform time grid tensor
pred_q = odeint2nd(model, test_q0, test_q1, test_t, method="sv")</code></pre>

<h2>Benchmarks</h2>
<p>The framework is evaluated in a unified black-box setting across six dynamical systems (three synthetic, three real-world) against <code>SONODE-Euler</code> and <code>SONODE-RK4</code> baselines:</p>

<table>
  <thead>
    <tr>
      <th>Category</th>
      <th>ID</th>
      <th>System</th>
      <th>Δt</th>
      <th>Train / Val / Test Size</th>
      <th>Source</th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <td>Synthetic</td>
      <td><code>UDP</code></td>
      <td>Undamped Pendulum</td>
      <td>0.01</td>
      <td>7,000 / 1,500 / 1,501</td>
      <td>Generated (DOP853)</td>
    </tr>
    <tr>
      <td>Synthetic</td>
      <td><code>DP</code></td>
      <td>Damped Pendulum (β = 0.1)</td>
      <td>0.01</td>
      <td>7,000 / 1,500 / 1,501</td>
      <td>Generated (DOP853)</td>
    </tr>
    <tr>
      <td>Synthetic</td>
      <td><code>HH</code></td>
      <td>Hénon-Heiles (λ = 1.0)</td>
      <td>0.01</td>
      <td>14,000 / 3,000 / 3,001</td>
      <td>Generated (DOP853)</td>
    </tr>
    <tr>
      <td>Real-World</td>
      <td><code>EMP</code></td>
      <td>Electro-Mechanical Positioning</td>
      <td>0.001</td>
      <td>19,872 / 4,969 / 24,841</td>
      <td><code>nonlinear_benchmarks</code></td>
    </tr>
    <tr>
      <td>Real-World</td>
      <td><code>SB</code></td>
      <td>Silverbox (Duffing Oscillator)</td>
      <td>0.0016384</td>
      <td>52,049 / 13,013 / 21,688</td>
      <td><code>nonlinear_benchmarks</code></td>
    </tr>
    <tr>
      <td>Real-World</td>
      <td><code>BB</code></td>
      <td>Ball-and-Beam</td>
      <td>0.1</td>
      <td>700 / 150 / 150</td>
      <td><a href="https://ftp.esat.kuleuven.be/pub/SISTA/data/mechanical/ballbeam.dat.gz">KU Leuven SISTA/DaISy</a></td>
    </tr>
  </tbody>
</table>

<h2>How to Run</h2>
<ol>
  <li>
    <strong>Generate Synthetic Datasets:</strong> Create the noise-free synthetic datasets (<code>UDP_dataset.csv</code>, <code>DP_dataset.csv</code>, and <code>HH_dataset.csv</code>) by using <code>GenerateUDP.py</code>, <code>GenerateDP.py</code>, and <code>GenerateHH.py</code>, respectively.
  </li>
  <li>
    <strong>Prepare Real-World Datasets:</strong> <code>EMP</code> and <code>SB</code> are loaded via the <code>nonlinear_benchmarks</code> Python package, and <code>BB</code> is available from the <a href="https://ftp.esat.kuleuven.be/pub/SISTA/data/mechanical/ballbeam.dat.gz">KU Leuven SISTA repository</a>.
  </li>
  <li>
    <strong>Run Experiments:</strong> Execute each of the six benchmark experiments (<code>UDP</code>, <code>DP</code>, <code>HH</code>, <code>EMP</code>, <code>SB</code>, <code>BB</code>) independently. Each configuration runs 5 independent seeds for up to 500 epochs with a window size of 16, AdamW optimizer (weight decay <code>1e-2</code>), and early stopping (patience = 30).
  </li>
</ol>

<h2>Environment</h2>
<p>Experiments in the paper were conducted with the following software stack:</p>
<ul>
  <li><strong>Python:</strong> 3.11.9</li>
  <li><strong>PyTorch:</strong> 2.5.0 (CUDA 12.4, cuDNN 9.1.0)</li>
  <li><strong>torchdiffeq:</strong> 0.2.5 (customized)</li>
  <li><strong>NumPy:</strong> 2.0.2  |  <strong>SciPy:</strong> 1.16.3  |  <strong>nonlinear_benchmarks:</strong> 1.0.1</li>
</ul>

<h2>Citation</h2>
<p>If you use this framework in your research, please cite the accompanying manuscript:</p>

<pre><code>@article{alharthi2026nsodesv,
  title   = {Direct Second-Order Integration in Neural Ordinary Differential Equations: A St{\"o}rmer-Verlet Approach},
  author  = {Al Harthi, Ali and Zidoum, Hamza and Aalabdulsalam, Abdulrahman and Karaa, Samir},
  journal = {IEEE Access},
  year    = {2026},
  note    = {DOI: 10.1109/ACCESS.2026.XXXXXXX}
}</code></pre>
