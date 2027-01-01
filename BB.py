# Required Python Packages
import time
import numpy as np
import sys
import math
import pickle
import os
from pathlib import Path

from sklearn.preprocessing import MinMaxScaler

from scipy.signal import savgol_filter

import torch
import torch.nn as nn
import torch.optim as optim

import matplotlib.pyplot as plt
import pandas as pd

from torchdiffeq import odeint 
from torchdiffeq import odeint2nd

import nonlinear_benchmarks

device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

torch.set_printoptions(precision=16)

learning_rates = [1e-1, 1e-2, 1e-3, 1e-4, 1e-5]   
activation_functions = {'Tanh': nn.Tanh()}
neurons = [64] 
experiment_mode = 'Training' #'Tuning', 'Training', 'Testing'
experiment_code = 'BB' # ball and beam system
# ODE Func (LaTeX):  $$\left( \frac{J_b}{R^2} + m \right) \ddot{r}(t) + m g \sin(\alpha(t)) - m r(t) \dot{\alpha}(t)^2 = 0$$
# Simplified: $$\ddot{r}(t) = \frac{5}{7} \left( r(t) \dot{\alpha}(t)^2 - g \sin(\alpha(t)) \right)$$ (Considered)
# Linearized ($\dot{\alpha}^2 \approx 0$): $$\ddot{r}(t) = -\frac{5}{7}g \, \alpha(t)$$

results_dir = Path("results")
results_dir.mkdir(parents=True, exist_ok=True)

#add noise method
def add_noise(y, noise_level=0.05):

    data_range = y.max() - y.min()

    sigma = data_range * noise_level

    noise = torch.randn_like(y) * sigma
    
    return y + noise

def get_batch():
    assert train_q.shape[0] == train_t.shape[0], "q points do not equal t timesteps"
    s = torch.randint(0, train_set_size - window_size, (batch_size,), device=device)
    t_offset = s * train_dt # (B)
    batch_q0 = train_q[s]  # (B, D)
    batch_q1 = train_q[s + 1]  # (B, D)
    batch_v0 = train_v[s] # (B, D)
    #batch_v1 = v[s + 1] # (B, D)
    batch_t = train_t[:window_size]  # (T)
    batch_q = torch.stack([train_q[s + i] for i in range(window_size)], dim=0)  # (T, B, D)
    return batch_q0, batch_v0, batch_q1, batch_t, t_offset, batch_q

def countParameters(model):
    return sum(p.numel() for p in model.parameters() if p.requires_grad)  

class EarlyStopping:
    def __init__(self, patience=20, min_delta=0):
        self.patience = patience
        self.min_delta = min_delta # Minimum change to qualify as an improvement
        self.counter = 0
        self.best_loss = None
        self.early_stop = False

    def __call__(self, val_loss):
        if self.best_loss is None:
            self.best_loss = val_loss
        elif val_loss > self.best_loss - self.min_delta:
            self.counter += 1
            if self.counter >= self.patience:
                self.early_stop = True
        else:
            self.best_loss = val_loss
            self.counter = 0

class Interpolator:

    def __init__(self, data: torch.Tensor, dt: float):
        assert data.ndim == 2, f"data must be a 2D tensor of shape (T, D), but got shape {data.shape}"
        self.data = data
        self.dt = float(dt)
        self.max_idx = len(data) - 1

    def __call__(self, t):     

        assert t.ndim == 1, f"t must be a 1D tensor, but got shape {t.shape}"

        # t index in decimal 
        t_idx = t / self.dt
        
        # t index floor
        t_idx_f = torch.clamp(torch.floor(t_idx).long(), 0, self.max_idx - 1)

        # Calculate linear interpolation parameter
        weight = (t_idx - t_idx_f).unsqueeze(1)
        interpolated = torch.lerp(self.data[t_idx_f], self.data[t_idx_f + 1], weight)
        
        # Apply boundary clamping
        mask_low = (t_idx < 0).unsqueeze(1)
        mask_high = (t_idx > self.max_idx).unsqueeze(1)

        return torch.where(mask_low, self.data[0], torch.where(mask_high, self.data[self.max_idx], interpolated))
        
class init_vel(nn.Module):
    
    def __init__(self, dim):
        super(init_vel, self).__init__()
        self.fc = nn.Linear(dim, dim)
        
    def forward(self, x0):
        out = self.fc(x0)
        return torch.cat((x0, out))

batch_size = 2
window_size = 16

ODE1FuncNRN = [64]
ODE1FuncAF = {'Tanh': nn.Tanh()}
ODE1FuncLR = [1e-3]      

ODE2FuncNRN = [64]
ODE2FuncAF = {'Tanh': nn.Tanh()} 
ODE2FuncLR = [1e-3]

# model_names
model_names = []

# Load/ Generate Data
# Dataset Source: https://ftp.esat.kuleuven.be/pub/SISTA/data/mechanical/ballbeam.dat.gz
data = pd.read_csv("BB.dat", sep=r"\s+", header=None).to_numpy()
data_size = len(data)

# Time
ti = 0.0
dt = 0.1 # sampling dt
tf = dt * (data_size - 1)
t = torch.round(torch.arange(ti, tf + dt, dt, dtype=torch.float32), decimals=1) # dt is 1 decimal places

# Split timesteps (70% train, 15% val, 15% test)
train_end = int(0.7 * data_size)
val_end = int(0.85 * data_size)

# Train Set
train_u = data[:train_end, 0:1] # u = the beam angle (theta)
train_q = data[:train_end, 1:2] # q = position
train_dt = dt
train_t = t[:train_end].to(device)
train_v = savgol_filter(train_q.squeeze(), window_length=11, polyorder=3, deriv=1, delta=train_dt)
train_u = torch.tensor(train_u, dtype=torch.float32).to(device)
train_q = torch.tensor(train_q, dtype=torch.float32).to(device)
train_v = torch.tensor(train_v, dtype=torch.float32).unsqueeze(-1).to(device)

# Validation Set
val_u = data[train_end:val_end, 0:1] # u = theta
val_q = data[train_end:val_end, 1:2] # q = position
val_dt = dt
val_t = t[train_end:val_end].to(device)
val_v = savgol_filter(val_q.squeeze(), window_length=11, polyorder=3, deriv=1, delta=val_dt)
val_u = torch.tensor(val_u, dtype=torch.float32).to(device)
val_q = torch.tensor(val_q, dtype=torch.float32).to(device)
val_v = torch.tensor(val_v, dtype=torch.float32).unsqueeze(-1).to(device)

# Test Set
test_u = data[val_end:, 0:1] # u = theta
test_q = data[val_end:, 1:2] # q = position
test_dt = dt
test_t = t[val_end:].to(device)
test_v = savgol_filter(test_q.squeeze(), window_length=11, polyorder=3, deriv=1, delta=test_dt)
test_u = torch.tensor(test_u, dtype=torch.float32).to(device)
test_q = torch.tensor(test_q, dtype=torch.float32).to(device)
test_v = torch.tensor(test_v, dtype=torch.float32).unsqueeze(-1).to(device)

# Set Sizes
train_set_size = train_q.shape[0]
val_set_size = val_q.shape[0]
test_set_size = test_q.shape[0]

# Feature Size
feature_size = train_q.shape[1]

# Number of Iterations
n_iter = math.ceil(train_set_size / (batch_size * window_size))

# Initial States - train set
train_q0 = train_q[0].unsqueeze(0)
train_q1 = train_q[1].unsqueeze(0)
train_v0 = train_v[0].unsqueeze(0)
train_q_aug0 = torch.cat((train_q0, train_v0), dim=1) # augmented state

# Initial States - validation set
val_q0 = val_q[0].unsqueeze(0)
val_q1 = val_q[1].unsqueeze(0)
val_v0 = val_v[0].unsqueeze(0)
val_q_aug0 = torch.cat((val_q0, val_v0), dim=1) # augmented state

# Initial States - test set
test_q0 = test_q[0].unsqueeze(0)
test_q1 = test_q[1].unsqueeze(0)
test_v0 = test_v[0].unsqueeze(0)
test_q_aug0 = torch.cat((test_q0, test_v0), dim=1) # augmented state

# Experiment Setup
if experiment_mode == 'Tuning':

    # Interpolation 
    u_interp = Interpolator(train_u, train_dt) 

    n_run = 1
    n_epoch = 50   

    model_names.append('SONODE_Euler')
    model_names.append('SONODE_RK4') 
    model_names.append('NSODE_SV')

    early_stop_patience = 20  # Stop training if no improvement for 20 epochs

    min_delta_loss = 0

elif experiment_mode == 'Training':

    # Interpolation 
    u_interp = Interpolator(train_u, train_dt) 
     
    n_run = 5
    n_epoch = 500
    
    model_names.append('SONODE_Euler')
    model_names.append('SONODE_RK4') 
    model_names.append('NSODE_SV')
    
    #Adding Noise
    #train_q = add_noise(train_q, noise_level=0.01)

    early_stop_patience = 30  # Stop training if no improvement for 20 epochs

    min_delta_loss = 0

elif experiment_mode == 'Testing':

    # Interpolation 
    u_interp = Interpolator(test_u, test_dt)  
    
    model_names.append('SONODE_Euler')
    model_names.append('SONODE_RK') 
    model_names.append('NSODE_SV')

'''
print('--------------------------------------')
print(train_t.shape)
print(train_t[0])
print(train_t[-1])
print(train_u.shape)
print(train_q.shape)
print(train_v.shape)
print(train_q0.shape)
print(train_q1.shape)
print(train_v0.shape)
print(train_q_aug0.shape)
print('--------------------------------------')
print(test_t.shape)
print(test_t[0])
print(test_t[-1])
print(test_u.shape)
print(test_q.shape)
print(test_v.shape)
print(test_q0.shape)
print(test_q1.shape)
print(test_v0.shape)
print(test_q_aug0.shape)
sys.exit()
''' 

class ODE1Func(nn.Module):
    def __init__(self, nrn=64, af='Tanh'):
        super(ODE1Func, self).__init__()

        self.nfe = 0
        
        self.net = nn.Sequential(
            nn.Linear(feature_size * 2 + 1, nrn),      
            activation_functions[af],
            nn.Linear(nrn, feature_size),
        )

        self.t_offset = torch.tensor([0.0], device=device)

        for m in self.net.modules():
            if isinstance(m, nn.Linear):
                nn.init.normal_(m.weight, mean=0, std=0.01)
                nn.init.constant_(m.bias, val=0)

    def set_offset(self, offset):
        self.t_offset = offset

    def reset_nfe(self, nfe=0):
        self.nfe = nfe

    def forward(self, t, q_aug):
            
        self.nfe += 1

        # Extract q and v 
        q = q_aug[:, :feature_size] 
        v = q_aug[:, feature_size:]

        # Get abolute time              
        abs_times = self.t_offset + t
        
        # Get external force 'u'
        u_t = u_interp(abs_times)
        
        # Coupled state                           
        q_coup = torch.cat((q, v, u_t), dim=1) 
        
        # Predict acceleration
        a = self.net(q_coup)
        
        # Return [velocity, acceleration]
        return torch.cat((v, a), dim=1)            

class ODE2Func(nn.Module):
    def __init__(self, nrn=64, af='Tanh'):
        super(ODE2Func, self).__init__()
        self.dim = feature_size
        self.nfe = 0
        self.net = nn.Sequential(
            nn.Linear(feature_size * 2 + 1, nrn),   
            activation_functions[af],
            nn.Linear(nrn, feature_size),
        )
        self.t_offset = torch.tensor([0.0], device=device)
        
        for m in self.net.modules():
            if isinstance(m, nn.Linear):
                nn.init.normal_(m.weight, mean=0, std=0.01)
                nn.init.constant_(m.bias, val=0)

    def set_offset(self, offset):
        self.t_offset = offset

    def reset_nfe(self, nfe=0):
        self.nfe = nfe

    def forward(self, t, q, v):   
    
        self.nfe += 1

        # Get abolute time                
        abs_times = self.t_offset + t
        
        # Get external force 'u'
        u_t = u_interp(abs_times)
        
        # Coupled state                           
        q_coup = torch.cat((q, v, u_t), dim=1) 
        
        # Predict acceleration
        a = self.net(q_coup)

        # Return acceleration
        return a     


if __name__ == '__main__':   

    iter_average_latency = {}

    nfe_evolution = {}  

    train_loss = {} 

    val_loss = {}

    optimal_epoch = {}

    test_pred_q = {}
                                                                                                                    
    test_loss = {} 

    test_nfe = {} 

    test_latency = {}
    
    zero_offset = torch.tensor([0.0], device=device)
    
    for model_name in model_names: 

        iter_average_latency[model_name] = {}

        nfe_evolution[model_name] = {}  

        train_loss[model_name] = {} 

        val_loss[model_name] = {}

        optimal_epoch[model_name] = {}

        test_pred_q[model_name] = {}
                                                                                                                
        test_loss[model_name] = {} 

        test_nfe[model_name] = {} 

        test_latency[model_name] = {}

        print('********************************************************************************************************')
        print(f"Training: Model: {model_name} | Experiment: {n_run} independent runs, Dataset: {train_set_size} samples")      

        if model_name == 'SONODE_Euler':  
        
            if experiment_mode == 'Training': 
                neurons = ODE1FuncNRN
                learning_rates = ODE1FuncLR
                activation_functions = ODE1FuncAF

            if experiment_mode == 'Tuning' or experiment_mode == 'Training':

                for nrn in neurons:

                    iter_average_latency[model_name][nrn] = {}
                    nfe_evolution[model_name][nrn] = {}  
                    train_loss[model_name][nrn] = {} 
                    val_loss[model_name][nrn] = {}
                    optimal_epoch[model_name][nrn] = {}
                    test_pred_q[model_name][nrn] = {}
                    test_loss[model_name][nrn] = {} 
                    test_nfe[model_name][nrn] = {}
                    test_latency[model_name][nrn] = {}

                    for af in activation_functions:   

                        iter_average_latency[model_name][nrn][af] = {}
                        nfe_evolution[model_name][nrn][af] = {}  
                        train_loss[model_name][nrn][af] = {} 
                        val_loss[model_name][nrn][af] = {}
                        optimal_epoch[model_name][nrn][af] = {}
                        test_pred_q[model_name][nrn][af] = {}
                        test_loss[model_name][nrn][af] = {} 
                        test_nfe[model_name][nrn][af] = {}
                        test_latency[model_name][nrn][af] = {}

                        for lr in learning_rates:    

                            iter_average_latency[model_name][nrn][af][lr] = {}
                            nfe_evolution[model_name][nrn][af][lr] = {}  
                            train_loss[model_name][nrn][af][lr] = {} 
                            val_loss[model_name][nrn][af][lr] = {}
                            optimal_epoch[model_name][nrn][af][lr] = {}
                            test_pred_q[model_name][nrn][af][lr] = {}
                            test_loss[model_name][nrn][af][lr] = {}
                            test_nfe[model_name][nrn][af][lr] = {}
                            test_latency[model_name][nrn][af][lr] = {}

                            lr_min_loss = 1e+21  

                            for rn in range(n_run):  

                                if torch.cuda.is_available():
                                    torch.cuda.empty_cache()

                                min_loss = 1e+20  
                                min_loss_counter = 0                          

                                model = ODE1Func(nrn, af).to(device)                                                

                                iter_average_latency[model_name][nrn][af][lr][rn] = {}
                                nfe_evolution[model_name][nrn][af][lr][rn] = np.array([])   
                                train_loss[model_name][nrn][af][lr][rn] = np.array([])  
                                val_loss[model_name][nrn][af][lr][rn] = np.array([])
                                optimal_epoch[model_name][nrn][af][lr][rn] = None 
                                test_pred_q[model_name][nrn][af][lr][rn] = None
                                test_loss[model_name][nrn][af][lr][rn] = None 
                                test_nfe[model_name][nrn][af][lr][rn] = None 
                                test_latency[model_name][nrn][af][lr][rn] = None 

                                average_latency_list = []   
                                nfe_evolution_list = []
                                train_loss_list = []
                                val_loss_list = []                                    
                                
                                optimizer = optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-2, betas=(0.95, 0.9999), eps=1e-8)    

                                model.reset_nfe() 
                                
                                for epoch in range(1, n_epoch + 1):

                                    iter_train_loss_list = []  
                                    
                                    u_interp = Interpolator(train_u, train_dt)

                                    for itr in range(1, n_iter + 1):

                                        optimizer.zero_grad()

                                        batch_q0, batch_v0, batch_q1, batch_t, t_offset, batch_q = get_batch()
                                        batch_q0, batch_v0, batch_q1, batch_t, t_offset, batch_q = batch_q0.to(device), batch_v0.to(device), batch_q1.to(device), batch_t.to(device), t_offset.to(device), batch_q.to(device) 

                                        model.set_offset(t_offset)
                                        batch_q_aug0 = torch.cat([batch_q0, batch_v0], dim=1)                               
                                        
                                        start_time = time.time()
                                        pred_q_aug = odeint(model, batch_q_aug0, batch_t, method="euler") 
                                        pred_q = pred_q_aug[:, :, :feature_size]  
                                        loss = torch.mean((pred_q[1:] - batch_q[1:]) ** 2) 
                                        loss.backward()  
                                        #nn.utils.clip_grad_norm_(model.parameters(), 1)     
                                        optimizer.step()  
                                        c_latency = time.time() - start_time
                                        
                                        c_train_loss = loss.item()
                                        average_latency_list.append(c_latency)
                                        iter_train_loss_list.append(c_train_loss)
                                        
                                        print('Training: Exp {} | Mdl {} | Nrn {} | Fnc {} | lr {:.0e} | rn {:01d} | Epc {:02d} | Itr {:02d} | Bch {:02d} | Wnd {:02d} | Bch Loss {:.6f}'.format(experiment_code, model_name, nrn, af, lr, rn + 1, epoch, itr, batch_size, window_size, c_train_loss))
                                    
                                    min_loss_counter += 1   
                                    train_nfe = model.nfe 
                                    nfe_evolution_list.append(train_nfe)  

                                    # Evaluation 
                                    model.eval()
                                    u_interp = Interpolator(val_u, val_dt)
                                    model.set_offset(zero_offset)
                                    with torch.no_grad():
                                        
                                        c_train_loss = np.array(iter_train_loss_list).mean() 
                                        train_loss_list.append(c_train_loss)
                                        model.reset_nfe()

                                        val_pred_q_aug = odeint(model, val_q_aug0, val_t, method="euler")
                                        val_pred_q = val_pred_q_aug[:, 0, :feature_size]
                                        c_val_loss = torch.mean((val_pred_q[1:] - val_q[1:]) ** 2).item()
                                        val_loss_list.append(c_val_loss)
                                        model.reset_nfe(train_nfe)

                                        print('Training: Exp {} | Mdl {} | Nrn {} | Fnc {} | lr {:.0e} | rn {:01d} | Epc {:02d} | Train Loss {:.6f} | Val Loss {:.6f}'.format(experiment_code, model_name, nrn, af, lr, rn + 1, epoch, c_train_loss, c_val_loss)) 
                                        
                                        if c_val_loss < min_loss - min_delta_loss:
                                            min_loss_counter = 0
                                            min_loss = c_val_loss
                                            optimal_epoch[model_name][nrn][af][lr][rn] = epoch

                                            checkpoint = {                                                   
                                                'model_state_dict': model.state_dict(), 
                                                'optimizer_state_dict': optimizer.state_dict(), 
                                            }   
                                            torch.save(checkpoint, "tmp_cp.pth")

                                            if experiment_mode == 'Training' and min_loss < lr_min_loss:  
                                                lr_min_loss = min_loss
                                                checkpoint = {                                                   
                                                    'model_state_dict': model.state_dict(), 
                                                    'optimizer_state_dict': optimizer.state_dict(), 
                                                } 
                                                file_path = results_dir / f"{experiment_code}_{model_name}_cp_lr.pth"
                                                torch.save(checkpoint, file_path)
                                    model.train()
                                                
                                    if min_loss_counter >= early_stop_patience: 
                                        break
                
                                iter_average_latency[model_name][nrn][af][lr][rn] = np.array(average_latency_list).mean()
                                nfe_evolution[model_name][nrn][af][lr][rn] = np.array(nfe_evolution_list)
                                train_loss[model_name][nrn][af][lr][rn] = np.array(train_loss_list)
                                val_loss[model_name][nrn][af][lr][rn] = np.array(val_loss_list)

                                print('********************************************************************************************************')
                                print(f"Testing: Model: {model_name} | Experiment: Dataset: {test_set_size} samples") 
                                     
                                checkpoint = torch.load("tmp_cp.pth", weights_only=False)
                                model = ODE1Func(nrn, af).to(device)
                                model.load_state_dict(checkpoint['model_state_dict'])
                                model.eval()
                                u_interp = Interpolator(test_u, test_dt)
                                model.set_offset(zero_offset)
                                
                                with torch.no_grad():
                                    start_time = time.time()
                                    model.reset_nfe()
                                    pred_q_aug = odeint(model, test_q_aug0, test_t, method="euler")  
                                    c_latency = time.time() - start_time
                                    pred_q = pred_q_aug[:, 0, :feature_size]  
                                    loss = torch.mean((pred_q[1:] - test_q[1:]) ** 2)
                                    c_test_loss = loss.item()

                                    test_pred_q[model_name][nrn][af][lr][rn] = pred_q.detach().cpu().numpy()
                                    test_loss[model_name][nrn][af][lr][rn] = c_test_loss
                                    test_nfe[model_name][nrn][af][lr][rn] = model.nfe
                                    test_latency[model_name][nrn][af][lr][rn] = c_latency

                                    print('Testing: Exp {} | Mdl {} | Nrn {} | Fnc {} | lr {:.0e} | rn {:01d} | Test Loss {:.6f}'.format(experiment_code, model_name, nrn, af, lr, rn + 1, c_test_loss)) 


        elif model_name == 'SONODE_RK4':  
                
            if experiment_mode == 'Training': 
                neurons = ODE1FuncNRN
                learning_rates = ODE1FuncLR
                activation_functions = ODE1FuncAF

            if experiment_mode == 'Tuning' or experiment_mode == 'Training':

                for nrn in neurons:

                    iter_average_latency[model_name][nrn] = {}
                    nfe_evolution[model_name][nrn] = {}  
                    train_loss[model_name][nrn] = {} 
                    val_loss[model_name][nrn] = {}
                    optimal_epoch[model_name][nrn] = {}
                    test_pred_q[model_name][nrn] = {}
                    test_loss[model_name][nrn] = {} 
                    test_nfe[model_name][nrn] = {}
                    test_latency[model_name][nrn] = {}

                    for af in activation_functions:   

                        iter_average_latency[model_name][nrn][af] = {}
                        nfe_evolution[model_name][nrn][af] = {}  
                        train_loss[model_name][nrn][af] = {} 
                        val_loss[model_name][nrn][af] = {}
                        optimal_epoch[model_name][nrn][af] = {}
                        test_pred_q[model_name][nrn][af] = {}
                        test_loss[model_name][nrn][af] = {} 
                        test_nfe[model_name][nrn][af] = {}
                        test_latency[model_name][nrn][af] = {}

                        for lr in learning_rates:    

                            iter_average_latency[model_name][nrn][af][lr] = {}
                            nfe_evolution[model_name][nrn][af][lr] = {}  
                            train_loss[model_name][nrn][af][lr] = {} 
                            val_loss[model_name][nrn][af][lr] = {}
                            optimal_epoch[model_name][nrn][af][lr] = {}
                            test_pred_q[model_name][nrn][af][lr] = {}
                            test_loss[model_name][nrn][af][lr] = {}
                            test_nfe[model_name][nrn][af][lr] = {}
                            test_latency[model_name][nrn][af][lr] = {}

                            lr_min_loss = 1e+21  

                            for rn in range(n_run):  

                                if torch.cuda.is_available():
                                    torch.cuda.empty_cache()

                                min_loss = 1e+20  
                                min_loss_counter = 0                          

                                model = ODE1Func(nrn, af).to(device)                                                

                                iter_average_latency[model_name][nrn][af][lr][rn] = {}
                                nfe_evolution[model_name][nrn][af][lr][rn] = np.array([])   
                                train_loss[model_name][nrn][af][lr][rn] = np.array([])  
                                val_loss[model_name][nrn][af][lr][rn] = np.array([])
                                optimal_epoch[model_name][nrn][af][lr][rn] = None 
                                test_pred_q[model_name][nrn][af][lr][rn] = None
                                test_loss[model_name][nrn][af][lr][rn] = None 
                                test_nfe[model_name][nrn][af][lr][rn] = None 
                                test_latency[model_name][nrn][af][lr][rn] = None 

                                average_latency_list = []   
                                nfe_evolution_list = []
                                train_loss_list = []
                                val_loss_list = []                                    
                                
                                optimizer = optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-2, betas=(0.95, 0.9999), eps=1e-8)    

                                model.reset_nfe() 
                                
                                for epoch in range(1, n_epoch + 1):

                                    iter_train_loss_list = []  
                                    u_interp = Interpolator(train_u, train_dt)

                                    for itr in range(1, n_iter + 1):

                                        optimizer.zero_grad()

                                        batch_q0, batch_v0, batch_q1, batch_t, t_offset, batch_q = get_batch()
                                        batch_q0, batch_v0, batch_q1, batch_t, t_offset, batch_q = batch_q0.to(device), batch_v0.to(device), batch_q1.to(device), batch_t.to(device), t_offset.to(device), batch_q.to(device) 

                                        model.set_offset(t_offset)
                                        batch_q_aug0 = torch.cat([batch_q0, batch_v0], dim=1)                               
                                        
                                        start_time = time.time()
                                        pred_q_aug = odeint(model, batch_q_aug0, batch_t, method="rk4") 
                                        pred_q = pred_q_aug[:, :, :feature_size]  
                                        loss = torch.mean((pred_q[1:] - batch_q[1:]) ** 2) 
                                        loss.backward()  
                                        #nn.utils.clip_grad_norm_(model.parameters(), 1)     
                                        optimizer.step()  
                                        c_latency = time.time() - start_time
                                        
                                        c_train_loss = loss.item()
                                        average_latency_list.append(c_latency)
                                        iter_train_loss_list.append(c_train_loss)
                                        
                                        print('Training: Exp {} | Mdl {} | Nrn {} | Fnc {} | lr {:.0e} | rn {:01d} | Epc {:02d} | Itr {:02d} | Bch {:02d} | Wnd {:02d} | Bch Loss {:.6f}'.format(experiment_code, model_name, nrn, af, lr, rn + 1, epoch, itr, batch_size, window_size, c_train_loss))
                                    
                                    min_loss_counter += 1   
                                    train_nfe = model.nfe 
                                    nfe_evolution_list.append(train_nfe)  

                                    # Evaluation 
                                    model.eval()
                                    u_interp = Interpolator(val_u, val_dt)
                                    model.set_offset(zero_offset)
                                    with torch.no_grad():
                                        
                                        c_train_loss = np.array(iter_train_loss_list).mean() 
                                        train_loss_list.append(c_train_loss)
                                        model.reset_nfe()

                                        val_pred_q_aug = odeint(model, val_q_aug0, val_t, method="rk4")
                                        val_pred_q = val_pred_q_aug[:, 0, :feature_size]
                                        c_val_loss = torch.mean((val_pred_q[1:] - val_q[1:]) ** 2).item()
                                        val_loss_list.append(c_val_loss)
                                        model.reset_nfe(train_nfe)

                                        print('Training: Exp {} | Mdl {} | Nrn {} | Fnc {} | lr {:.0e} | rn {:01d} | Epc {:02d} | Train Loss {:.6f} | Val Loss {:.6f}'.format(experiment_code, model_name, nrn, af, lr, rn + 1, epoch, c_train_loss, c_val_loss)) 
                                        
                                        if c_val_loss < min_loss - min_delta_loss:
                                            min_loss_counter = 0
                                            min_loss = c_val_loss
                                            optimal_epoch[model_name][nrn][af][lr][rn] = epoch

                                            checkpoint = {                                                   
                                                'model_state_dict': model.state_dict(), 
                                                'optimizer_state_dict': optimizer.state_dict(), 
                                            }   
                                            torch.save(checkpoint, "tmp_cp.pth")

                                            if experiment_mode == 'Training' and min_loss < lr_min_loss:  
                                                lr_min_loss = min_loss
                                                checkpoint = {                                                   
                                                    'model_state_dict': model.state_dict(), 
                                                    'optimizer_state_dict': optimizer.state_dict(), 
                                                } 
                                                file_path = results_dir / f"{experiment_code}_{model_name}_cp_lr.pth"
                                                torch.save(checkpoint, file_path)
                                    model.train()
                                                
                                    if min_loss_counter >= early_stop_patience: 
                                        break
                
                                iter_average_latency[model_name][nrn][af][lr][rn] = np.array(average_latency_list).mean()
                                nfe_evolution[model_name][nrn][af][lr][rn] = np.array(nfe_evolution_list)
                                train_loss[model_name][nrn][af][lr][rn] = np.array(train_loss_list)
                                val_loss[model_name][nrn][af][lr][rn] = np.array(val_loss_list)

                                print('********************************************************************************************************')
                                print(f"Testing: Model: {model_name} | Experiment: Dataset: {test_set_size} samples") 
                                        
                                checkpoint = torch.load("tmp_cp.pth", weights_only=False)
                                model = ODE1Func(nrn, af).to(device)
                                model.load_state_dict(checkpoint['model_state_dict'])
                                model.eval()
                                u_interp = Interpolator(test_u, test_dt)
                                model.set_offset(zero_offset)
                                
                                with torch.no_grad():
                                    start_time = time.time()
                                    model.reset_nfe()
                                    pred_q_aug = odeint(model, test_q_aug0, test_t, method="rk4")  
                                    c_latency = time.time() - start_time
                                    pred_q = pred_q_aug[:, 0, :feature_size]  
                                    loss = torch.mean((pred_q[1:] - test_q[1:]) ** 2)
                                    c_test_loss = loss.item()

                                    test_pred_q[model_name][nrn][af][lr][rn] = pred_q.detach().cpu().numpy() 
                                    test_loss[model_name][nrn][af][lr][rn] = c_test_loss
                                    test_nfe[model_name][nrn][af][lr][rn] = model.nfe
                                    test_latency[model_name][nrn][af][lr][rn] = c_latency

                                    print('Testing: Exp {} | Mdl {} | Nrn {} | Fnc {} | lr {:.0e} | rn {:01d} | Test Loss {:.6f}'.format(experiment_code, model_name, nrn, af, lr, rn + 1, c_test_loss)) 
        
        
        elif model_name == 'SONODE_Dopri5':  
                
            if experiment_mode == 'Training': 
                neurons = ODE1FuncNRN
                learning_rates = ODE1FuncLR
                activation_functions = ODE1FuncAF

            if experiment_mode == 'Tuning' or experiment_mode == 'Training':

                for nrn in neurons:

                    iter_average_latency[model_name][nrn] = {}
                    nfe_evolution[model_name][nrn] = {}  
                    train_loss[model_name][nrn] = {} 
                    val_loss[model_name][nrn] = {}
                    optimal_epoch[model_name][nrn] = {}
                    test_pred_q[model_name][nrn] = {}
                    test_loss[model_name][nrn] = {} 
                    test_nfe[model_name][nrn] = {}
                    test_latency[model_name][nrn] = {}

                    for af in activation_functions:   

                        iter_average_latency[model_name][nrn][af] = {}
                        nfe_evolution[model_name][nrn][af] = {}  
                        train_loss[model_name][nrn][af] = {} 
                        val_loss[model_name][nrn][af] = {}
                        optimal_epoch[model_name][nrn][af] = {}
                        test_pred_q[model_name][nrn][af] = {}
                        test_loss[model_name][nrn][af] = {} 
                        test_nfe[model_name][nrn][af] = {}
                        test_latency[model_name][nrn][af] = {}

                        for lr in learning_rates:    

                            iter_average_latency[model_name][nrn][af][lr] = {}
                            nfe_evolution[model_name][nrn][af][lr] = {}  
                            train_loss[model_name][nrn][af][lr] = {} 
                            val_loss[model_name][nrn][af][lr] = {}
                            optimal_epoch[model_name][nrn][af][lr] = {}
                            test_pred_q[model_name][nrn][af][lr] = {}
                            test_loss[model_name][nrn][af][lr] = {}
                            test_nfe[model_name][nrn][af][lr] = {}
                            test_latency[model_name][nrn][af][lr] = {}

                            lr_min_loss = 1e+21  

                            for rn in range(n_run):  

                                if torch.cuda.is_available():
                                    torch.cuda.empty_cache()

                                min_loss = 1e+20  
                                min_loss_counter = 0                          

                                model = ODE1Func(nrn, af).to(device)                                                

                                iter_average_latency[model_name][nrn][af][lr][rn] = {}
                                nfe_evolution[model_name][nrn][af][lr][rn] = np.array([])   
                                train_loss[model_name][nrn][af][lr][rn] = np.array([])  
                                val_loss[model_name][nrn][af][lr][rn] = np.array([])
                                optimal_epoch[model_name][nrn][af][lr][rn] = None 
                                test_pred_q[model_name][nrn][af][lr][rn] = None
                                test_loss[model_name][nrn][af][lr][rn] = None 
                                test_nfe[model_name][nrn][af][lr][rn] = None 
                                test_latency[model_name][nrn][af][lr][rn] = None 

                                average_latency_list = []   
                                nfe_evolution_list = []
                                train_loss_list = []
                                val_loss_list = []                                    
                                
                                optimizer = optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-2, betas=(0.95, 0.9999), eps=1e-8)    

                                model.reset_nfe() 
                                
                                for epoch in range(1, n_epoch + 1):

                                    iter_train_loss_list = []  
                                    u_interp = Interpolator(train_u, train_dt)

                                    for itr in range(1, n_iter + 1):

                                        optimizer.zero_grad()

                                        batch_q0, batch_v0, batch_q1, batch_t, t_offset, batch_q = get_batch()
                                        batch_q0, batch_v0, batch_q1, batch_t, t_offset, batch_q = batch_q0.to(device), batch_v0.to(device), batch_q1.to(device), batch_t.to(device), t_offset.to(device), batch_q.to(device) 

                                        model.set_offset(t_offset)
                                        batch_q_aug0 = torch.cat([batch_q0, batch_v0], dim=1)                               
                                        
                                        start_time = time.time()
                                        pred_q_aug = odeint(model, batch_q_aug0, batch_t, method="dopri5") 
                                        pred_q = pred_q_aug[:, :, :feature_size]  
                                        loss = torch.mean((pred_q[1:] - batch_q[1:]) ** 2) 
                                        loss.backward()  
                                        #nn.utils.clip_grad_norm_(model.parameters(), 1)     
                                        optimizer.step()  
                                        c_latency = time.time() - start_time
                                        
                                        c_train_loss = loss.item()
                                        average_latency_list.append(c_latency)
                                        iter_train_loss_list.append(c_train_loss)
                                        
                                        print('Training: Exp {} | Mdl {} | Nrn {} | Fnc {} | lr {:.0e} | rn {:01d} | Epc {:02d} | Itr {:02d} | Bch {:02d} | Wnd {:02d} | Bch Loss {:.6f}'.format(experiment_code, model_name, nrn, af, lr, rn + 1, epoch, itr, batch_size, window_size, c_train_loss))
                                    
                                    min_loss_counter += 1   
                                    train_nfe = model.nfe 
                                    nfe_evolution_list.append(train_nfe)  

                                    # Evaluation 
                                    model.eval()
                                    u_interp = Interpolator(val_u, val_dt)
                                    model.set_offset(zero_offset)
                                    with torch.no_grad():
                                        
                                        c_train_loss = np.array(iter_train_loss_list).mean() 
                                        train_loss_list.append(c_train_loss)
                                        model.reset_nfe()

                                        val_pred_q_aug = odeint(model, val_q_aug0, val_t, method="dopri5")
                                        val_pred_q = val_pred_q_aug[:, 0, :feature_size]
                                        c_val_loss = torch.mean((val_pred_q[1:] - val_q[1:]) ** 2).item()
                                        val_loss_list.append(c_val_loss)
                                        model.reset_nfe(train_nfe)

                                        print('Training: Exp {} | Mdl {} | Nrn {} | Fnc {} | lr {:.0e} | rn {:01d} | Epc {:02d} | Train Loss {:.6f} | Val Loss {:.6f}'.format(experiment_code, model_name, nrn, af, lr, rn + 1, epoch, c_train_loss, c_val_loss)) 
                                        
                                        if c_val_loss < min_loss - min_delta_loss:
                                            min_loss_counter = 0
                                            min_loss = c_val_loss
                                            optimal_epoch[model_name][nrn][af][lr][rn] = epoch

                                            checkpoint = {                                                   
                                                'model_state_dict': model.state_dict(), 
                                                'optimizer_state_dict': optimizer.state_dict(), 
                                            }   
                                            torch.save(checkpoint, "tmp_cp.pth")

                                            if experiment_mode == 'Training' and min_loss < lr_min_loss:  
                                                lr_min_loss = min_loss
                                                checkpoint = {                                                   
                                                    'model_state_dict': model.state_dict(), 
                                                    'optimizer_state_dict': optimizer.state_dict(), 
                                                } 
                                                file_path = results_dir / f"{experiment_code}_{model_name}_cp_lr.pth"
                                                torch.save(checkpoint, file_path)
                                    model.train()
                                                
                                    if min_loss_counter >= early_stop_patience: 
                                        break
                
                                iter_average_latency[model_name][nrn][af][lr][rn] = np.array(average_latency_list).mean()
                                nfe_evolution[model_name][nrn][af][lr][rn] = np.array(nfe_evolution_list)
                                train_loss[model_name][nrn][af][lr][rn] = np.array(train_loss_list)
                                val_loss[model_name][nrn][af][lr][rn] = np.array(val_loss_list)

                                print('********************************************************************************************************')
                                print(f"Testing: Model: {model_name} | Experiment: Dataset: {test_set_size} samples") 
                                        
                                checkpoint = torch.load("tmp_cp.pth", weights_only=False)
                                model = ODE1Func(nrn, af).to(device)
                                model.load_state_dict(checkpoint['model_state_dict'])
                                model.eval()
                                u_interp = Interpolator(test_u, test_dt)
                                model.set_offset(zero_offset)
                                
                                with torch.no_grad():
                                    start_time = time.time()
                                    model.reset_nfe()
                                    pred_q_aug = odeint(model, test_q_aug0, test_t, method="dopri5")  
                                    c_latency = time.time() - start_time
                                    pred_q = pred_q_aug[:, 0, :feature_size]  
                                    loss = torch.mean((pred_q[1:] - test_q[1:]) ** 2)
                                    c_test_loss = loss.item()

                                    test_pred_q[model_name][nrn][af][lr][rn] = pred_q.detach().cpu().numpy()   
                                    test_loss[model_name][nrn][af][lr][rn] = c_test_loss
                                    test_nfe[model_name][nrn][af][lr][rn] = model.nfe
                                    test_latency[model_name][nrn][af][lr][rn] = c_latency

                                    print('Testing: Exp {} | Mdl {} | Nrn {} | Fnc {} | lr {:.0e} | rn {:01d} | Test Loss {:.6f}'.format(experiment_code, model_name, nrn, af, lr, rn + 1, c_test_loss)) 


        elif model_name == 'NSODE_SV':  
                
            if experiment_mode == 'Training': 
                neurons = ODE1FuncNRN
                learning_rates = ODE1FuncLR
                activation_functions = ODE1FuncAF

            if experiment_mode == 'Tuning' or experiment_mode == 'Training':

                for nrn in neurons:

                    iter_average_latency[model_name][nrn] = {}
                    nfe_evolution[model_name][nrn] = {}  
                    train_loss[model_name][nrn] = {} 
                    val_loss[model_name][nrn] = {}
                    optimal_epoch[model_name][nrn] = {}
                    test_pred_q[model_name][nrn] = {}
                    test_loss[model_name][nrn] = {} 
                    test_nfe[model_name][nrn] = {}
                    test_latency[model_name][nrn] = {}

                    for af in activation_functions:   

                        iter_average_latency[model_name][nrn][af] = {}
                        nfe_evolution[model_name][nrn][af] = {}  
                        train_loss[model_name][nrn][af] = {} 
                        val_loss[model_name][nrn][af] = {}
                        optimal_epoch[model_name][nrn][af] = {}
                        test_pred_q[model_name][nrn][af] = {}
                        test_loss[model_name][nrn][af] = {} 
                        test_nfe[model_name][nrn][af] = {}
                        test_latency[model_name][nrn][af] = {}

                        for lr in learning_rates:    

                            iter_average_latency[model_name][nrn][af][lr] = {}
                            nfe_evolution[model_name][nrn][af][lr] = {}  
                            train_loss[model_name][nrn][af][lr] = {} 
                            val_loss[model_name][nrn][af][lr] = {}
                            optimal_epoch[model_name][nrn][af][lr] = {}
                            test_pred_q[model_name][nrn][af][lr] = {}
                            test_loss[model_name][nrn][af][lr] = {}
                            test_nfe[model_name][nrn][af][lr] = {}
                            test_latency[model_name][nrn][af][lr] = {}

                            lr_min_loss = 1e+21  

                            for rn in range(n_run):  

                                if torch.cuda.is_available():
                                    torch.cuda.empty_cache()

                                min_loss = 1e+20  
                                min_loss_counter = 0                          

                                model = ODE2Func(nrn, af).to(device)                                                

                                iter_average_latency[model_name][nrn][af][lr][rn] = {}
                                nfe_evolution[model_name][nrn][af][lr][rn] = np.array([])   
                                train_loss[model_name][nrn][af][lr][rn] = np.array([])  
                                val_loss[model_name][nrn][af][lr][rn] = np.array([])
                                optimal_epoch[model_name][nrn][af][lr][rn] = None 
                                test_pred_q[model_name][nrn][af][lr][rn] = None
                                test_loss[model_name][nrn][af][lr][rn] = None 
                                test_nfe[model_name][nrn][af][lr][rn] = None 
                                test_latency[model_name][nrn][af][lr][rn] = None 

                                average_latency_list = []   
                                nfe_evolution_list = []
                                train_loss_list = []
                                val_loss_list = []                                    
                                
                                optimizer = optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-2, betas=(0.95, 0.9999), eps=1e-8)    

                                model.reset_nfe() 
                                
                                for epoch in range(1, n_epoch + 1):

                                    iter_train_loss_list = []  
                                    u_interp = Interpolator(train_u, train_dt)

                                    for itr in range(1, n_iter + 1):

                                        optimizer.zero_grad()

                                        batch_q0, batch_v0, batch_q1, batch_t, t_offset, batch_q = get_batch()
                                        batch_q0, batch_v0, batch_q1, batch_t, t_offset, batch_q = batch_q0.to(device), batch_v0.to(device), batch_q1.to(device), batch_t.to(device), t_offset.to(device), batch_q.to(device) 

                                        model.set_offset(t_offset)
                                        
                                        start_time = time.time()
                                        pred_q = odeint2nd(model, batch_q0, batch_q1, batch_t, method="sv")                                                     
                                        loss = torch.mean((pred_q[2:] - batch_q[2:]) ** 2)
                                        loss.backward()  
                                        #nn.utils.clip_grad_norm_(model.parameters(), 1)     
                                        optimizer.step()  
                                        c_latency = time.time() - start_time
                                        
                                        c_train_loss = loss.item()
                                        average_latency_list.append(c_latency)
                                        iter_train_loss_list.append(c_train_loss)
                                        
                                        print('Training: Exp {} | Mdl {} | Nrn {} | Fnc {} | lr {:.0e} | rn {:01d} | Epc {:02d} | Itr {:02d} | Bch {:02d} | Wnd {:02d} | Bch Loss {:.6f}'.format(experiment_code, model_name, nrn, af, lr, rn + 1, epoch, itr, batch_size, window_size, c_train_loss))
                                    
                                    min_loss_counter += 1   
                                    train_nfe = model.nfe 
                                    nfe_evolution_list.append(train_nfe)  

                                    # Evaluation 
                                    model.eval()
                                    u_interp = Interpolator(val_u, val_dt)
                                    model.set_offset(zero_offset)
                                    with torch.no_grad():
                                        
                                        c_train_loss = np.array(iter_train_loss_list).mean() 
                                        train_loss_list.append(c_train_loss)
                                        model.reset_nfe()

                                        val_pred_q = odeint2nd(model, val_q0, val_q1, val_t, method="sv")
                                        val_pred_q = val_pred_q[:, 0, :]
                                        c_val_loss = torch.mean((val_pred_q[2:] - val_q[2:]) ** 2).item()
                                        val_loss_list.append(c_val_loss)
                                        model.reset_nfe(train_nfe)

                                        print('Training: Exp {} | Mdl {} | Nrn {} | Fnc {} | lr {:.0e} | rn {:01d} | Epc {:02d} | Train Loss {:.6f} | Val Loss {:.6f}'.format(experiment_code, model_name, nrn, af, lr, rn + 1, epoch, c_train_loss, c_val_loss)) 
                                        
                                        if c_val_loss < min_loss - min_delta_loss:
                                            min_loss_counter = 0
                                            min_loss = c_val_loss
                                            optimal_epoch[model_name][nrn][af][lr][rn] = epoch

                                            checkpoint = {                                                   
                                                'model_state_dict': model.state_dict(), 
                                                'optimizer_state_dict': optimizer.state_dict(), 
                                            }   
                                            torch.save(checkpoint, "tmp_cp.pth")

                                            if experiment_mode == 'Training' and min_loss < lr_min_loss:  
                                                lr_min_loss = min_loss
                                                checkpoint = {                                                   
                                                    'model_state_dict': model.state_dict(), 
                                                    'optimizer_state_dict': optimizer.state_dict(), 
                                                } 
                                                file_path = results_dir / f"{experiment_code}_{model_name}_cp_lr.pth"
                                                torch.save(checkpoint, file_path)
                                    model.train()
                                                
                                    if min_loss_counter >= early_stop_patience: 
                                        break
                
                                iter_average_latency[model_name][nrn][af][lr][rn] = np.array(average_latency_list).mean()
                                nfe_evolution[model_name][nrn][af][lr][rn] = np.array(nfe_evolution_list)
                                train_loss[model_name][nrn][af][lr][rn] = np.array(train_loss_list)
                                val_loss[model_name][nrn][af][lr][rn] = np.array(val_loss_list)

                                print('********************************************************************************************************')
                                print(f"Testing: Model: {model_name} | Experiment: Dataset: {test_set_size} samples") 
                                        
                                checkpoint = torch.load("tmp_cp.pth", weights_only=False)
                                model = ODE2Func(nrn, af).to(device)
                                model.load_state_dict(checkpoint['model_state_dict'])
                                model.eval()
                                u_interp = Interpolator(test_u, test_dt)
                                model.set_offset(zero_offset)
                                
                                with torch.no_grad():
                                    start_time = time.time()
                                    model.reset_nfe()
                                    pred_q = odeint2nd(model, test_q0, test_q1, test_t, method="sv")   
                                    c_latency = time.time() - start_time
                                    pred_q = pred_q[:, 0, :]  
                                    loss = torch.mean((pred_q[2:] - test_q[2:]) ** 2)
                                    c_test_loss = loss.item()

                                    test_pred_q[model_name][nrn][af][lr][rn] = pred_q.detach().cpu().numpy()   
                                    test_loss[model_name][nrn][af][lr][rn] = c_test_loss
                                    test_nfe[model_name][nrn][af][lr][rn] = model.nfe
                                    test_latency[model_name][nrn][af][lr][rn] = c_latency

                                    print('Testing: Exp {} | Mdl {} | Nrn {} | Fnc {} | lr {:.0e} | rn {:01d} | Test Loss {:.6f}'.format(experiment_code, model_name, nrn, af, lr, rn + 1, c_test_loss))

    

    #********************************************************************************************************    

    if os.path.exists("tmp_cp.pth"):
        os.remove("tmp_cp.pth")
    
    train_t_np = train_t.cpu().numpy()
    val_t_np = val_t.cpu().numpy()
    test_t_np = test_t.cpu().numpy()

    prefix = os.path.join(results_dir, f"{experiment_mode}_{experiment_code}")

    with open(f"{prefix}_train_loss.pkl", "wb") as f:
        pickle.dump(train_loss, f, protocol=pickle.HIGHEST_PROTOCOL)

    with open(f"{prefix}_val_loss.pkl", "wb") as f:
        pickle.dump(val_loss, f, protocol=pickle.HIGHEST_PROTOCOL)

    with open(f"{prefix}_optimal_epoch.pkl", "wb") as f:
        pickle.dump(optimal_epoch, f, protocol=pickle.HIGHEST_PROTOCOL)

    with open(f"{prefix}_nfe_evolution.pkl", "wb") as f:
        pickle.dump(nfe_evolution, f, protocol=pickle.HIGHEST_PROTOCOL)

    with open(f"{prefix}_iter_average_latency.pkl", "wb") as f:
        pickle.dump(iter_average_latency, f, protocol=pickle.HIGHEST_PROTOCOL)

    with open(f"{prefix}_test_pred_q.pkl", "wb") as f:
        pickle.dump(test_pred_q, f, protocol=pickle.HIGHEST_PROTOCOL)

    with open(f"{prefix}_test_loss.pkl", "wb") as f:
        pickle.dump(test_loss, f, protocol=pickle.HIGHEST_PROTOCOL)

    with open(f"{prefix}_test_latency.pkl", "wb") as f:
        pickle.dump(test_latency, f, protocol=pickle.HIGHEST_PROTOCOL)

    with open(f"{prefix}_test_q.pkl", "wb") as f:
        pickle.dump(test_q, f, protocol=pickle.HIGHEST_PROTOCOL)

    with open(f"{prefix}_test_t_np.pkl", "wb") as f:
        pickle.dump(test_t_np, f, protocol=pickle.HIGHEST_PROTOCOL)


    # Training & Validation Results Summary Per Run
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
                            train_loss_list.append(train_loss[model_name][nrn][af][lr][rn][opt_ep-1])
                            val_loss_list.append(val_loss[model_name][nrn][af][lr][rn][opt_ep-1])
                            nfe_list.append(nfe_evolution[model_name][nrn][af][lr][rn][opt_ep-1])
                            latency_list.append(iter_average_latency[model_name][nrn][af][lr][rn]) 

        df = pd.DataFrame({
            'Model': model_list, 'Neurons': nrn_list, 'Activation Function': af_list, 
            'Learning Rate': lr_list, 'Run #': rn_list, 'Optimal Epoch': epoch_list, 
            'Optimal Train Loss': train_loss_list, 'Optimal Val Loss': val_loss_list,
            'NFE': nfe_list, 'Average Latency': latency_list
        })
        print('########################################################')
        print(df)
        file_path = results_dir / f"{experiment_code}_train_{nrn:04d}_optimal.csv"
        df.to_csv(file_path)


    # Training & Validation Results Summary Per LR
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
                            train_loss_temp.append(train_loss[model_name][nrn][af][lr][rn][opt_ep-1])
                            val_loss_temp.append(val_loss[model_name][nrn][af][lr][rn][opt_ep-1])
                            nfe_temp.append(nfe_evolution[model_name][nrn][af][lr][rn][opt_ep-1])
                            epoch_temp.append(opt_ep)
                            latency_temp.append(iter_average_latency[model_name][nrn][af][lr][rn]) 
                        
                        train_loss_temp = np.array(train_loss_temp)
                        val_loss_temp = np.array(val_loss_temp)
                        nfe_temp = np.array(nfe_temp)
                        epoch_temp, latency_temp = np.array(epoch_temp), np.array(latency_temp)

                        train_loss_list.append(f"{train_loss_temp.mean():.8f} +/- {train_loss_temp.std(ddof=1):.8f}")
                        val_loss_list.append(f"{val_loss_temp.mean():.8f} +/- {val_loss_temp.std(ddof=1):.8f}")
                        nfe_list.append(f"{nfe_temp.mean():.8f} +/- {nfe_temp.std(ddof=1):.8f}") 
                        epoch_list.append(f"{epoch_temp.mean():.8f} +/- {epoch_temp.std(ddof=1):.8f}")   
                        latency_list.append(f"{latency_temp.mean():.8f} +/- {latency_temp.std(ddof=1):.8f}")   

        df = pd.DataFrame({
            'Model': model_list, 'Neurons': nrn_list, 'Activation Function': af_list, 
            'Learning Rate': lr_list, 'Average Optimal Epoch': epoch_list, 
            'Average Train Loss': train_loss_list, 'Average Val Loss': val_loss_list,
            'Average NFE': nfe_list, 'Average Latency': latency_list
        })
        print('########################################################')
        print(df)
        file_path = results_dir / f"{experiment_code}_train_{nrn:04d}_optimal_average.csv"
        df.to_csv(file_path)


    # Testing Results Summary Per Run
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
                            nfe_list.append(test_nfe[model_name][nrn][af][lr][rn])
                            latency_list.append(test_latency[model_name][nrn][af][lr][rn])

        df = pd.DataFrame({
            'Model': model_list, 'Neurons': nrn_list, 'Activation Function': af_list, 
            'Learning Rate': lr_list, 'Run #': rn_list,
            'Test Loss': loss_list, 'Test NFE': nfe_list, 'Test Latency': latency_list
        })
        print('########################################################')
        print(df)
        file_path = results_dir / f"{experiment_code}_test_{nrn:04d}_optimal.csv"
        df.to_csv(file_path)


    # Testing Results Summary Per LR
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
                            nfe_temp.append(test_nfe[model_name][nrn][af][lr][rn])
                            latency_temp.append(test_latency[model_name][nrn][af][lr][rn])
                        
                        loss_temp, nfe_temp, latency_temp = np.array(loss_temp), np.array(nfe_temp), np.array(latency_temp)

                        loss_list.append(f"{loss_temp.mean():.8f} +/- {loss_temp.std(ddof=1):.8f}")   
                        nfe_list.append(f"{nfe_temp.mean():.8f} +/- {nfe_temp.std(ddof=1):.8f}") 
                        latency_list.append(f"{latency_temp.mean():.8f} +/- {latency_temp.std(ddof=1):.8f}")   

        df = pd.DataFrame({
            'Model': model_list, 'Neurons': nrn_list, 'Activation Function': af_list, 
            'Learning Rate': lr_list, 'Average Test Loss': loss_list, 'Average Test NFE': nfe_list, 'Average Test Latency': latency_list
        })
        print('########################################################')
        print(df)
        file_path = results_dir / f"{experiment_code}_test_{nrn:04d}_optimal_average.csv"
        df.to_csv(file_path)


    # 1. Base Model Style Mappings (Safely defaults if model names differ)
    model_color = {'SONODE_Euler':'m', 'SONODE_RK4':'b', 'SONODE_Dopri5':'g', 'NSODE_SV':'r'} 
    model_linewidth = {'SONODE_Euler':0.7, 'SONODE_RK4':1, 'SONODE_Dopri5':1.3, 'NSODE_SV':1.6} 
    model_alpha = {'SONODE_Euler':0.3, 'SONODE_RK4':0.5, 'SONODE_Dopri5':0.5, 'NSODE_SV':0.7} 
        
    # --- PLOTTING SECTION ---
    if experiment_mode == 'Training':            
        
        # DYNAMIC MODEL EXTRACTION
        active_models = list(test_pred_q.keys())
        n_models = len(active_models)
        
        model_to_col = {m: idx for idx, m in enumerate(active_models)}
        col_to_model = {idx: m for idx, m in enumerate(active_models)}
        
        row_meta = {
            0: {"name": "Trajectories", "ylabel": r'Position ($q$)', "xlabel": r'Time ($t$)'}, 
            1: {"name": "Residuals",    "ylabel": r'Error ($q_{r} - \hat{q}$)', "xlabel": r'Time ($t$)'},
            2: {"name": "Convergence",  "ylabel": 'Loss', "xlabel": '#Epoch'},
            3: {"name": "NFEs",         "ylabel": 'NFEs', "xlabel": '#Epoch'}
        }

        for nrn in neurons:
            row_figs, row_axes = {}, {}
            
            for r_idx in range(4):
                fig, axes = plt.subplots(1, n_models, figsize=(15, 5), gridspec_kw={'wspace': 0.3})
                axes = np.atleast_1d(axes)
                row_figs[r_idx] = fig
                row_axes[r_idx] = axes

            for model_name in active_models:
                col = model_to_col[model_name]
                
                m_color = model_color.get(model_name, 'b')
                m_alpha = model_alpha.get(model_name, 0.3)

                for af in test_pred_q[model_name][nrn]:
                    for lr in test_pred_q[model_name][nrn][af]:

                        best_run, best_loss = float('nan'), float('inf')
                        worest_run, worest_loss = float('nan'), float('-inf')

                        for rn in test_pred_q[model_name][nrn][af][lr]:
                            opt_epoch = optimal_epoch[model_name][nrn][af][lr][rn]
                            optimal_loss = val_loss[model_name][nrn][af][lr][rn][opt_epoch - 1] 

                            if math.isnan(best_run) or optimal_loss < best_loss:
                                best_run, best_loss = rn, optimal_loss

                            if math.isnan(worest_run) or optimal_loss > worest_loss:
                                worest_run, worest_loss = rn, optimal_loss
                                                    
                        best_pred_q = test_pred_q[model_name][nrn][af][lr][best_run]
                        pred_q_list = list(test_pred_q[model_name][nrn][af][lr].values())
                        pred_q = np.mean(np.stack(pred_q_list, axis=0), axis=0)

                        t_np = test_t_np
                        true_np = test_q.cpu().numpy()
                        pred_np = pred_q[:, :]
                        best_pred_q = best_pred_q[:, :]
                        num_points = 1000
                        
                        # Trajectory & Residual Plotting logic
                        if feature_size == 1:
                            row_meta[0]["ylabel"] = r'Position ($q$)'
                            row_meta[0]["xlabel"] = r'Time ($t$)'
                            
                            row_axes[0][col].plot(t_np[:num_points], true_np[:num_points, 0], label='Reference', linestyle='-', c='k', alpha=0.7)
                            row_axes[0][col].plot(t_np[:num_points], best_pred_q[:num_points, 0], label=f'Best Pred ({model_name})', c=m_color)

                            row_axes[1][col].plot(t_np[:num_points], true_np[:num_points, 0] - best_pred_q[:num_points, 0], label='Residual (Best Run)', c=m_color, alpha=m_alpha)
                            row_axes[1][col].axhline(0, color='red', linestyle='--', linewidth=0.8)
                        
                        elif feature_size == 2:
                            row_meta[0]["ylabel"] = r'Position ($q_2$)'
                            row_meta[0]["xlabel"] = r'Position ($q_1$)'
                            
                            row_axes[0][col].plot(true_np[:num_points, 0], true_np[:num_points, 1], label='Reference', linestyle='-', c='k', alpha=0.7)
                            row_axes[0][col].plot(best_pred_q[:num_points, 0], best_pred_q[:num_points, 1], label=f'Best Pred ({model_name})', c=m_color)
                            
                            row_axes[1][col].plot(t_np[:num_points], true_np[:num_points, 0] - best_pred_q[:num_points, 0], label='Residual q1 (Best Run)', c=m_color, alpha=m_alpha)
                            row_axes[1][col].plot(t_np[:num_points], true_np[:num_points, 1] - best_pred_q[:num_points, 1], label='Residual q2 (Best Run)', c=m_color, alpha=m_alpha)
                            row_axes[1][col].axhline(0, color='red', linestyle='--', linewidth=0.8)

                        # Row 2: Train & Validation Loss Evolution
                        model_alpha = {'SONODE_Euler':0.7, 'SONODE_RK4':0.7, 'SONODE_Dopri5':0.7, 'NSODE_SV':0.7}
                        
                        # Row 3: NFE
                        nfe_vals = nfe_evolution[model_name][nrn][af][lr][best_run][:opt_epoch]
                        row_axes[3][col].plot(nfe_vals, c=m_color, label=f"Final NFE ({nfe_vals[-1]:,.1f})")

            # Formatting canvas outputs across active models
            for r_idx in range(4):
                fig = row_figs[r_idx]
                axes = row_axes[r_idx]
                meta = row_meta[r_idx]
                
                for j in range(n_models):
                    axes[j].set_title(col_to_model[j], fontsize=10, fontweight='bold')
                    axes[j].set_ylabel(meta["ylabel"], fontsize=9)
                    axes[j].set_xlabel(meta["xlabel"], fontsize=9)
                    axes[j].grid(True, linestyle=':', alpha=0.6)
                    
                    handles, labels = axes[j].get_legend_handles_labels()
                    if labels:
                        axes[j].legend(loc='upper right', fontsize=8)

                fig.subplots_adjust(top=0.88, bottom=0.15, left=0.08, right=0.95, wspace=0.25)
                file_path = results_dir / f"{experiment_code}_{nrn:04d}_test_{meta['name'].lower()}.png"
                fig.savefig(file_path, dpi=300, bbox_inches='tight')
                plt.close(fig)
                #plt.show()
    
    sys.exit()

    ''' 
    elif experiment_mode == 'Tuning': 

        active_models = list(loss_evolution.keys())
        n_models = len(active_models)
        n_rows = len(activation_functions)

        for nrn in neurons:
            fig, axes = plt.subplots(n_rows, n_models, figsize=(4 * n_models, 3 * n_rows), constrained_layout=True)
            
            # Ensure axes is 2D array [n_rows, n_models] even for single row or model edge cases
            if n_rows == 1 and n_models == 1:
                axes = np.array([[axes]])
            elif n_rows == 1:
                axes = np.expand_dims(axes, axis=0)
            elif n_models == 1:
                axes = np.expand_dims(axes, axis=1)

            for model_idx, model_name in enumerate(active_models):
                for af_idx, af in enumerate(loss_evolution[model_name][nrn]):
                    ax = axes[af_idx][model_idx]

                    for lr in loss_evolution[model_name][nrn][af]:
                        best_run, best_loss = float('nan'), float('inf')

                        for rn in test_pred_q[model_name][nrn][af][lr]:
                            opt_epoch = optimal_epoch[model_name][nrn][af][lr][rn]
                            optimal_loss = loss_evolution[model_name][nrn][af][lr][rn][opt_epoch - 1] 

                            if math.isnan(best_run) or optimal_loss < best_loss:
                                best_run, best_loss = rn, optimal_loss

                        loss_list_run = loss_evolution[model_name][nrn][af][lr][best_run]
                        opt_epoch = optimal_epoch[model_name][nrn][af][lr][best_run]
                        ax.plot(range(1, opt_epoch + 1), loss_list_run[:opt_epoch], label=f"LR: {lr}")

                    ax.set_yscale('log')
                    ax.set_title(f"{model_name} ({af})", fontsize=10)
                
            legend_ax = axes[0][0]
            handles, labels = legend_ax.get_legend_handles_labels()
            if labels:
                fig.legend(handles, labels, loc='upper center', ncol=len(labels), bbox_to_anchor=(0.5, 1.02), fontsize=10)

            plt.savefig(f"{experiment_code}_{nrn:04d}_tuning.png", dpi=300, bbox_inches='tight')
            plt.close(fig)
    '''