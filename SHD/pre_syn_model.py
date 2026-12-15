import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
import random
from shared_parameters import *
device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
dt = 1


def setup_seed(seed):
    torch.manual_seed(seed)
    torch.cuda.manual_seed(seed)
    np.random.seed(seed)
    random.seed(seed)
    torch.backends.cudnn.deterministic = True


class ActFun(torch.autograd.Function):
    @staticmethod
    def forward(ctx, input):
        ctx.save_for_backward(input)
        return input.gt(0.).float()

    @staticmethod
    def backward(ctx, grad_output):
        input, = ctx.saved_tensors
        grad_input = grad_output.clone()
        lens = 0.5
        temp = abs(input) < lens
        return grad_input * temp.float()

act_fun = ActFun.apply

def lr_scheduler(optimizer, epoch, lr_decay_epoch=100):
    if epoch % lr_decay_epoch == 0 and epoch>1:
        for param_group in optimizer.param_groups:
            param_group['lr'] = param_group['lr'] * 0.5

    return optimizer

class SNN_Model(nn.Module):
    def __init__(self, input_features):
        super(SNN_Model, self).__init__()
        self.input_features = input_features
        # --- 1. Global Weights ---
        self.fc1 = nn.Linear(self.input_features,  cfg_fc[0],)
        self.fc2 = nn.Linear(cfg_fc[0],  cfg_fc[1], )
        self.dropout = nn.Dropout(p=0.)

        # --- 2. HP Meta-parameters---
        self.alpha1 = torch.nn.Parameter((1e-2 * torch.rand(1)).to(device), requires_grad=True)
        self.alpha2 = torch.nn.Parameter((1e-2 * torch.rand(1)).to(device), requires_grad=True)

        self.eta1 = torch.nn.Parameter((1e-2 * torch.rand(1, cfg_fc[0])).to(device), requires_grad=True)
        self.eta2 = torch.nn.Parameter((1e-2 * torch.rand(1, cfg_fc[1])).to(device), requires_grad=True)

        self.beta1 = torch.nn.Parameter((1e-2 * torch.rand(1, self.input_features)).to(device), requires_grad=True)
        self.beta2 = torch.nn.Parameter((1e-2 * torch.rand(1, cfg_fc[0])).to(device), requires_grad=True)

        # --- 3. STM Meta-parameters ---
        self.stm_U1 = nn.Parameter(0.2 * torch.ones(1).to(device), requires_grad=True)
        self.stm_tau_rec1 = nn.Parameter(150.0 * torch.ones(1).to(device), requires_grad=True)
        self.stm_tau_fac1 = nn.Parameter(50.0 * torch.ones(1).to(device), requires_grad=True)

        self.stm_U2 = nn.Parameter(0.2 * torch.ones(1).to(device), requires_grad=True)
        self.stm_tau_rec2 = nn.Parameter(150.0 * torch.ones(1).to(device), requires_grad=True)
        self.stm_tau_fac2 = nn.Parameter(50.0 * torch.ones(1).to(device), requires_grad=True)

        # --- 4. ALIF Meta-Parameters---
        self.gamma1 = nn.Parameter(1.0 * torch.ones(1, cfg_fc[0]).to(device), requires_grad=True)
        self.gamma2 = nn.Parameter(1.0 * torch.ones(1, cfg_fc[1]).to(device), requires_grad=True)

        self.trace_tau1 = nn.Parameter(100.0 * torch.ones(1).to(device), requires_grad=True)
        self.trace_tau2 = nn.Parameter(100.0 * torch.ones(1).to(device), requires_grad=True)

    def produce_hebb(self,device):
        hebb1 = torch.zeros(self.input_features, cfg_fc[0], device=device)
        hebb2 = torch.zeros(cfg_fc[0], cfg_fc[1], device=device)
        return hebb1, hebb2

    def parameter_split(self):
        base_param = []
        for n, p in self.named_parameters():
            if n[:2] == 'fc':
            # if 'fc' in n or 'w_rec' in n:
                base_param.append(p)
        local_param = list(set(self.parameters()) - set(base_param))
        return base_param, local_param

    def forward(self, input):
        """
        Forward spatiotemporal inference unrolled over simulation window T.
        Args:
            input: [Batch_Size, Time_Steps, Input_Dim]
        Returns:
            outs: Average membrane potential decoding vector at output layer
        """
        batch_size = input.size(0)
        window_size = input.size(1)
        device = input.device

        # Initialize ALIF dynamic threshold traces
        h1_trace = torch.zeros(batch_size, cfg_fc[0], device=device)
        h2_trace = torch.zeros(batch_size, cfg_fc[1], device=device)
        # Initialize membrane potentials and spike emission states
        h1_mem = h1_spike = h1_sumspike = torch.zeros(batch_size, cfg_fc[0], device=device)
        h2_mem = h2_spike = h2_sumspike = torch.zeros(batch_size, cfg_fc[1], device=device)
        h2_sum_mem = torch.zeros(batch_size, cfg_fc[1], device=device) # 准备累加器
        # Initialize local Hebbian plasticity traces
        hebb1, hebb2  = self.produce_hebb(device)

        R1 = torch.ones(batch_size, self.input_features, device=device)
        f1 = self.stm_U1.expand(batch_size, self.input_features).clone()

        # Initialize Tsodyks-Markram (STM) state variables
        # STM is deployed on inter-layer spiking synapses (Layer 1 -> Layer 2)
        R2 = torch.ones(batch_size, cfg_fc[0], device=device)
        f2 = self.stm_U2.expand(batch_size, cfg_fc[0]).clone()

        

        for step in range(window_size):
            x = input[:, step, :]

            # # --- STM 模块 1 ---
            # x_eff, R1, f1 = update_stm_dynamics(
            #     x, R1, f1,
            #     self.stm_tau_rec1, self.stm_tau_fac1, self.stm_U1, dt)

            # --- HP 模块 1 ---
            h1_mem, h1_spike, h1_trace, hebb1 = mem_update_plastic(
                self.fc1, self.alpha1, self.beta1,  self.eta1,
                x, h1_spike, h1_mem, hebb1, h1_trace, self.gamma1, self.trace_tau1)
            h1_sumspike = h1_sumspike + h1_spike
            h1_spike_drop = self.dropout(h1_spike)

            # --- STM 模块 2 ---
            h1_eff, R2, f2 = update_stm_dynamics(
                h1_spike_drop, R2, f2,
                self.stm_tau_rec2, self.stm_tau_fac2, self.stm_U2, dt)

            # --- HP 模块 2 ---
            h2_mem, h2_spike, h2_trace, hebb2 = mem_update_plastic(
                self.fc2, self.alpha2, self.beta2, self.eta2,
                h1_eff, h2_spike, h2_mem, hebb2, h2_trace, self.gamma2, self.trace_tau2)
            h2_sumspike = h2_sumspike + h2_spike
            h2_sum_mem += h2_mem
            
        # outs = h2_mem / thresh
        outs = h2_sum_mem / window_size

        return outs


def update_stm_dynamics(spike, R, f, tau_rec, tau_fac, U, dt):
    """
        Standard Tsodyks-Markram (TM) Synaptic Dynamics via Discrete Exponential Integrator

        Args:
            spike: Presynaptic binary action potentials s_j(t) in {0, 1}
            R: Available neurotransmitter resource pool fraction R_j in [0, 1]
            f: Synaptic utilization probability f_j in [U, 1]
            tau_rec, tau_fac: Biological recovery and facilitation time constants
            U: Baseline resting release probability
            dt: Integration timestep
        Returns:
            x_eff: Transmitted effective synaptic efficacy Psi_j = R_j * f_j * s_j
            R_new, f_new: Updated physiological states guaranteed within [0, 1]
    """
    tau_rec_clamped = tau_rec.clamp(min=dt + 1e-5)
    tau_fac_clamped = tau_fac.clamp(min=dt + 1e-5)
    U_clamped = U.clamp(min=0.1, max=1.0)

    k_rec = torch.exp(-dt / tau_rec_clamped)
    k_fac = torch.exp(-dt / tau_fac_clamped)

    f_new = f * k_fac + U_clamped * (1 - k_fac) + U_clamped * (1 - f) * spike
    R_new = R * k_rec + (1 - k_rec) - f_new * R * spike
    x_eff = R_new * f_new * spike 
    return x_eff, R_new, f_new


def mem_update_plastic(fc, alpha, beta, eta, inputs, spike, mem, hebb, trace, gamma, trace_tau):
    """
            Coupled ALIF Membrane Potential Evolution and Local Hebbian Plasticity Update.

            Components:
                - Global feedforward synaptic current: fc(inputs)
                - Local Hebbian associative current: alpha * inputs.mm(hebb)
                - Dynamic homeostatic threshold: V_th(t) = V_base + |gamma| * trace(t)
                - Subtractive soft reset upon spike emission
                - Local Hebbian correlation trace accumulation with exponential decay
    """
    state = fc(inputs) + alpha * inputs.mm(hebb)
    dynamic_thresh = thresh + gamma.abs() * trace
    mem = (mem - spike * thresh) * decay + state
    now_spike = act_fun(mem - dynamic_thresh)
    rho = torch.exp(-1.0 / trace_tau.clamp(min=1.0))
    new_trace = trace * rho + now_spike.float()
    delta_hebb = torch.bmm(
        (inputs * beta).unsqueeze(2),
        ((mem / thresh) - eta).tanh().unsqueeze(1)
    ).mean(dim=0)

    hebb = w_decay * hebb + delta_hebb
    hebb = hebb.clamp(min=-4, max=4)
    return mem, now_spike.float(), new_trace, hebb