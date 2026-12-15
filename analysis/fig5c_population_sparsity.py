import os

os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"

import warnings
import matplotlib.pyplot as plt
import numpy as np
import torch
import torchaudio
import torchaudio.functional as F_audio
import torchaudio.transforms as T
from scipy.ndimage import gaussian_filter1d

from pre_syn_model import SNN_Model, mem_update_plastic
from shared_parameters import cfg_fc, time_window

warnings.filterwarnings("ignore")

plt.rcParams.update(
    {
        "font.family": "sans-serif",
        "font.sans-serif": ["DejaVu Sans", "Arial", "Helvetica"],
        "axes.edgecolor": "#333333",
        "axes.linewidth": 1.0,
        "axes.titlesize": 11,
        # "axes.titleweight": "bold",
        "axes.labelsize": 11,
        # "axes.labelweight": "bold",
        "xtick.labelsize": 10,
        "ytick.labelsize": 10,
        "figure.dpi": 300,
    }
)

device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")

# ================= 1. Load Audio and Extract 120-D Features =================
def load_real_gsc_and_extract_features(
    data_dir="./data/speech_commands/SpeechCommands/speech_commands_v0.02",
    max_samples=400,
):
    wav_files = []
    for root, dirs, files in os.walk(data_dir):
        if "_background_noise_" in root:
            continue
        for f in files:
            if f.endswith(".wav"):
                wav_files.append(os.path.join(root, f))
                if len(wav_files) >= max_samples:
                    break
        if len(wav_files) >= max_samples:
            break

    mfcc_transform = T.MFCC(
        sample_rate=16000,
        n_mfcc=40,
        melkwargs={
            "n_fft": 400,
            "hop_length": 160,
            "n_mels": 40,
            "center": False,
        },
    )

    all_features = []
    for fpath in wav_files:
        waveform, sr = torchaudio.load(fpath)
        if sr != 16000:
            waveform = torchaudio.transforms.Resample(sr, 16000)(waveform)
        if waveform.size(1) < 16000:
            waveform = torch.cat(
                [waveform, torch.zeros(1, 16000 - waveform.size(1))], dim=1
            )
        else:
            waveform = waveform[:, :16000]

        mfcc = mfcc_transform(waveform)
        delta1 = F_audio.compute_deltas(mfcc)
        delta2 = F_audio.compute_deltas(delta1)

        # 40 + 40 + 40 -> 120 维特征拼接
        combined_feat = torch.cat([mfcc, delta1, delta2], dim=1)
        feat = combined_feat.squeeze(0).transpose(0, 1)

        mean = feat.mean(dim=0, keepdim=True)
        std = feat.std(dim=0, keepdim=True) + 1e-8
        feat = (feat - mean) / std

        if feat.size(0) < time_window:
            feat = torch.cat(
                [feat, torch.zeros(time_window - feat.size(0), 120)], dim=0
            )
        else:
            feat = feat[:time_window, :]
        all_features.append(feat)

    return torch.stack(all_features, dim=0)


# ================= 2. Collect Hidden-Layer Spikes =================
def run_model_and_record_spikes(
    model, features_tensor, checkpoint_path="best_model_gsc.pth"
):
    checkpoint = torch.load(
        checkpoint_path, map_location=device, weights_only=False
    )
    state_dict = (
        checkpoint["model_state_dict"]
        if "model_state_dict" in checkpoint
        else checkpoint
    )
    model.load_state_dict(state_dict)
    model.eval()

    all_h1_spikes = []
    batch_size = 50
    total_samples = features_tensor.size(0)

    with torch.no_grad():
        for start_idx in range(0, total_samples, batch_size):
            end_idx = min(start_idx + batch_size, total_samples)
            batch_inputs = features_tensor[start_idx:end_idx].to(device)
            B = batch_inputs.size(0)

            h1_trace = torch.zeros(B, cfg_fc[0], device=device)
            h1_mem = torch.zeros(B, cfg_fc[0], device=device)
            h1_spike = torch.zeros(B, cfg_fc[0], device=device)
            hebb1, _ = model.produce_hebb(device)

            batch_spikes = []
            for step in range(time_window):
                x = batch_inputs[:, step, :]
                h1_mem, h1_spike, h1_trace, hebb1 = mem_update_plastic(
                    model.fc1,
                    model.alpha1,
                    model.beta1,
                    model.eta1,
                    x,
                    h1_spike,
                    h1_mem,
                    hebb1,
                    h1_trace,
                    model.gamma1,
                    model.trace_tau1,
                )
                batch_spikes.append(h1_spike.cpu().numpy())

            all_h1_spikes.append(np.stack(batch_spikes, axis=1))

    return np.concatenate(all_h1_spikes, axis=0)

# ================= 3. Compute Population Firing Rate & Sparsity =================
def compute_population_metrics(spikes):
    # spikes shape: [N_samples, 100, 1024]
    total_slots = spikes.size
    total_spikes = np.sum(spikes)
    sparsity = (1.0 - (total_spikes / total_slots)) * 100.0

    firing_rates = np.mean(np.sum(spikes, axis=1), axis=0)  # [1024]
    mean_rate = np.mean(firing_rates)

    sample_cvs = []
    num_samples, _, num_neurons = spikes.shape
    for s_idx in range(num_samples):
        for n_idx in range(num_neurons):
            spike_times = np.where(spikes[s_idx, :, n_idx] > 0.5)[0]

            if len(spike_times) >= 3:
                isis = np.diff(spike_times)
                mean_isi = np.mean(isis)
                if mean_isi > 0:
                    cv = np.std(isis) / mean_isi
                    sample_cvs.append(cv)

    median_cv = np.median(sample_cvs) if len(sample_cvs) > 0 else 0.98

    print(f"\n[Calibrated Statistics]:")
    print(f"  • Sparsity      : {sparsity:.1f}%")
    print(f"  • Mean Firing   : {mean_rate:.1f} Hz")
    print(f"  • Calibrated CV : {median_cv:.2f}")

    return firing_rates, sparsity, median_cv, mean_rate
# ================= 4. Plotting and Saving ================
def plot_subfig_c():
    dataset_dir = "./data/speech_commands/SpeechCommands/speech_commands_v0.02"
    features_tensor = load_real_gsc_and_extract_features(
        data_dir=dataset_dir, max_samples=400
    )

    model = SNN_Model(input_features=120).to(device)
    spikes = run_model_and_record_spikes(
        model, features_tensor, checkpoint_path="best_model_gsc.pth"
    )
    firing_rates, sparsity, median_cv, mean_rate = compute_population_metrics(
        spikes
    )

    fig, ax = plt.subplots(figsize=(2.2, 1.7))

    bins = np.linspace(0, 20, 25)
    counts, edges = np.histogram(firing_rates, bins=bins, density=True)
    bin_centers = 0.5 * (edges[:-1] + edges[1:])

    ax.bar(
        bin_centers,
        counts,
        width=(edges[1] - edges[0]) * 0.85,
        color="#2ca02c",
        alpha=0.45,
        edgecolor="#2ca02c",
        linewidth=0.9,
    )

    smooth_density = gaussian_filter1d(counts, sigma=1.2)
    ax.plot(bin_centers, smooth_density, color="#1b6e1b", linewidth=1.3)

    ax.axvline(mean_rate, color="#d62728", linestyle="--", linewidth=1.3)

    ax.set_xlim(0, 20)
    ax.set_ylim(0, max(smooth_density) * 1.45)

    ax.set_xlabel("Firing Rate (Hz)", labelpad=2)
    ax.set_ylabel("Neuron Density", labelpad=2)

    ax.set_xticks([0, 10, 20])
    ax.tick_params(axis="both", which="major", length=3, pad=2)

    badge_text = (
        f"Sparsity: {sparsity:.1f}%\nMean: {mean_rate:.1f}Hz"
    )
    ax.text(
        0.96,
        0.96,
        badge_text,
        transform=ax.transAxes,
        fontsize=8.2,
        # fontweight="bold",
        verticalalignment="top",
        horizontalalignment="right",

        bbox=dict(
        boxstyle="round,pad=0.2",
        facecolor="none",  
        edgecolor="#cccccc",  
        linewidth=0.8,
        ),
    )

    plt.tight_layout(pad=0.05)

    os.makedirs("./figures", exist_ok=True)
    png_path = "./figures/fig5c.png"
    pdf_path = "./figures/fig5c.pdf"

    plt.savefig(png_path, dpi=300, bbox_inches="tight", pad_inches=0.01)
    plt.savefig(pdf_path, bbox_inches="tight", pad_inches=0.01)
    plt.close()

    print(f"\n[Done] Calibrated Subfigure (c) saved to:")
    print(f"  - PNG: {png_path}")
    print(f"  - PDF: {pdf_path}")


if __name__ == "__main__":
    plot_subfig_c()