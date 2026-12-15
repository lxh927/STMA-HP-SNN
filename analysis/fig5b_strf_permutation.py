import os

os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"

import warnings
import matplotlib.pyplot as plt
import numpy as np
import torch
import torchaudio
import torchaudio.functional as F_audio
import torchaudio.transforms as T
from mpl_toolkits.axes_grid1 import make_axes_locatable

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
        "axes.labelsize": 11,
        "xtick.labelsize": 9.5,
        "ytick.labelsize": 10,
        "figure.dpi": 300,
    }
)

device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")


# ================= 1. Load Audio and Extract MFCC Features =================
def load_gsc_samples_and_features(
    data_dir="./data/speech_commands/SpeechCommands/speech_commands_v0.02",
    max_samples=400,
):
    print(f"[Step 1] Loading audio from: {data_dir}")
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
def run_model_and_collect_spikes(
    model, features_tensor, checkpoint_path="best_model_gsc.pth"
):
    print(f"[Step 2] Loading weights from '{checkpoint_path}'...")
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

# ================= 3. Vectorized STRF, Permutation Test & Population Summary ==========
def compute_strf_and_population_stats(
    features_tensor, spikes, tau_range=(-4, 2), n_pop_shuffles=50, n_unit_shuffles=1000
):
    print("[Step 3] Computing STRF, Trial-Shuffled Null, and Population Summary...")
    np.random.seed(42)

    spec = features_tensor[:, :, :40].numpy()  # [N_samples, 100, 40]
    N_samples, T, n_freqs = spec.shape
    num_neurons = spikes.shape[2]

    tau_lags = np.arange(tau_range[0], tau_range[1] + 1)  # [-4, -3, -2, -1, 0, 1, 2]
    causal_idx_end = np.sum(tau_lags <= 0)  # Causal window boundary (tau <= 0)

    best_neuron_idx = -1
    best_modulation_score = -1.0
    best_strf_matrix = None
    best_spike_coords = None

    real_mod_scores = []
    null_mod_scores = []
    pref_freq_channels = []
    pref_causal_lags_ms = []
    active_neuron_records = []

    # Pre-generate trial-shuffling mappings
    pop_perms = [np.random.permutation(N_samples) for _ in range(n_pop_shuffles)]

    for n_idx in range(num_neurons):
        n_spikes = spikes[:, :, n_idx]
        total_spikes = np.sum(n_spikes)
        # Filter moderately active units (200-2,200 spikes across 400 utterances)
        if total_spikes < 200 or total_spikes > 2200:
            continue

        sample_indices, t_indices = np.where(n_spikes > 0.5)
        valid_mask = (t_indices + tau_range[0] >= 0) & (t_indices + tau_range[1] < T)
        s_valid = sample_indices[valid_mask]
        t_valid = t_indices[valid_mask]

        if len(s_valid) <= 150:
            continue

        # Vectorized STA window extraction: [N_spikes, 7, 40]
        t_win = t_valid[:, None] + tau_lags[None, :]
        raw_strf = spec[s_valid[:, None], t_win, :].mean(axis=0).T  # [40, 7]

        channel_baseline = np.mean(raw_strf, axis=1, keepdims=True)
        detrended_strf = raw_strf - channel_baseline
        mod_score = float(np.max(detrended_strf) - np.min(detrended_strf))

        real_mod_scores.append(mod_score)

        # Extract causal preferred frequency channel & peak latency (Lag <= 0 ms)
        causal_strf = detrended_strf[:, :causal_idx_end]
        max_pos = np.unravel_index(np.argmax(causal_strf), causal_strf.shape)
        pref_ch = int(max_pos[0])
        pref_lag = int(tau_lags[max_pos[1]] * 10)  # ms

        active_neuron_records.append((n_idx, mod_score, pref_ch, pref_lag))

        if mod_score > best_modulation_score:
            best_modulation_score = mod_score
            best_neuron_idx = n_idx
            best_strf_matrix = detrended_strf
            best_spike_coords = (s_valid, t_win)

        # Population trial-shuffled permutation null
        for perm in pop_perms:
            s_shuf = perm[s_valid]
            shuf_raw = spec[s_shuf[:, None], t_win, :].mean(axis=0).T
            shuf_detrended = shuf_raw - np.mean(shuf_raw, axis=1, keepdims=True)
            null_mod_scores.append(float(np.max(shuf_detrended) - np.min(shuf_detrended)))

    real_mod_scores = np.array(real_mod_scores)
    null_mod_scores = np.array(null_mod_scores)

    null_99_thresh = float(np.percentile(null_mod_scores, 99))
    null_95_thresh = float(np.percentile(null_mod_scores, 95))

    sig_count = 0
    for n_idx, m_score, pref_ch, pref_lag in active_neuron_records:
        if m_score > null_99_thresh:
            sig_count += 1
            pref_freq_channels.append(pref_ch)
            pref_causal_lags_ms.append(pref_lag)

    # 1,000-permutation significance test for the representative unit
    s_best, t_win_best = best_spike_coords
    best_unit_null = []
    for _ in range(n_unit_shuffles):
        perm = np.random.permutation(N_samples)
        s_shuf = perm[s_best]
        shuf_raw = spec[s_shuf[:, None], t_win_best, :].mean(axis=0).T
        shuf_detrended = shuf_raw - np.mean(shuf_raw, axis=1, keepdims=True)
        best_unit_null.append(float(np.max(shuf_detrended) - np.min(shuf_detrended)))
    best_unit_null = np.array(best_unit_null)
    best_p_val = (np.sum(best_unit_null >= best_modulation_score) + 1) / (n_unit_shuffles + 1)

    sig_pct = 100.0 * sig_count / len(active_neuron_records)
    pref_freqs = np.array(pref_freq_channels)
    low_band_pct = 100.0 * np.mean(pref_freqs < 15) if len(pref_freqs) > 0 else 0
    mid_band_pct = 100.0 * np.mean((pref_freqs >= 15) & (pref_freqs < 30)) if len(pref_freqs) > 0 else 0
    high_band_pct = 100.0 * np.mean(pref_freqs >= 30) if len(pref_freqs) > 0 else 0

    print("\n" + "=" * 65)
    print("[STRF Permutation Test & Population Summary]")
    print(f"  • Total Active Neurons Evaluated : {len(active_neuron_records)} / {num_neurons}")
    print(f"  • Optimal Tuned Neuron           : #{best_neuron_idx}")
    print(f"  • #{best_neuron_idx} Modulation Score       : {best_modulation_score:.3f} (Null Mean: {np.mean(best_unit_null):.3f}±{np.std(best_unit_null):.3f}, p = {best_p_val:.4f})")
    print(f"  • Population Real Score          : {np.mean(real_mod_scores):.3f} ± {np.std(real_mod_scores):.3f}")
    print(f"  • Population Shuffle Null        : {np.mean(null_mod_scores):.3f} ± {np.std(null_mod_scores):.3f} (95th={null_95_thresh:.3f}, 99th={null_99_thresh:.3f})")
    print(f"  • Significantly Tuned Units (p<0.01) : {sig_count} / {len(active_neuron_records)} ({sig_pct:.1f}%)")
    print(f"  • Preferred Freq Distribution    : Low(0-14): {low_band_pct:.1f}% | Mid(15-29): {mid_band_pct:.1f}% | High(30-39): {high_band_pct:.1f}%")
    print(f"  • Mean Causal Peak Latency       : {np.mean(pref_causal_lags_ms):.1f} ms")
    print("=" * 65)

   
    max_abs = np.max(np.abs(best_strf_matrix))
    norm_strf = best_strf_matrix / (max_abs + 1e-8)

    stats_bundle = {
        "real_scores": real_mod_scores,
        "null_scores": null_mod_scores,
        "null_99": null_99_thresh,
        "best_score": best_modulation_score,
        "best_idx": best_neuron_idx,
        "sig_pct": sig_pct,
        "pref_freqs": pref_freqs,
    }

    return norm_strf, best_neuron_idx, tau_lags * 10, stats_bundle


# ================= 4. Plotting and Saving =================
def plot_subfig_b():
    dataset_dir = "./data/speech_commands/SpeechCommands/speech_commands_v0.02"

    features_tensor = load_gsc_samples_and_features(
        data_dir=dataset_dir, max_samples=400
    )
    model = SNN_Model(input_features=120).to(device)
    spikes = run_model_and_collect_spikes(
        model, features_tensor, checkpoint_path="best_model_gsc.pth"
    )

    strf_matrix, neuron_id, tau_ms, stats = compute_strf_and_population_stats(
        features_tensor, spikes
    )

    os.makedirs("./figures", exist_ok=True)

    # 1. Main Manuscript Subfigure Fig. 5(b) Heatmap
    fig, ax = plt.subplots(figsize=(2.2, 1.7))
    im = ax.imshow(
        strf_matrix,
        cmap="coolwarm",
        aspect="auto",
        origin="lower",
        extent=[tau_ms[0], tau_ms[-1], 0, 40],
        vmin=-1.0,
        vmax=1.0,
        interpolation="bicubic",
    )
    ax.axvline(0, color="#222222", linestyle="--", linewidth=1.2, alpha=0.9)
    ax.set_xlim(tau_ms[0], tau_ms[-1])
    ax.set_ylim(0, 40)
    ax.set_xlabel("Time Lag (ms)", labelpad=2)
    ax.set_ylabel("Freq. Channel", labelpad=2)
    ax.set_xticks([-40, -20, 0, 20])
    ax.set_yticks([0, 20, 40])
    ax.tick_params(axis="both", which="major", length=3, pad=2)

    divider = make_axes_locatable(ax)
    cax = divider.append_axes("right", size="7%", pad=0.06)
    cbar = plt.colorbar(im, cax=cax)
    cbar.set_ticks([-1.0, 0.0, 1.0])
    cbar.ax.tick_params(labelsize=8, length=2, pad=1)

    plt.tight_layout(pad=0.08)
    plt.savefig("./figures/fig5b_R2.png", dpi=300, bbox_inches="tight", pad_inches=0.01)
    plt.savefig("./figures/fig5b_R2.pdf", bbox_inches="tight", pad_inches=0.01)
    plt.close()

    # 2. Supplementary Population STRF Significance & Preferred Frequency Summary
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(7.2, 2.6))

    bins_mod = np.linspace(0, max(np.max(stats["real_scores"]), stats["best_score"]) * 1.05, 35)
    ax1.hist(
        stats["null_scores"],
        bins=bins_mod,
        density=True,
        alpha=0.6,
        color="#7f7f7f",
        label="Shuffle Null",
    )
    ax1.hist(
        stats["real_scores"],
        bins=bins_mod,
        density=True,
        alpha=0.65,
        color="#1f77b4",
        label="Real Population",
    )
    ax1.axvline(
        stats["null_99"],
        color="#d62728",
        linestyle="--",
        linewidth=1.3,
        label=f"99th Null ({stats['null_99']:.2f})",
    )
    ax1.axvline(
        stats["best_score"],
        color="#2ca02c",
        linestyle="-.",
        linewidth=1.4,
        label=f"Unit #{stats['best_idx']} ({stats['best_score']:.2f})",
    )
    ax1.set_xlabel("STRF Modulation Score")
    ax1.set_ylabel("Density")
    ax1.set_title(f"(a) Significance Test ({stats['sig_pct']:.1f}% $p<0.01$)",fontsize=10)
    ax1.legend(fontsize=8, loc="upper right", frameon=True)

    
    ax2.hist(
        stats["pref_freqs"],
        bins=np.arange(0, 41, 2),
        color="#4C72B0",
        alpha=0.85,
        edgecolor="#222222",
        linewidth=0.6,
    )
    ax2.set_xlabel("Preferred Mel-Frequency Channel (0–39)")
    ax2.set_ylabel("Number of Tuned Neurons")
    ax2.set_title("(b) Causal Preferred Frequency Distribution", fontsize=10)
    ax2.set_xlim(0, 40)

    plt.tight_layout(w_pad=1.8)
    plt.savefig("./figures/fig5b_population_summary.png", dpi=300, bbox_inches="tight")
    plt.savefig("./figures/fig5b_population_summary.pdf", bbox_inches="tight")
    plt.close()

    print("\n[Done] Both Fig. 5(b) and Response Population Summary saved to ./figures/")


if __name__ == "__main__":
    plot_subfig_b()