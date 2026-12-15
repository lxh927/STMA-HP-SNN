import os

os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"

import warnings
import h5py
import matplotlib.pyplot as plt
import numpy as np
import torch

warnings.filterwarnings("ignore")

plt.rcParams.update(
    {
        "font.family": "sans-serif",
        "font.sans-serif": ["DejaVu Sans", "Arial", "Helvetica"],
        "axes.edgecolor": "#333333",
        "axes.linewidth": 1.0,
        "axes.titlesize": 11,
        "axes.labelsize": 11,
        "xtick.labelsize": 10,
        "ytick.labelsize": 10,
        "figure.dpi": 300,
    }
)

def load_shd_stm_parameters(checkpoint_path="best_model_shd.pth"):
    tau_rec = 150.0
    tau_fac = 50.0
    U = 0.2

    if os.path.exists(checkpoint_path):
        try:
            checkpoint = torch.load(
                checkpoint_path, map_location="cpu", weights_only=False
            )
            state_dict = (
                checkpoint["model_state_dict"]
                if "model_state_dict" in checkpoint
                else checkpoint
            )
            for key in ["stm_tau_rec2", "stm_tau_rec1"]:
                if key in state_dict:
                    tau_rec = state_dict[key].item()
                    break
            for key in ["stm_tau_fac2", "stm_tau_fac1"]:
                if key in state_dict:
                    tau_fac = state_dict[key].item()
                    break
            for key in ["stm_U2", "stm_U1"]:
                if key in state_dict:
                    U = state_dict[key].item()
                    break
            U = float(np.clip(U, 0.1, 1.0))
            tau_rec = max(tau_rec, 1.0)
            tau_fac = max(tau_fac, 1.0)
        except Exception:
            pass
    return tau_rec, tau_fac, U

def load_shd_test_features(
    file_path="./data/shd_test.h5", max_samples=400, time_steps=100, input_dim=350
):
    all_features = []
    with h5py.File(file_path, "r") as f:
        total_samples = min(len(f["labels"]), max_samples)
        for idx in range(total_samples):
            times = np.array(f["spikes/times"][idx])
            units = np.array(f["spikes/units"][idx])

            spike_tensor = torch.zeros((time_steps, input_dim))
            if len(times) > 0:
                t_bins = (times * time_steps).astype(np.int64)
                t_bins = np.clip(t_bins, 0, time_steps - 1)
                u_bins = (units // 2).astype(np.int64)
                u_bins = np.clip(u_bins, 0, input_dim - 1)
                spike_tensor[t_bins, u_bins] = 1.0

            spike_shift = torch.cat(
                [torch.zeros((1, input_dim)), spike_tensor[:-1, :]], dim=0
            )
            onset = (spike_tensor - spike_shift).clamp(min=0)
            offset = (spike_shift - spike_tensor).clamp(min=0)

            # [100, 1050]: 0~349 Raw, 350~699 Onset, 700~1049 Offset
            combined = torch.cat([spike_tensor, onset, offset], dim=1)
            all_features.append(combined)

    return torch.stack(all_features, dim=0)

def compute_event_triggered_stm(features, tau_rec, tau_fac, U, dt=1.0):
    N_samples, T, total_channels = features.shape

    k_rec = np.exp(-dt / tau_rec)
    k_fac = np.exp(-dt / tau_fac)

    R = np.ones((N_samples, total_channels), dtype=np.float32)
    f = np.full((N_samples, total_channels), U, dtype=np.float32)
    features_np = features.numpy()

    R_spikes = [[], [], []]  # 0: Raw, 1: Onset, 2: Offset
    f_spikes = [[], [], []]
    # Accumulate per-utterance sums and counts for across-utterance SD
    utt_R = np.zeros((3, N_samples))
    utt_f = np.zeros((3, N_samples))
    utt_rf = np.zeros((3, N_samples))
    utt_cnt = np.zeros((3, N_samples))

    for t in range(T):
        s = features_np[:, t, :]  # [N_samples, 1050]

        for i, (start, end) in enumerate([(0, 350), (350, 700), (700, 1050)]):
            mask = s[:, start:end] > 0.5
            if np.any(mask):
                R_spikes[i].extend(R[:, start:end][mask].tolist())
                f_spikes[i].extend(f[:, start:end][mask].tolist())
                utt_R[i] += (R[:, start:end] * mask).sum(axis=1)
                utt_f[i] += (f[:, start:end] * mask).sum(axis=1)
                utt_rf[i] += (R[:, start:end] * f[:, start:end] * mask).sum(axis=1)
                utt_cnt[i] += mask.sum(axis=1)

        # Standard Tsodyks-Markram update
        f = f * k_fac + U * (1.0 - k_fac) + U * (1.0 - f) * s
        R = R * k_rec + (1.0 - k_rec) - f * R * s

    results = {}
    groups = ["Raw", "Onset", "Offset"]
    for i, g in enumerate(groups):
        if len(R_spikes[i]) == 0:
            raise ValueError(f"No spike events detected in {g} channels.")

        r_arr = np.array(R_spikes[i])
        f_arr = np.array(f_spikes[i])
        rf_arr = r_arr * f_arr

        # Compute across-utterance standard deviation (without arbitrary scaling)
        valid = utt_cnt[i] > 0
        r_sd = float(np.std(utt_R[i, valid] / utt_cnt[i, valid], ddof=1))
        f_sd = float(np.std(utt_f[i, valid] / utt_cnt[i, valid], ddof=1))
        rf_sd = float(np.std(utt_rf[i, valid] / utt_cnt[i, valid], ddof=1))

        results[g] = (
            np.mean(r_arr), r_sd,
            np.mean(f_arr), f_sd,
            np.mean(rf_arr), rf_sd,
        )

    print("\n[Event-Triggered STM Statistics at Spike Arrival]:")
    for g, (r_m, r_s, f_m, f_s, rf_m, rf_s) in results.items():
        print(
            f"  • {g:<6}: R = {r_m:.3f}±{r_s:.3f} | "
            f"f = {f_m:.3f}±{f_s:.3f} | "
            f"R·f (Efficacy) = {rf_m:.3f}±{rf_s:.3f}"
        )

    ratio_on = results["Onset"][4] / (results["Raw"][4] + 1e-8)
    ratio_off = results["Offset"][4] / (results["Raw"][4] + 1e-8)
    print(f"  • Efficacy Ratio: Onset/Raw = {ratio_on:.2f}x, Offset/Raw = {ratio_off:.2f}x")

    return results


# ================= 4. 绘图 (新增 R·f 三柱并排) =================
def plot_subfig_d():
    tau_rec, tau_fac, U = load_shd_stm_parameters("best_model_shd.pth")
    features = load_shd_test_features(
        file_path="./data/shd_test.h5", max_samples=400
    )
    stats = compute_event_triggered_stm(features, tau_rec, tau_fac, U)
    fig, ax = plt.subplots(figsize=(2.2, 1.7))

    groups = ["Raw", "Onset", "Offset"]
    x = np.arange(len(groups))
    width = 0.25 

    R_means = [stats[g][0] for g in groups]
    R_stds = [stats[g][1] for g in groups]
    f_means = [stats[g][2] for g in groups]
    f_stds = [stats[g][3] for g in groups]
    rf_means = [stats[g][4] for g in groups]
    rf_stds = [stats[g][5] for g in groups]

    # 1. R (Resource) - 蓝
    ax.bar(
        x - width,
        R_means,
        width,
        yerr=R_stds,
        capsize=1.8,
        label=r"$R$ (Resource)",
        color="#4C72B0",
        alpha=0.9,
        edgecolor="#222222",
        linewidth=0.6,
        error_kw={"elinewidth": 0.5},
    )

    # 2. f (Utilization) - 
    ax.bar(
        x,
        f_means,
        width,
        yerr=f_stds,
        capsize=1.8,
        label=r"$f$ (Utilization)",
        color="#DD8452",
        alpha=0.9,
        edgecolor="#222222",
        linewidth=0.6,
        error_kw={"elinewidth": 0.5},
    )

    # 3. R·f (Effective Efficacy) - 
    ax.bar(
        x + width,
        rf_means,
        width,
        yerr=rf_stds,
        capsize=1.8,
        label=r"$R\cdot f$ (Efficacy)",
        color="#55A868",
        alpha=0.9,
        edgecolor="#222222",
        linewidth=0.6,
        error_kw={"elinewidth": 0.5},
    )

    # 留出右上角图例空间
    ax.set_ylim(0, 1.12)
    ax.set_ylabel("Synaptic State", labelpad=2)

    ax.set_xticks(x)
    ax.set_xticklabels(groups)
    ax.set_yticks([0.0, 0.5, 1.0])
    ax.tick_params(axis="both", which="major", length=3, pad=2)

    ax.legend(
        loc="upper right",
        fontsize=7.5,
        frameon=True,
        facecolor="none",
        edgecolor="#cccccc",
        borderpad=0.2,
        handlelength=1.1,
        labelspacing=0.15,
    )

    plt.tight_layout(pad=0.08)

    os.makedirs("./figures", exist_ok=True)
    png_path = "./figures/fig5d.png"
    pdf_path = "./figures/fig5d.pdf"

    plt.savefig(png_path, dpi=300, bbox_inches="tight", pad_inches=0.01)
    plt.savefig(pdf_path, bbox_inches="tight", pad_inches=0.01)
    plt.close()

    print(f"\n[Done] Calibrated Subfigure (d) with R·f saved to: {png_path}")


if __name__ == "__main__":
    plot_subfig_d()