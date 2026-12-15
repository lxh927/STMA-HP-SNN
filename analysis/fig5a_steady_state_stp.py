import os

os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"

import matplotlib.pyplot as plt
import numpy as np
import torch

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
        "legend.fontsize": 9.5,
        "legend.frameon": True,
        "legend.framealpha": 0.85,
        "legend.edgecolor": "none",
        "figure.dpi": 300,
    }
)


def load_stp_parameters(checkpoint_path="best_model_gsc.pth"):
    tau_rec_init = 150.0  # ms
    tau_fac_init = 50.0  # ms
    U_init = 0.2

    tau_rec_opt = None
    tau_fac_opt = None
    U_opt = None

    if os.path.exists(checkpoint_path):
        try:
            print(f"[Info] Loading learned parameters from {checkpoint_path}...")
            checkpoint = torch.load(
                checkpoint_path, map_location="cpu", weights_only=False
            )
            state_dict = (
                checkpoint["model_state_dict"]
                if "model_state_dict" in checkpoint
                else checkpoint
            )

            # Extract inter-layer STM parameters (Layer 2)
            if "stm_tau_rec2" in state_dict:
                tau_rec_opt = state_dict["stm_tau_rec2"].item()
            if "stm_tau_fac2" in state_dict:
                tau_fac_opt = state_dict["stm_tau_fac2"].item()
            if "stm_U2" in state_dict:
                U_opt = state_dict["stm_U2"].item()

            print(
                f"[Extracted Raw] tau_rec={tau_rec_opt:.2f} ms, tau_fac={tau_fac_opt:.2f} ms, U={U_opt:.3f}"
            )

            U_opt = float(np.clip(U_opt, 0.1, 1.0))
            tau_rec_opt = max(tau_rec_opt, 1.0)
            tau_fac_opt = max(tau_fac_opt, 1.0)

            print(
                f"[Physical Effective] tau_rec={tau_rec_opt:.2f} ms, tau_fac={tau_fac_opt:.2f} ms, U={U_opt:.3f}"
            )

        except Exception as e:
            print(f"[Warning] Failed to load checkpoint: {e}")

    if tau_rec_opt is None:
        print("[Info] Using fallback values...")
        tau_rec_opt, tau_fac_opt, U_opt = 147.40, 47.45, 0.10

    return (tau_rec_init, tau_fac_init, U_init), (tau_rec_opt, tau_fac_opt, U_opt)


def compute_steady_state_curve(tau_rec, tau_fac, U, freqs):
    # Convert simulation steps to physical seconds (1 step = 10 ms = 0.01 s)
    tau_rec_s = tau_rec * 0.01
    tau_fac_s = tau_fac * 0.01

    # Steady-state utilization f_inf and available resources R_inf
    f_inf = (U + freqs * tau_fac_s * U) / (1.0 + freqs * tau_fac_s * U)
    R_inf = 1.0 / (1.0 + freqs * tau_rec_s * f_inf)

    E_inf = R_inf * f_inf
    return E_inf


def plot_subfig_a():
    params_init, params_opt = load_stp_parameters("best_model_gsc.pth")

    freqs = np.linspace(0, 10, 200)
    E_init = compute_steady_state_curve(*params_init, freqs)
    E_opt = compute_steady_state_curve(*params_opt, freqs)

    fig, ax = plt.subplots(figsize=(2.2, 1.7))

    ax.plot(
        freqs,
        E_init,
        linestyle="--",
        color="#7f7f7f",
        linewidth=1.1,
        label="Initial",
    )
    ax.plot(
        freqs,
        E_opt,
        linestyle="-",
        color="#1f77b4",
        linewidth=1.3,
        label="Learned",
    )

    ax.fill_between(freqs, E_opt, color="#1f77b4", alpha=0.12)

    ax.set_xlim(0, 10)
    ax.set_ylim(0, 0.22)

    ax.set_xlabel("Frequency (Hz)", labelpad=2)
    ax.set_ylabel("Synaptic Efficacy", labelpad=2)

    ax.set_xticks([0, 5, 10])
    ax.tick_params(axis="both", which="major", length=3, pad=2)

    ax.legend(
        loc="upper right",
        handlelength=1.4,
        borderpad=0.25,
        labelspacing=0.2,
        frameon=True,
        edgecolor="#cccccc",
    )

    plt.tight_layout(pad=0.08)

    os.makedirs("./figures", exist_ok=True)
    png_path = "./figures/fig5a.png"
    pdf_path = "./figures/fig5a.pdf"

    plt.savefig(png_path, dpi=300, bbox_inches="tight", pad_inches=0.01)
    plt.savefig(pdf_path, bbox_inches="tight", pad_inches=0.01)
    plt.close()

    print(f"[Done] Subfigure (a) successfully saved to:")
    print(f"  - PNG: {png_path}")
    print(f"  - PDF: {pdf_path}")


if __name__ == "__main__":
    plot_subfig_a()