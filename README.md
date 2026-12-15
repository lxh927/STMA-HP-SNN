# STMA-HP-SNN: Robust Hybrid Plasticity Spiking Neural Network for Speech Command Recognition

Official PyTorch implementation of the paper:
**"An Enhanced Hybrid Plasticity Spiking Neural Network with Multi-scale Biological Dynamics for Speech Command Recognition"** (IEEE Transactions on Cognitive and Developmental Systems).

---

## 📁 Repository Structure

```text
STMA-HP-SNN/
├── GSC/                       # Google Speech Commands (GSC v0.2) 35-class tasks
│   ├── main_speech_35class.py # Training & evaluation script on GSC
│   ├── pre_syn_model.py       # Model architecture integrating STM and ALIF
│   └── shared_parameters.py   # Hyperparameter settings for GSC
├── SHD/                       # Spiking Heidelberg Digits (SHD) neuromorphic tasks
│   ├── main_shd_R2.py         # Training with 9:1 internal validation split
│   ├── pre_syn_model.py       # Model architecture for SHD
│   └── shared_parameters.py   # Hyperparameter settings for SHD
├── analysis/                  # Biological interpretability & diagnostics (Fig. 5)
│   ├── fig5a_steady_state_stp.py
│   ├── fig5b_strf_permutation.py
│   ├── fig5c_population_sparsity.py
│   ├── fig5d_event_stm_efficacy.py
│   ├── best_model_gsc.pth     # Checkpoint for GSC visualization
│   └── best_model_shd.pth     # Checkpoint for SHD visualization
├── requirements.txt
└── README.md

🛠️ Installation
git clone https://github.com/YOUR_USERNAME/STMA-HP-SNN.git
cd STMA-HP-SNN
pip install -r requirements.txt


📦 Dataset Preparation
1. Google Speech Commands (GSC v0.2)
Automatic Download: Running GSC/main_speech_35class.py will automatically download and extract the dataset via torchaudio.datasets.SPEECHCOMMANDS into ./data/speech_commands/.
Alternatively, you can manually download GSC v0.2 from the official source: Google Speech Commands Dataset v0.2.
2. Spiking Heidelberg Digits (SHD)
Download the official HDF5 files (shd_train.h5.gz and shd_test.h5.gz) from https://zenkelab.org/datasets/.
Unpack them and place the .h5 files into a data/ directory accessible by the scripts:
STMA-HP-SNN/
└── SHD/
    └── data/
        ├── shd_train.h5
        └── shd_test.h5

🚀 Quick Start
1. Training on Google Speech Commands (GSC v0.2)
    cd GSC
    python main_speech_35class.py --seed 42

2. Training on Spiking Heidelberg Digits (SHD)
    cd SHD
    python main_shd_R2.py --seed 42

3. Reproducing Biological Interpretability Figures (Fig. 5)
    cd analysis
    python fig5a_steady_state_stp.py       # Generates Fig. 5(a)
    python fig5b_strf_permutation.py       # Generates Fig. 5(b) & population summary
    python fig5c_population_sparsity.py    # Generates Fig. 5(c)
    python fig5d_event_stm_efficacy.py     # Generates Fig. 5(d) with R*f efficacy

