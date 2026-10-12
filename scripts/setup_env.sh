# scripts/setup_env.sh
#!/usr/bin/env bash
set -e
# conda create -y -n eegspeech python=3.10
# conda activate eegspeech

# # Core EEG + ML stack
# pip install mne mne-bids numpy scipy scikit-learn pandas matplotlib
# pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu121
# pip install braindecode==0.7.1
# pip install hydra-core omegaconf rich tqdm seaborn

# Create virtual environment 
python3 -m venv .venv

# Activate it
source .venv/bin/activate

# Upgrade pip
pip install --upgrade pip

# Core EEG + ML stack
pip install mne mne-bids numpy scipy scikit-learn pandas matplotlib seaborn tqdm rich
pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cpu
pip install braindecode==0.7.1
pip install hydra-core omegaconf

# source .venv/bin/activate