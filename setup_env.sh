#!/bin/bash
set -e

cd ~/logit-diff-writeup

# Create conda environment
conda create -n logit-diff python=3.11 -y
conda activate logit-diff

# Install PyTorch with CUDA
pip install torch --index-url https://download.pytorch.org/whl/cu121

# Install remaining dependencies
pip install -r requirements.txt

# Install the project as editable
pip install -e .

echo "Environment setup complete."
