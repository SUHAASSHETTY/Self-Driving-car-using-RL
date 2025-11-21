#!/usr/bin/env bash
set -e

# Activate venv (adjust path if needed)
source venv/bin/activate

# Run trainer
python -m src.trainer.train
