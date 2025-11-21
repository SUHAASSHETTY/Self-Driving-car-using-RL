import yaml
from pathlib import Path

def load_config(path="configs/config.yaml"):
    p = Path(path)
    if not p.exists():
        raise FileNotFoundError(f"Config file not found: {path}")
    with open(p, "r") as f:
        return yaml.safe_load(f)
