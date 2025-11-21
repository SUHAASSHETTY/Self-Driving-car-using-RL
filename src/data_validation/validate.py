import numpy as np
from pathlib import Path

def validate_raw_data(data_dir="data/raw"):
    """
    Validates that raw episode files are readable and in correct format.
    """
    p = Path(data_dir)
    files = list(p.glob("*.npz"))

    if not files:
        print("[VALIDATION] No raw .npz files found in data/raw. (This is OK if not using ingestion.)")
        return

    for f in files:
        try:
            data = np.load(f)
            frames = data["frames"]
            reward = data["reward"]

            if frames.ndim != 4:  # (episode_length, 96, 96, 3)
                raise ValueError(f"Invalid frame shape in {f}: {frames.shape}")

            print(f"[VALIDATION] {f} → OK (Frames: {frames.shape}, Reward: {reward:.2f})")

        except Exception as e:
            print(f"[VALIDATION ERROR] File: {f} — {e}")

if __name__ == "__main__":
    validate_raw_data()
