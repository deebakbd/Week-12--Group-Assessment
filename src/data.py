from pathlib import Path

import numpy as np
import pandas as pd


def create_synthetic_progress_dataset(
    output_path: Path,
    n_rows: int = 600,
    seed: int = 42,
) -> pd.DataFrame:
    """Create a reproducible example dataset for group progress assessment."""
    rng = np.random.default_rng(seed)
    group_ids = np.arange(1, 31)

    data = pd.DataFrame({
        "group_id": np.resize(group_ids, n_rows),
        "tasks_completed": rng.integers(2, 13, n_rows),
        "tasks_assigned": rng.integers(8, 16, n_rows),
        "on_time_tasks": rng.integers(1, 13, n_rows),
        "peer_review_score": rng.normal(7.5, 1.2, n_rows).clip(1, 10),
        "participation_score": rng.normal(7.2, 1.3, n_rows).clip(1, 10),
    })
    data["completion_rate"] = (
        data["tasks_completed"] / data["tasks_assigned"]
    ).clip(0, 1)
    data["on_time_rate"] = (
        data["on_time_tasks"] / data["tasks_assigned"]
    ).clip(0, 1)

    output_path.parent.mkdir(parents=True, exist_ok=True)
    data.to_csv(output_path, index=False)
    return data
