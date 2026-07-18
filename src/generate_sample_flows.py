from pathlib import Path

import pandas as pd

from src.utils.config import DATA_PROCESSED_DIR


def main() -> None:
    source = DATA_PROCESSED_DIR / "cicids2017_basic.parquet"
    if not source.exists():
        raise FileNotFoundError(
            f"Processed dataset not found at {source}. Run 'python -m src.data.build_dataset' first."
        )

    df = pd.read_parquet(source)

    if "binary_label" not in df.columns:
        raise ValueError("Column 'binary_label' not found in processed dataset.")

    benign_row = df[df["binary_label"] == 0].iloc[0]
    attack_row = df[df["binary_label"] == 1].iloc[0]

    benign_payload = benign_row.drop(labels=["binary_label"]).to_dict()
    attack_payload = attack_row.drop(labels=["binary_label"]).to_dict()

    outputs_dir = Path("outputs")
    outputs_dir.mkdir(exist_ok=True)

    benign_path = outputs_dir / "sample_benign_flow.json"
    attack_path = outputs_dir / "sample_attack_flow.json"

    pd.Series(benign_payload).to_json(benign_path, indent=2)
    pd.Series(attack_payload).to_json(attack_path, indent=2)

    print(f"Saved benign sample to {benign_path}")
    print(f"Saved attack sample to {attack_path}")


if __name__ == "__main__":
    main()
