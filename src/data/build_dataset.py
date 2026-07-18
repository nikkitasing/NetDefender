from src.data.ingest import find_raw_csv_files, load_raw_flows
from src.data.preprocess import basic_cleaning, simple_binary_label, save_processed_dataset
from src.features.features import add_simple_rate_features


def main() -> None:
    csvs = find_raw_csv_files()
    df = load_raw_flows(csvs)
    df = basic_cleaning(df)
    df = simple_binary_label(df)
    df = add_simple_rate_features(df)
    save_processed_dataset(df)


if __name__ == "__main__":
    main()
