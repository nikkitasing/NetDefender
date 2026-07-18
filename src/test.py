import pandas as pd

df = pd.read_parquet("data_processed/cicids2017_basic.parquet")
row = df.iloc[0]              # pick first flow (can change index)
payload = row.to_dict()
payload.pop("binary_label", None)  # remove label for prediction
print(payload)
