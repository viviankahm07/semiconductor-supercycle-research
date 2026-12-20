import pandas as pd

df = pd.read_csv("data/raw/fundamentals_master.csv")

tel = df[df["ric"] == "8035.T"]

print(tel[
    ["fiscal_period_end", "capex_usd"]
].to_string(index=False))