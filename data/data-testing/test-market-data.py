import lseg.data as ld

ld.open_session("desktop.workspace")

rics = ["NVDA.O", "2330.TW", "000660.KS", "ASML.O"]

fields = {
    "Closing Price": "TR.PriceClose",
    "Daily Total Return": "TR.TotalReturn1D",
    "Market Cap": "TR.CompanyMarketCap",
    "Historical PE": "TR.HistPE",
}

try:
    for name, field in fields.items():
        print(f"\n{'=' * 60}")
        print(f"Testing {name} ({field})")
        print("=" * 60)

        try:
            df = ld.get_data(
                universe=rics,
                fields=[f"{field}.date", field],
                parameters={
                    "SDate": "2015-01-01",
                    "EDate": "2015-01-31",
                    "Frq": "D",
                }
            )

            print(df.head(10).to_string(index=False))

            print("\nNon-null observations per company:")
            print(df.groupby("Instrument").count())

            print(f"\nTotal rows: {len(df)}")
            print("\nMissing values:")
            print(df.isna().sum())

        except Exception as e:
            print(f"ERROR: {e}")

finally:
    ld.close_session()