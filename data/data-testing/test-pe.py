import lseg.data as ld

ld.open_session("desktop.workspace")

try:
    for field in ["TR.HistPE", "TR.PE"]:
        try:
            df = ld.get_data(
                universe=["NVDA.O", "AMZN.O", "2330.TW"],
                fields=[f"{field}.date", field],
                parameters={
                    "SDate": "2019-01-01",
                    "EDate": "2019-12-31",
                    "Frq": "M",
                }
            )

            print(f"\n{field}")
            print(df.to_string(index=False))
            print("\nCoverage:")
            print(df.groupby("Instrument").count())

        except Exception as e:
            print(f"Error: {e}")

finally:
    ld.close_session()