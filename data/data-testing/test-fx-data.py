import lseg.data as ld

ld.open_session("desktop.workspace")

pairs = {
    "KRW=": "USD/KRW",
    "TWD=": "USD/TWD",
    "JPY=": "USD/JPY",
    "CNY=": "USD/CNY",
}

try:
    for ric, pair in pairs.items():
        print(f"\n{'=' * 60}")
        print(f"Testing {pair} ({ric})")
        print("=" * 60)

        try:
            df = ld.get_history(
                universe=[ric],
                fields=["BID", "ASK"],
                interval="1D",
                start="2015-01-01",
                end="2015-01-31"
            )

            print(df.head(10))
            print(f"\nTotal rows: {len(df)}")

            print("\nNon-null observations:")
            print(df.count())

            print("\nMissing values:")
            print(df.isna().sum())

        except Exception as e:
            print(f"ERROR: {e}")

finally:
    ld.close_session()