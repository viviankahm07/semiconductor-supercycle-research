import lseg.data as ld

ld.open_session("desktop.workspace")

for ric in ["ASML.AS", "ASML.O"]:
    df = ld.get_data(
        universe=[ric],
        fields=[
            "TR.TotalRevenue.periodenddate",
            "TR.TotalRevenue"
        ],
        parameters={
            "SDate": "2014-01-01",
            "EDate": "2026-12-20",
            "Period": "FQ0",
            "Frq": "FQ",
            "ReportingState": "Orig"
        }
    )

    print(f"\n{ric}: {len(df)} rows")
    print(df.to_string(index=False))

ld.close_session()