import lseg.data as ld

ld.open_session("desktop.workspace")

df = ld.get_data(
    universe=["NVDA.O", "AMD.O"],
    fields=["TR.Revenue"]
)

print(df)