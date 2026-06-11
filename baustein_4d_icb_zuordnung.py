"""
Baustein 4d: ICB-Sektor-Zuordnung

Statische Zuordnung Ticker -> Sektor, basiert auf der ICB-Methodology
(FTSE Russell 2024) und den Geschaeftsberichten der Einzelunternehmen.

Zwei Zusammenlegungen wegen begrenztem Universum:
  - Industrials + Basic Materials -> "Industrials & Materials"
  - Technology + Telecommunications -> "TMT"
Ziel der Zusammenlegung: jeder Sektor hat mind. 2 Aktien, damit
Aktion 6 (Segment-Tilt) keine Ein-Aktien-Sektoren bekommt.

Voraussetzung: dax_kurse.csv muss existieren (Baustein 1-4).
"""

import pandas as pd


# --- Manuelle Zuordnung (siehe Kap. 3 der Arbeit) ---
icb_zuordnung = {
    # Financials (4)
    "ALV.DE":  "Financials",
    "DB1.DE":  "Financials",
    "DBK.DE":  "Financials",
    "MUV2.DE": "Financials",

    # Consumer Discretionary (5)
    "ADS.DE":  "Consumer Discretionary",
    "BMW.DE":  "Consumer Discretionary",
    "CON.DE":  "Consumer Discretionary",
    "LHA.DE":  "Consumer Discretionary",
    "VOW3.DE": "Consumer Discretionary",

    # Health Care (4)
    "BAYN.DE": "Health Care",
    "FME.DE":  "Health Care",
    "FRE.DE":  "Health Care",
    "MRK.DE":  "Health Care",

    # Industrials & Materials (3) -- Zusammenlegung
    "BAS.DE":  "Industrials & Materials",
    "HEI.DE":  "Industrials & Materials",
    "SIE.DE":  "Industrials & Materials",

    # TMT (3) -- Zusammenlegung Technology + Telecommunications
    "DTE.DE":  "TMT",
    "IFX.DE":  "TMT",
    "SAP.DE":  "TMT",

    # Consumer Staples (2)
    "BEI.DE":  "Consumer Staples",
    "HEN3.DE": "Consumer Staples",

    # Utilities (2)
    "EOAN.DE": "Utilities",
    "RWE.DE":  "Utilities",
}


# --- Konsistenzcheck: passen Datensatz und Zuordnung? ---
kurse = pd.read_csv("dax_kurse.csv", index_col=0, parse_dates=True, nrows=1)
aktien_im_datensatz = set(kurse.columns)
aktien_in_zuordnung = set(icb_zuordnung.keys())

fehlend_in_zuordnung = aktien_im_datensatz - aktien_in_zuordnung
fehlend_im_datensatz = aktien_in_zuordnung - aktien_im_datensatz

if fehlend_in_zuordnung:
    print(f"WARNUNG: nicht zugeordnet: {fehlend_in_zuordnung}")
elif fehlend_im_datensatz:
    print(f"WARNUNG: nicht im Datensatz: {fehlend_im_datensatz}")
else:
    print(f"OK: Alle {len(aktien_im_datensatz)} Aktien sind zugeordnet.")


# --- Zuordnung als DataFrame, sortiert ---
zuordnung_df = (
    pd.DataFrame(list(icb_zuordnung.items()), columns=["Ticker", "Sektor"])
      .sort_values(["Sektor", "Ticker"])
      .reset_index(drop=True)
)

print("\nICB-Zuordnung:")
print(zuordnung_df.to_string(index=False))


# --- Sektor-Uebersicht ---
sektor_groessen = zuordnung_df["Sektor"].value_counts()

print("\nSektor-Uebersicht:")
for sektor, anzahl in sektor_groessen.items():
    aktien = zuordnung_df[zuordnung_df["Sektor"] == sektor]["Ticker"].tolist()
    print(f"  {sektor:28s} ({anzahl}): {', '.join(aktien)}")

print(f"\nSumme: {len(zuordnung_df)} Aktien in {len(sektor_groessen)} Sektoren")


# --- Speichern ---
zuordnung_df.to_csv("icb_zuordnung.csv", index=False)
print("\nGespeichert: icb_zuordnung.csv")