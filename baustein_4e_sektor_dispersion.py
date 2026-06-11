"""
Baustein 4e: Sektor-Dispersion als Tree-Feature

Berechnet die Cross-Sectional Dispersion zwischen den 7 ICB-Sektoren
als taegliches Portfolio-Level-Feature. Dient dem Tree als Signal,
ob Aktion 6 (Segment-Tilt) ein verwertbares Sektor-Signal hat:
- niedrige Dispersion -> Sektoren laufen synchron, keine Tilt-Information
- hohe Dispersion -> Sektoren divergieren, Tilt-Signal vorhanden

Referenz: Solnik & Roulet (2000), Dispersion as Cross-Sectional
Correlation, Financial Analysts Journal 56(5), 54-61.

Voraussetzung: Bausteine 1-4 und 4d muessen vorher gelaufen sein.
"""

import pandas as pd
import numpy as np


# Daten laden
print("Lade Renditen und Sektor-Zuordnung...")
renditen  = pd.read_csv("dax_renditen.csv", index_col=0, parse_dates=True)
zuordnung = pd.read_csv("icb_zuordnung.csv")
ticker_zu_sektor = dict(zip(zuordnung["Ticker"], zuordnung["Sektor"]))
print(f"Geladen: {renditen.shape[0]} Tage x {renditen.shape[1]} Aktien, "
      f"{zuordnung['Sektor'].nunique()} Sektoren")


# --- Schritt 1: Taegliche Sektor-Renditen (gleichgewichteter Mittelwert) ---
# Transponieren, nach Sektor gruppieren, Mittelwert, zurueck-transponieren.
sektor_labels = renditen.columns.map(ticker_zu_sektor)
sektor_renditen = renditen.T.groupby(sektor_labels).mean().T
print(f"\nSektor-Renditen: {sektor_renditen.shape[0]} Tage x "
      f"{sektor_renditen.shape[1]} Sektoren")
print("Sektoren:", sektor_renditen.columns.tolist())


# --- Schritt 2: 20d-kumulatives Sektor-Momentum (rolling sum) ---
# Wird sowohl als Input fuer die Dispersion (hier) als auch fuer
# Aktion 6 (Segment-Tilt) verwendet. Sum statt Prod, weil die Werte
# in beiden Faellen nur in monotonen Operationen (Std, idxmax/idxmin)
# verarbeitet werden.
sektor_momentum_20d = sektor_renditen.rolling(window=20).sum()


# --- Schritt 3: Sektor-Cross-Sectional-Dispersion ---
# Pro Tag: Standardabweichung ueber die 7 Sektor-Werte.
# Hoch = Sektoren divergieren, niedrig = laufen synchron.
sektor_dispersion_20d = sektor_momentum_20d.std(axis=1).dropna()
print(f"Sektor-Dispersion: {len(sektor_dispersion_20d)} Tage")


# --- Plausibilitaetscheck ---
print("\nPlausibilitaetscheck:")
for datum, label in [("2020-03-20", "Corona-Crash"), ("2021-06-30", "ruhig")]:
    print(f"\n  {datum} ({label}):")
    print(f"    Dispersion: {sektor_dispersion_20d.loc[datum]:.4f}")
    if label == "Corona-Crash":
        print(f"    Sektor-Momentums (sortiert):")
        for sektor, wert in sektor_momentum_20d.loc[datum].sort_values().items():
            print(f"      {sektor:28s}: {wert:+.4f}")

print(f"\nStatistik ueber {len(sektor_dispersion_20d)} Tage:")
print(f"  Mittelwert: {sektor_dispersion_20d.mean():.4f}")
print(f"  Median:     {sektor_dispersion_20d.median():.4f}")
print(f"  Min/Max:    {sektor_dispersion_20d.min():.4f} / {sektor_dispersion_20d.max():.4f}")


# --- In portfolio_features.csv einfuegen ---
features = pd.read_csv("portfolio_features.csv", index_col=0, parse_dates=True)
features["sektor_dispersion_20d"] = sektor_dispersion_20d
features = features.dropna()  # entfernt Zeilen, in denen Dispersion NaN war
print(f"\nFeatures-Tabelle: {features.shape} ({len(features.columns)} Features)")
features.to_csv("portfolio_features.csv")

# --- Sektor-Renditen separat speichern (Input fuer Aktion 6) ---
sektor_renditen.to_csv("sektor_renditen.csv")

print("\nGespeichert:")
print("  - portfolio_features.csv (erweitert um sektor_dispersion_20d)")
print("  - sektor_renditen.csv (taegliche Sektor-Renditen, fuer Aktion 6)")