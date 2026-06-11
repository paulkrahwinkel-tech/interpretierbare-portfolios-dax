"""
Baustein 4c: Aktien-Level-Features

Berechnet pro Aktie (nicht pro Portfolio):
  - 5d-Momentum   -> Sortier-Input fuer Aktion 7 (Reversal)
  - 20d-Momentum  -> Sortier-Input fuer Aktion 5 (Momentum Tilt)
  - 20d-Volatilitaet (annualisiert) -> Sortier-Input fuer Aktion 4 (Defensive Rotation)

Voraussetzung: dax_renditen.csv muss existieren (Baustein 1-4).
"""

import pandas as pd
import numpy as np


# Daten laden
print("Lade gespeicherte Renditen...")
renditen = pd.read_csv("dax_renditen.csv", index_col=0, parse_dates=True)
print(f"Geladen: {renditen.shape[0]} Tage x {renditen.shape[1]} Aktien")


# --- Aktien-Momentum: rolling().sum() ueber 5 bzw. 20 Tage ---
# (Summe statt Produkt, weil die Werte nur zur Top-5/Bottom-5-Sortierung
#  in den Tilt-Aktionen verwendet werden -- die Reihenfolge ist robust.)
momentum_5d  = renditen.rolling(window=5).sum().dropna()
momentum_20d = renditen.rolling(window=20).sum().dropna()
print(f"\n5d-Momentum:  {momentum_5d.shape[0]} Tage x {momentum_5d.shape[1]} Aktien")
print(f"20d-Momentum: {momentum_20d.shape[0]} Tage x {momentum_20d.shape[1]} Aktien")


# --- 20d-Volatilitaet (annualisiert) ---
volatilitaet_20d = (renditen.rolling(window=20).std() * np.sqrt(252)).dropna()
print(f"20d-Volatilitaet: {volatilitaet_20d.shape[0]} Tage x {volatilitaet_20d.shape[1]} Aktien")


# --- Plausibilitaetscheck: SAP an zwei charakteristischen Tagen ---
print("\nPlausibilitaetscheck (SAP):")
for datum, label in [("2020-03-20", "Corona-Crash"), ("2021-06-30", "ruhige Phase")]:
    print(f"  {datum} ({label}):")
    print(f"    20d-Momentum:    {momentum_20d.loc[datum, 'SAP.DE']:+.4f}")
    print(f"    20d-Volatilitaet: {volatilitaet_20d.loc[datum, 'SAP.DE']:.4f}")


# --- Speichern ---
momentum_5d.to_csv("aktien_momentum_5d.csv")
momentum_20d.to_csv("aktien_momentum_20d.csv")
volatilitaet_20d.to_csv("aktien_volatilitaet_20d.csv")
print("\nGespeichert: aktien_momentum_5d.csv, aktien_momentum_20d.csv, aktien_volatilitaet_20d.csv")