"""
Baustein 4b: Erweiterte Portfolio-Features

Liest die Basis-Features aus Baustein 1-4 und ergänzt sie um:
  - Momentum 5d und 10d (kürzere Fenster)
  - Markt-Regime (Portfoliowert / 50-Tage-MA)

Voraussetzung: baustein_1_bis_4.py muss vorher gelaufen sein.
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt


# Daten laden (CSVs aus Baustein 1-4)
print("Lade gespeicherte Daten...")
kurse = pd.read_csv("dax_kurse.csv", index_col=0, parse_dates=True)
renditen = pd.read_csv("dax_renditen.csv", index_col=0, parse_dates=True)
features = pd.read_csv("portfolio_features.csv", index_col=0, parse_dates=True)
features = features.drop(columns=["hhi"], errors="ignore")


n_aktien = kurse.shape[1]
print(f"Geladen: {n_aktien} Aktien, {len(kurse)} Handelstage")


# --- Momentum 5d und 10d (kompoundiert, konsistent zur Backtest-Engine) ---
portfolio_rendite = features["portfolio_rendite"]

features["momentum_5d"]  = (1 + portfolio_rendite).rolling(5).apply(np.prod, raw=True) - 1
features["momentum_10d"] = (1 + portfolio_rendite).rolling(10).apply(np.prod, raw=True) - 1

print(f"\nMomentum  5d: Mittelwert {features['momentum_5d'].mean():.4f}")
print(f"Momentum 10d: Mittelwert {features['momentum_10d'].mean():.4f}")
print(f"Momentum 20d: Mittelwert {features['momentum_20d'].mean():.4f}")


# --- Markt-Regime: Portfoliowert relativ zum 50-Tage-Mittelwert ---
# > 1 = bullish (über 50d-MA), < 1 = bearish (unter 50d-MA)
# Im Backtest wird dieses Feature dynamisch aus dem aktiven Tree-Portfolio
# neu berechnet; hier dient es nur als statische Diagnose-Reihe.
portfolio_wert = features["portfolio_wert"]
ma_50 = portfolio_wert.rolling(window=50).mean()
features["markt_regime"] = portfolio_wert / ma_50

anteil_bullish = (features["markt_regime"] > 1.0).mean()
print(f"\nMarkt-Regime: {anteil_bullish*100:.1f}% Tage bullish, "
      f"{(1-anteil_bullish)*100:.1f}% bearish")


# --- NaN-Zeilen wegen rolling windows entfernen, dann speichern ---
features = features.dropna()

alle_features = ["momentum_5d", "momentum_10d", "momentum_20d",
                 "volatilitaet_20d", "drawdown", "markt_regime"]

print(f"\nFeature-Tabelle: {len(features)} Zeilen, {len(alle_features)} Features")
print(features[alle_features].describe().round(4))

# Train/Test-Split nur als Sanity-Check (Backtester macht den Split selbst)
features_train = features[features.index < "2020-01-01"]
features_test  = features[features.index >= "2020-01-01"]
print(f"\nTraining: {len(features_train)} Tage | Test: {len(features_test)} Tage")

features.to_csv("portfolio_features.csv")
print("\nErweiterte Feature-Tabelle gespeichert.")


# --- Visualisierung als Sanity-Check ---
fig, axes = plt.subplots(6, 1, figsize=(14, 14), sharex=True)

axes[0].plot(features["portfolio_wert"], color="steelblue", linewidth=0.8)
axes[0].set_ylabel("Portfoliowert")
axes[0].set_title("DAX 1/N-Portfolio: alle Features")

axes[1].plot(features["momentum_5d"], color="lightgreen", linewidth=0.5, label="5d")
axes[1].plot(features["momentum_10d"], color="green", linewidth=0.5, label="10d")
axes[1].plot(features["momentum_20d"], color="darkgreen", linewidth=0.5, label="20d")
axes[1].axhline(y=0, color="gray", linestyle="--", linewidth=0.5)
axes[1].set_ylabel("Momentum")
axes[1].legend()

axes[2].plot(features["volatilitaet_20d"], color="orange", linewidth=0.5)
axes[2].set_ylabel("Volatilitaet 20d")

axes[3].fill_between(features.index, features["drawdown"], 0, color="red", alpha=0.3)
axes[3].set_ylabel("Drawdown")

axes[4].plot(features["markt_regime"], color="teal", linewidth=0.5)
axes[4].axhline(y=1.0, color="gray", linestyle="--", linewidth=0.5)
axes[4].set_ylabel("Markt-Regime")

axes[5].set_visible(False)  # ungenutzt

plt.tight_layout()
plt.savefig("alle_features.png", dpi=150)
plt.show()
print("Grafik gespeichert: alle_features.png")