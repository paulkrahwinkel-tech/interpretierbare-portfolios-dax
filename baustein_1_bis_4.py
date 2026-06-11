import pandas as pd
import numpy as np
import yfinance as yf
import matplotlib.pyplot as plt

# === BAUSTEIN 1: Aktienkurse herunterladen ===
dax_tickers = [
    "ADS.DE","ALV.DE","BAS.DE","BAYN.DE","BEI.DE","BMW.DE",
    "CON.DE","1COV.DE","DBK.DE","DB1.DE","LHA.DE","DPW.DE",
    "DTE.DE","EOAN.DE","FRE.DE","FME.DE","HEI.DE","HEN3.DE",
    "IFX.DE","MRK.DE","MUV2.DE","RWE.DE","SAP.DE","SIE.DE",
    "VOW3.DE","VNA.DE"
]

print("Lade Aktienkurse von Yahoo Finance...")
kurse = yf.download(tickers=dax_tickers, start="2010-01-01", end="2025-12-31",
                    auto_adjust=True, progress=True)["Close"]

# Aktien mit zu vielen Luecken entfernen
min_daten = len(kurse) * 0.90
kurse = kurse.dropna(axis=1, thresh=int(min_daten))
kurse = kurse.ffill().dropna()

print(f"\n{kurse.shape[1]} Aktien geladen, {kurse.shape[0]} Handelstage")
print(f"Zeitraum: {kurse.index[0].date()} bis {kurse.index[-1].date()}")

# === BAUSTEIN 2: Taegliche Renditen ===
renditen = kurse.pct_change().dropna()
print(f"Renditen berechnet: {renditen.shape[0]} Tage x {renditen.shape[1]} Aktien")

# === BAUSTEIN 3: Gleichgewichtetes Portfolio (1/N) ===
n_aktien = kurse.shape[1]
gewichte = np.ones(n_aktien) / n_aktien
print(f"Portfolio: {n_aktien} Aktien, je {gewichte[0]*100:.1f}% Gewicht")

# === BAUSTEIN 4: Portfolio-Features berechnen ===
portfolio_rendite = renditen.mean(axis=1)
portfolio_wert = (1 + portfolio_rendite).cumprod()

# Feature 1: Momentum (kumulative Rendite ueber 20 Tage)
momentum_20d = portfolio_rendite.rolling(window=20).sum()

# Feature 2: Volatilitaet (annualisiert, 20-Tage-Fenster)
volatilitaet_20d = portfolio_rendite.rolling(window=20).std() * np.sqrt(252)

# Feature 3: Drawdown (Abstand vom bisherigen Hoechststand)
bisheriges_hoch = portfolio_wert.cummax()
drawdown = (portfolio_wert - bisheriges_hoch) / bisheriges_hoch

# Alles in eine Tabelle
features = pd.DataFrame({
    "portfolio_rendite": portfolio_rendite,
    "portfolio_wert": portfolio_wert,
    "momentum_20d": momentum_20d,
    "volatilitaet_20d": volatilitaet_20d,
    "drawdown": drawdown,
}).dropna()

print(f"\nFeature-Tabelle: {features.shape[0]} Zeilen")
print(features[["momentum_20d","volatilitaet_20d","drawdown"]].describe().round(4))

# === TRAIN/TEST SPLIT ===
split_datum = "2020-01-01"
features_train = features[features.index < split_datum]
features_test = features[features.index >= split_datum]
print(f"\nTraining: {len(features_train)} Tage | Test: {len(features_test)} Tage")

# === GRAFIK ===
fig, axes = plt.subplots(4, 1, figsize=(12, 10), sharex=True)
axes[0].plot(features["portfolio_wert"], color="steelblue", linewidth=0.8)
axes[0].set_ylabel("Portfoliowert")
axes[0].set_title("Gleichgewichtetes DAX-Portfolio (2010-2025)")
axes[1].plot(features["momentum_20d"], color="green", linewidth=0.5)
axes[1].axhline(y=0, color="gray", linestyle="--", linewidth=0.5)
axes[1].set_ylabel("Momentum 20d")
axes[2].plot(features["volatilitaet_20d"], color="orange", linewidth=0.5)
axes[2].set_ylabel("Volatilitaet 20d")
axes[3].fill_between(features.index, features["drawdown"], 0, color="red", alpha=0.3)
axes[3].set_ylabel("Drawdown")
plt.tight_layout()
plt.savefig("portfolio_features.png", dpi=150)
print("\nGrafik gespeichert als portfolio_features.png")
plt.show()

# === DATEN SPEICHERN ===
kurse.to_csv("dax_kurse.csv")
renditen.to_csv("dax_renditen.csv")
features.to_csv("portfolio_features.csv")
print("Daten gespeichert als CSV-Dateien. Fertig!")

