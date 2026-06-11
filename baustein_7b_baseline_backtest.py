"""
=============================================================================
Baustein 7b: Baseline-Tree-Backtest mit Performance-Metriken
=============================================================================

Fuehrt den Baseline-Tree durch die Backtest-Engine (Baustein 7) und wertet aus:
  - V_end, CAGR, annualisierte Vola, Sharpe, Max Drawdown
  - Aufgeschluesselt nach: Gesamtzeitraum, In-Sample, Out-of-Sample
  - Vergleich Tree vs. Buy-and-Hold-1/N
  - Aktionsverteilung (gesamt + IS/OOS)

Sharpe-Definition (DeMiguel et al. 2009):
    SR = (mu_daily / sigma_daily) * sqrt(252) ohne risikofreien Zins.

Max Drawdown:
    min_t (V(t) / max_{s<=t} V(s) - 1)

Train/Test-Split: 2020-01-01.
"""

import pandas as pd
import numpy as np

from baustein_7_backtest import backtest
from baseline_tree import baseline_tree
from baustein_5_tree_infrastruktur import AKTIONEN

# =============================================================================
# KONFIGURATION: Sensitivitaets-Parameter
# =============================================================================
# Diese werden an die Backtest-Engine durchgereicht. Fuer die
# Sensitivitaetsanalyse (Kap. 4) hier oben anpassen.
#
#   KAPPA:               Transaktionskosten je 100% einseitiges Volumen
#                        Werte: 0.0 (kostenlos), 0.0005 (Baseline 5bp),
#                               0.01 (Stress-Test 1%)
#   REBALANCE_FREQUENZ:  Anzahl Handelstage zwischen Tree-Evaluierungen
#                        Werte: 1 (taeglich/Baseline), 7 (woechentlich),
#                               30 (monatlich)
KAPPA              = 0.0005
REBALANCE_FREQUENZ = 1

# =============================================================================
# HILFSFUNKTION: Tagesrenditen aus Wertreihe rekonstruieren
# =============================================================================

def renditen_aus_wertreihe(V):
    """
    Rekonstruiert taegliche Renditen aus einer Wertreihe V.

    Annahme: V(0) = 1.0 (Startwert vor dem ersten geloggtem Tag).
    Wir haengen V(0)=1 vorne an und bilden V[t]/V[t-1] - 1.
    Sonst wuerde die erste Rendite verloren gehen.
    """
    V_array = np.concatenate([[1.0], V.values])
    daily_returns = pd.Series(
        V_array[1:] / V_array[:-1] - 1.0,
        index=V.index,
    )
    return daily_returns


# =============================================================================
# HILFSFUNKTION: Performance-Metriken aus Tagesrenditen
# =============================================================================

def berechne_metriken(daily_returns, label=""):
    """
    Berechnet Performance-Metriken aus einer Reihe von Tagesrenditen.

    Funktioniert auf beliebigen Subsets (gesamt, IS, OOS) -- alle Metriken
    sind aus Tagesrenditen ableitbar, ohne Bezug auf Absolut-Zeitpunkte.
    """
    n = len(daily_returns)

    # V_end / V_start = (1+r_1) * (1+r_2) * ... * (1+r_n)
    V_end = float((1 + daily_returns).prod())

    # CAGR: kumulierte Rendite annualisiert
    cagr = V_end ** (252.0 / n) - 1.0

    mu_daily    = daily_returns.mean()
    sigma_daily = daily_returns.std()  # ddof=1 (Stichproben-Std)

    vol_ann = sigma_daily * np.sqrt(252)
    if sigma_daily > 0:
        sharpe = (mu_daily / sigma_daily) * np.sqrt(252)
    else:
        sharpe = float("nan")

    # Max Drawdown auf lokal renormalisierter Wertreihe
    V_local      = (1 + daily_returns).cumprod()
    running_max  = V_local.cummax()
    drawdown     = V_local / running_max - 1
    max_dd       = drawdown.min()

    # V_avg: Mittelwert des Portfolio-Werts ueber den gesamten Zeitraum
    # Oekonomische Begruendung: Bei beliebigem Ausstiegszeitpunkt (sequence-of-
    # returns risk) ist der Durchschnittswert eine bessere Schaetzung des
    # erwarteten Erloeses als der Endwert.
    V_avg = float(V_local.mean())

    return {
        "label":   label,
        "n_tage":  n,
        "V_end":   V_end,
        "V_avg":   V_avg,
        "cagr":    cagr,
        "vol_ann": vol_ann,
        "sharpe":  sharpe,
        "max_dd":  max_dd,
    }


# =============================================================================
# HILFSFUNKTION: Tabellen-Print
# =============================================================================

def print_tabelle(metriken_liste):
    """Druckt eine Liste von Metrik-Dicts als Vergleichstabelle."""
    print(f"{'':<35}{'n_Tage':>9}{'V_end':>9}{'CAGR':>10}{'Vol':>10}"
          f"{'Sharpe':>9}{'MaxDD':>10}")
    print("-" * 92)
    for m in metriken_liste:
        print(f"{m['label']:<35}"
              f"{m['n_tage']:>9d}"
              f"{m['V_end']:>9.4f}"
              f"{m['cagr']:>9.2%} "
              f"{m['vol_ann']:>9.2%} "
              f"{m['sharpe']:>9.3f}"
              f"{m['max_dd']:>9.2%} ")


# =============================================================================
# HAUPTLAUF
# =============================================================================

if __name__ == "__main__":
    print("=" * 60)
    print("Daten laden ...")
    print("=" * 60)

    dax_renditen = pd.read_csv(
        "dax_renditen.csv", index_col=0, parse_dates=True
    )

    aktien_vola  = pd.read_csv(
        "aktien_volatilitaet_20d.csv", index_col=0, parse_dates=True
    )
    aktien_mom20 = pd.read_csv(
        "aktien_momentum_20d.csv",     index_col=0, parse_dates=True
    )
    aktien_mom5  = pd.read_csv(
        "aktien_momentum_5d.csv",      index_col=0, parse_dates=True
    )

    sektor_renditen = pd.read_csv(
        "sektor_renditen.csv", index_col=0, parse_dates=True
    )
    sektor_kumrendite_20d = sektor_renditen.rolling(window=20).sum().dropna()

    zuordnung_df = pd.read_csv("icb_zuordnung.csv")
    icb_zuordnung = dict(zip(zuordnung_df["Ticker"], zuordnung_df["Sektor"]))

    portfolio_features = pd.read_csv(
        "portfolio_features.csv", index_col=0, parse_dates=True
    )
    sektor_dispersion = portfolio_features["sektor_dispersion_20d"]

    zusatzdaten = {
        "aktien_volatilitaet_20d": aktien_vola,
        "aktien_momentum_20d":     aktien_mom20,
        "aktien_momentum_5d":      aktien_mom5,
        "sektor_kumrendite_20d":   sektor_kumrendite_20d,
        "icb_zuordnung":           icb_zuordnung,
    }

    backtest_start = max(dax_renditen.index[0], portfolio_features.index[0])
    backtest_ende  = dax_renditen.index[-1]

    # === Backtest mit Baseline-Tree ===
    print(f"\nBaseline-Tree-Backtest: "
          f"{backtest_start.date()} bis {backtest_ende.date()}")
    print(f"  Transaktionskosten kappa  = {KAPPA:.4f} "
          f"({KAPPA*10000:.0f} bp)")
    print(f"  Rebalance-Frequenz        = {REBALANCE_FREQUENZ} Tag(e)")
    erg = backtest(
        tree=baseline_tree,
        dax_renditen=dax_renditen,
        zusatzdaten=zusatzdaten,
        sektor_dispersion=sektor_dispersion,
        start_datum=backtest_start,
        end_datum=backtest_ende,
        kappa=KAPPA,
        rebalance_frequenz=REBALANCE_FREQUENZ,
    )
    print(f"  {len(erg)} Handelstage simuliert.")

    # === Tagesrenditen rekonstruieren ===
    returns_tree = renditen_aus_wertreihe(erg["V_tree"])
    returns_bh   = renditen_aus_wertreihe(erg["V_bh"])

    # === Split In-Sample / Out-of-Sample ===
    SPLIT = pd.Timestamp("2020-01-01")

    returns_tree_is  = returns_tree.loc[:SPLIT - pd.Timedelta(days=1)]
    returns_tree_oos = returns_tree.loc[SPLIT:]
    returns_bh_is    = returns_bh.loc[:SPLIT - pd.Timedelta(days=1)]
    returns_bh_oos   = returns_bh.loc[SPLIT:]

    # === Performance-Metriken ===
    metriken = [
        berechne_metriken(returns_tree,     "Tree   (gesamt)"),
        berechne_metriken(returns_bh,       "1/N BH (gesamt)"),
        berechne_metriken(returns_tree_is,  "Tree   (IS  2010-2019)"),
        berechne_metriken(returns_bh_is,    "1/N BH (IS  2010-2019)"),
        berechne_metriken(returns_tree_oos, "Tree   (OOS 2020-2025)"),
        berechne_metriken(returns_bh_oos,   "1/N BH (OOS 2020-2025)"),
    ]

    print("\n" + "=" * 92)
    print("PERFORMANCE-METRIKEN")
    print("=" * 92)
    print_tabelle(metriken)

    # === Aktionsverteilung ===
    print("\n" + "=" * 80)
    print("AKTIONSVERTEILUNG (Baseline-Tree, gesamter Zeitraum)")
    print("=" * 80)

    verteilung = erg["aktion"].value_counts().sort_index()
    n_total = len(erg)
    for nr, count in verteilung.items():
        anteil = count / n_total
        name = AKTIONEN[nr]
        print(f"  Aktion {nr}: {count:>5d} Tage ({anteil:>5.1%})  -- {name}")

    nicht_gewaehlt = sorted(set(range(1, 8)) - set(verteilung.index))
    if nicht_gewaehlt:
        print(f"\n  Nicht gewaehlt: Aktionen {nicht_gewaehlt}")
        print(f"  (Erwartung: 2, 5, 7 -- Folge der Tiefe-2-Struktur)")

    # === Aktionsverteilung IS vs. OOS ===
    erg_is  = erg.loc[:SPLIT - pd.Timedelta(days=1)]
    erg_oos = erg.loc[SPLIT:]

    print("\n" + "=" * 60)
    print("AKTIONSVERTEILUNG IN-SAMPLE vs. OUT-OF-SAMPLE")
    print("=" * 60)
    print(f"{'Aktion':<8}{'IS':>10}{'IS %':>9}{'OOS':>10}{'OOS %':>9}")
    print("-" * 60)
    for nr in sorted(set(erg["aktion"].unique())):
        c_is  = (erg_is["aktion"]  == nr).sum()
        c_oos = (erg_oos["aktion"] == nr).sum()
        a_is  = c_is  / len(erg_is)  if len(erg_is)  > 0 else 0
        a_oos = c_oos / len(erg_oos) if len(erg_oos) > 0 else 0
        print(f"  {nr:<6d}{c_is:>10d}{a_is:>8.1%}{c_oos:>10d}{a_oos:>8.1%}")

    print("\nFertig.")