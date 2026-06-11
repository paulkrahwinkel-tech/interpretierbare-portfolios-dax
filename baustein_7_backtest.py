"""
=============================================================================
Baustein 7: Backtest-Engine
=============================================================================

Tages-Loop nach End-of-Day-Konvention:
  - Verbuchung mit Vortagsgewichten: r_p(t) = w(t-1) * r(t)
  - Drift, Feature-Berechnung, Tree-Entscheidung, Aktion, Transaktionskosten
  - Aktion am Tag t wirkt durch Verbuchungsreihenfolge implizit erst auf r(t+1)

Parallel: Buy-and-Hold-1/N-Benchmark (am Start gleichgewichtet, kein Rebalancing).

Look-Ahead-Sicherheit ergibt sich aus der Verbuchungsreihenfolge,
nicht aus zusaetzlichem shift(1).
"""

import pandas as pd
import numpy as np

from baustein_5_tree_infrastruktur import evaluiere_tree
from baustein_6_aktionen     import (aktion_1_hold,
                                     aktion_2_rebalance_1n,
                                     aktion_3_partial_rebalance)
from baustein_6b_tilts       import (aktion_4_defensive_rotation,
                                     aktion_5_momentum_tilt,
                                     aktion_7_reversal)
from baustein_6c_segment_tilt import aktion_6_segment_tilt


# =============================================================================
# AKTIONS-DISPATCHER
# =============================================================================
# Mapping Aktionsnummer -> Aktionsfunktion.
# Einheitliche Signatur fuer alle 7:
#     funktion(aktuelle_gewichte, datum, zusatzdaten) -> pd.Series
# Name absichtlich AKTIONS_FUNKTIONEN, um Kollision mit AKTIONEN aus
# Baustein 5 (Klartext-Namen) zu vermeiden.

AKTIONS_FUNKTIONEN = {
    1: aktion_1_hold,
    2: aktion_2_rebalance_1n,
    3: aktion_3_partial_rebalance,
    4: aktion_4_defensive_rotation,
    5: aktion_5_momentum_tilt,
    6: aktion_6_segment_tilt,
    7: aktion_7_reversal,
}


# =============================================================================
# Dynamische Features aus der Portfolio-Renditen-Historie
# =============================================================================

def berechne_dynamische_features(returns_history, sektor_dispersion_t):
    """
    Berechnet die 7 Tree-Features dynamisch aus der Portfolio-Renditen-Historie.

    Wird nur nach Ablauf des Warmups aufgerufen (mind. 50 Returns vorhanden)- durch market regime.
    """
    rets = pd.Series(returns_history)

    # Portfolio-Wert-Reihe (kumuliert ab Start, normalisiert auf V(0)=1)
    pv = (1 + rets).cumprod()

    # Momentum: kumulierte Rendite der letzten N Tage
    momentum_5d  = (1 + rets.iloc[-5:]).prod()  - 1
    momentum_10d = (1 + rets.iloc[-10:]).prod() - 1
    momentum_20d = (1 + rets.iloc[-20:]).prod() - 1

    # Volatilitaet: annualisierte Standardabweichung der letzten 20 Tage
    volatilitaet_20d = rets.iloc[-20:].std() * np.sqrt(252)

    # Drawdown: aktueller PV relativ zum bisherigen Hoch
    drawdown = pv.iloc[-1] / pv.max() - 1

    # Markt-Regime: PV(t) / Mittelwert der letzten 50 PV-Werte (inkl. heute)
    markt_regime = pv.iloc[-1] / pv.iloc[-50:].mean()

    return {
        "momentum_5d":           momentum_5d,
        "momentum_10d":          momentum_10d,
        "momentum_20d":          momentum_20d,
        "volatilitaet_20d":      volatilitaet_20d,
        "drawdown":              drawdown,
        "markt_regime":          markt_regime,
        "sektor_dispersion_20d": sektor_dispersion_t,
    }


# =============================================================================
# BACKTEST-ENGINE
# =============================================================================

def backtest(tree,
             dax_renditen,
             zusatzdaten,
             sektor_dispersion,
             start_datum,
             end_datum,
             kappa=0.0005,
             warmup_tage=50,
             rebalance_frequenz=1):
    """
    Fuehrt einen Tages-Backtest des Trees gegen Buy-and-Hold-1/N-Benchmark.

    Parameter
    ---------
    tree : dict
        Tree im Baustein-5-Format. Blatt: {"aktion": int}.
        Split: {"feature": str, "schwelle": float, "links": ..., "rechts": ...}.
    dax_renditen : pd.DataFrame
        Index = DatetimeIndex, Spalten = Ticker, Werte = Tagesrenditen.
    zusatzdaten : dict
        Eingaben fuer die Tilt-Aktionen. Schluessel:
        - "aktien_volatilitaet_20d" (DataFrame)  -> Aktion 4
        - "aktien_momentum_20d"     (DataFrame)  -> Aktion 5
        - "aktien_momentum_5d"      (DataFrame)  -> Aktion 7
        - "sektor_kumrendite_20d"   (DataFrame)  -> Aktion 6
        - "icb_zuordnung"           (dict)       -> Aktion 6
    sektor_dispersion : pd.Series
        Markt-basierte Sektor-Dispersion. Index = Datum.
    start_datum, end_datum : str oder pd.Timestamp
        Zeitfenster (inklusiv).
    kappa : float
        Transaktionskosten je 100 % einseitigem Volumen (0.0005 = 5 bp).
    warmup_tage : int
        Anzahl Tage, in denen ausschliesslich Aktion 1 (Hold) ausgefuehrt wird.
    rebalance_frequenz : int
        Anzahl Handelstage zwischen Tree-Evaluierungen. Default = 1 (taeglich).
        Wert 7 = woechentlich, 30 = monatlich. An Nicht-Rebalance-Tagen wird
        Aktion 1 (Hold) gewaehlt; das Portfolio driftet ohne TC weiter.
        Erster Rebalance-Tag = direkt nach Warmup-Ende.

    Rueckgabe
    ---------
    pd.DataFrame mit Spalten V_tree, V_bh, aktion, tc; Index = Datum.
    """
    # --- Zeitraum ausschneiden ---
    renditen = dax_renditen.loc[start_datum:end_datum]
    aktien = renditen.columns.tolist()
    N = len(aktien)

    # --- Initialisierung Tree-Portfolio ---
    w = pd.Series(1.0 / N, index=aktien)
    V = 1.0

    # --- Initialisierung Buy-and-Hold-Benchmark ---
    w_bh = pd.Series(1.0 / N, index=aktien)
    V_bh = 1.0

    # --- Historie der Portfolio-Renditen fuer dynamische Features ---
    portfolio_returns_history = []

    # --- Logging-Container ---
    log = []

    for t_idx, datum in enumerate(renditen.index):
        r_t = renditen.loc[datum]  # Aktien-Renditen am Tag t

        # === Schritt 1: Tagesrendite Tree-Portfolio verbuchen ===
        r_p = float((w * r_t).sum())
        V = V * (1 + r_p)

        # === Schritt 2: Drift der Tree-Gewichte ===
        w_drift = (w * (1 + r_t)) / (1 + r_p)

        # === Schritt 1+2 fuer Buy-and-Hold (kein Rebalancing) ===
        r_p_bh = float((w_bh * r_t).sum())
        V_bh = V_bh * (1 + r_p_bh)
        w_bh = (w_bh * (1 + r_t)) / (1 + r_p_bh)

        # === Historie aktualisieren BEVOR Features berechnet werden ===
        portfolio_returns_history.append(r_p)

       # === Schritt 3: Warmup- und Frequenz-Check ===
        # Erster Rebalance-Tag direkt nach Warmup-Ende,
        # danach alle rebalance_frequenz Tage. An Nicht-Rebalance-Tagen
        # wird Hold gewaehlt; das Portfolio driftet ohne Trading weiter.
        # ist_entscheidung: True nur an Tagen, an denen der Tree wirklich
        # befragt wird (kein Warmup, Rebalance-Tag). Reine Dokumentation,
        # aendert die gewaehlte Aktion nicht.
        ist_entscheidung = False
        if t_idx < warmup_tage:
            # Warmup-Phase: immer Hold
            aktion = 1
        else:
            tage_seit_warmup_ende = t_idx - warmup_tage
            ist_rebalance_tag = (tage_seit_warmup_ende % rebalance_frequenz == 0)

            if ist_rebalance_tag:
                # === Schritt 4: Dynamische Features ===
                features = berechne_dynamische_features(
                    portfolio_returns_history,
                    sektor_dispersion.loc[datum],
                )
               # === Schritt 5: Tree evaluieren ===
                aktion = evaluiere_tree(tree, features)
                ist_entscheidung = True   # Tree wurde an diesem Tag befragt
            else:
                # Nicht-Rebalance-Tag: Hold, Portfolio driftet
                aktion = 1

        # === Schritt 6: Aktion anwenden -> Zielgewichte ===
        w_target = AKTIONS_FUNKTIONEN[aktion](w_drift, datum, zusatzdaten)

        # === Schritt 7: Transaktionskosten ===
        tc = 0.5 * kappa * (w_target - w_drift).abs().sum()

        # === Schritt 8: Portfolio-Wert um TC reduzieren ===
        V = V * (1 - tc)

        # === Schritt 9: Gewichte fuer naechsten Tag setzen ===
        w = w_target.copy()

        # === Logging ===
        log.append({
            "datum":            datum,
            "V_tree":           V,
            "V_bh":             V_bh,
            "aktion":           aktion,
            "tc":               tc,
            "ist_entscheidung": ist_entscheidung,
        })
    return pd.DataFrame(log).set_index("datum")
# =============================================================================
# SANITY-TEST 1: Hold-only-Tree muss exakt = Buy-and-Hold sein
# =============================================================================

if __name__ == "__main__":
    print("=" * 60)
    print("Daten laden ...")
    print("=" * 60)

    # --- Aktien-Renditen ---
    dax_renditen = pd.read_csv(
        "dax_renditen.csv", index_col=0, parse_dates=True
    )
    print(f"  dax_renditen:        {dax_renditen.shape}")

    # --- Aktien-Level-Features ---
    aktien_vola  = pd.read_csv(
        "aktien_volatilitaet_20d.csv", index_col=0, parse_dates=True
    )
    aktien_mom20 = pd.read_csv(
        "aktien_momentum_20d.csv",     index_col=0, parse_dates=True
    )
    aktien_mom5  = pd.read_csv(
        "aktien_momentum_5d.csv",      index_col=0, parse_dates=True
    )

    # --- Sektor-Renditen -> 20d-Kumulativ ---
    sektor_renditen = pd.read_csv(
        "sektor_renditen.csv", index_col=0, parse_dates=True
    )
    sektor_kumrendite_20d = sektor_renditen.rolling(window=20).sum().dropna()

    # --- ICB-Zuordnung als Dict ---
    zuordnung_df = pd.read_csv("icb_zuordnung.csv")
    icb_zuordnung = dict(zip(zuordnung_df["Ticker"], zuordnung_df["Sektor"]))

    # --- Sektor-Dispersion (markt-basiert) ---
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

    # =========================================================================
    # BACKTEST-START dynamisch bestimmen
    # =========================================================================
    # portfolio_features startet ca. 68 Handelstage nach dax_renditen, weil
    # die rollenden Features (50d-MA fuer markt_regime, 20d fuer
    # sektor_dispersion) anfangs NaN sind und gedroppt wurden.
    # Wir starten den Backtest am ersten Tag, an dem ALLE Features
    # verfuegbar sind. Anschliessend laeuft der 50-Tage-Hold-Warmup
    # zur Initialisierung der Portfolio-eigenen Features.
    backtest_start = max(dax_renditen.index[0], portfolio_features.index[0])
    backtest_ende  = dax_renditen.index[-1]

    # --- Sanity-Test 1: Hold-only-Tree ---
    print("\n" + "=" * 60)
    print("SANITY-TEST 1: Hold-only-Tree vs. Buy-and-Hold")
    print("=" * 60)
    print(f"  Backtest-Start: {backtest_start.date()}  "
          f"(ca. {(backtest_start - dax_renditen.index[0]).days} Kalendertage "
          f"nach Returns-Start)")
    print(f"  Backtest-Ende:  {backtest_ende.date()}")

    hold_only_tree = {"aktion": 1}  # Blatt: immer Aktion 1

    erg = backtest(
        tree=hold_only_tree,
        dax_renditen=dax_renditen,
        zusatzdaten=zusatzdaten,
        sektor_dispersion=sektor_dispersion,
        start_datum=backtest_start,
        end_datum=backtest_ende,
    )

    abw_max = (erg["V_tree"] - erg["V_bh"]).abs().max()
    summe_tc = erg["tc"].sum()
    n_aktionen = (erg["aktion"] != 1).sum()

    print(f"  Anzahl Handelstage:                     {len(erg):>10d}")
    print(f"  V_tree(Ende):                           {erg['V_tree'].iloc[-1]:>10.6f}")
    print(f"  V_bh(Ende):                             {erg['V_bh'].iloc[-1]:>10.6f}")
    print(f"  Max. abs. Abweichung V_tree vs. V_bh:   {abw_max:>10.2e}")
    print(f"  Summe Transaktionskosten (sollte 0):    {summe_tc:>10.2e}")
    print(f"  Anzahl Nicht-Hold-Aktionen (sollte 0):  {n_aktionen:>10d}")

    if abw_max < 1e-9 and summe_tc < 1e-12 and n_aktionen == 0:
        print("\n  ERGEBNIS: Sanity-Test 1 BESTANDEN")
    else:
        print("\n  ERGEBNIS: Sanity-Test 1 FEHLGESCHLAGEN -- bitte Output melden")