"""
Baustein 6: Sanity-Tests fuer die 7 Aktionen.

Validiert die im Aktionsraum geforderten Eigenschaften:
  1. Hold-Identitaet:    Aktion 1 aendert das Portfolio nicht
  2. Summen-Erhaltung:   alle 7 Aktionen erhalten Summe=1 ueber 100 Zufallsportfolios
  3. Long-only-Garantie: Aktionen 4-7 erhalten alle Gewichte >= 0
  4. Konvergenz:         Aktion 4 wiederholt angewendet -> stabiler Endzustand,
                         Geber konvergieren gegen 0
"""

import numpy as np
import pandas as pd

from baustein_6_aktionen import (aktion_1_hold, aktion_2_rebalance_1n,
                                  aktion_3_partial_rebalance)
from baustein_6b_tilts import (aktion_4_defensive_rotation,
                                aktion_5_momentum_tilt,
                                aktion_7_reversal,
                                ALPHA_TILT)
from baustein_6c_segment_tilt import aktion_6_segment_tilt


def zufallsportfolio(tickers, seed):
    """
    Erzeugt ein zufaelliges Long-only-Portfolio mit Summe=1.

    Konstruktionslogik:
      Start bei 1/N, addiere zentrierten Zufalls-Tilt (Summe=0), skaliere
      so, dass kein Wert negativ wird (95%-Sicherheitsmarge).
    """
    np.random.seed(seed)
    N = len(tickers)

    base = np.ones(N) / N
    tilt_raw = np.random.uniform(-1.0, 1.0, N)
    tilt = tilt_raw - tilt_raw.mean()  # zentrieren -> Summe=0

    # Maximale Skalierung pro Aktie ohne negative Gewichte
    s_kandidaten = []
    for i in range(N):
        if tilt[i] < -1e-12:
            s_kandidaten.append(base[i] / (-tilt[i]))

    s_max = min(s_kandidaten) if s_kandidaten else 0.0
    s = 0.95 * s_max  # Sicherheitsmarge

    raw = base + s * tilt
    return pd.Series(raw, index=tickers)


def lade_daten():
    """Laedt alle Daten, die die Aktionen brauchen."""
    zuordnung = pd.read_csv("icb_zuordnung.csv")
    tickers = zuordnung["Ticker"].tolist()
    ticker_zu_sektor = dict(zip(zuordnung["Ticker"], zuordnung["Sektor"]))

    aktien_vola = pd.read_csv("aktien_volatilitaet_20d.csv",
                              index_col=0, parse_dates=True)
    aktien_mom20 = pd.read_csv("aktien_momentum_20d.csv",
                               index_col=0, parse_dates=True)
    aktien_mom5 = pd.read_csv("aktien_momentum_5d.csv",
                              index_col=0, parse_dates=True)
    sektor_renditen = pd.read_csv("sektor_renditen.csv",
                                  index_col=0, parse_dates=True)
    sektor_kumrendite_20d = sektor_renditen.rolling(window=20).sum().dropna()

    zusatzdaten = {
        "aktien_volatilitaet_20d": aktien_vola,
        "aktien_momentum_20d": aktien_mom20,
        "aktien_momentum_5d": aktien_mom5,
        "sektor_kumrendite_20d": sektor_kumrendite_20d,
        "icb_zuordnung": ticker_zu_sektor,
    }

    test_datum = pd.Timestamp("2020-03-20")

    return tickers, zusatzdaten, test_datum


# =============================================================================
# TEST 1: Hold-Identitaet
# =============================================================================

def test_1_hold_identitaet(tickers, zusatzdaten, test_datum):
    """Aktion 1 muss das Portfolio identisch zurueckgeben."""
    p = zufallsportfolio(tickers, seed=0)
    p_neu = aktion_1_hold(p, test_datum, zusatzdaten)
    if not np.allclose(p.values, p_neu.values):
        return False, "Hold hat das Portfolio veraendert"
    return True, "Hold-Identitaet bestaetigt"


# =============================================================================
# TEST 2: Summen-Erhaltung ueber 100 Zufallsportfolios
# =============================================================================

def test_2_summen_erhaltung(tickers, zusatzdaten, test_datum):
    """Alle 7 Aktionen muessen Summe=1 erhalten ueber 100 Zufallsportfolios."""
    aktionen = [
        ("Aktion 1", aktion_1_hold),
        ("Aktion 2", aktion_2_rebalance_1n),
        ("Aktion 3", aktion_3_partial_rebalance),
        ("Aktion 4", aktion_4_defensive_rotation),
        ("Aktion 5", aktion_5_momentum_tilt),
        ("Aktion 6", aktion_6_segment_tilt),
        ("Aktion 7", aktion_7_reversal),
    ]
    fehler = []
    for name, fn in aktionen:
        for seed in range(100):
            p = zufallsportfolio(tickers, seed=seed)
            try:
                p_neu = fn(p, test_datum, zusatzdaten)
            except AssertionError as e:
                fehler.append(f"{name} seed={seed}: AssertionError - {str(e)[:100]}")
                continue
            if abs(p_neu.sum() - 1.0) > 1e-9:
                fehler.append(f"{name} seed={seed}: Summe={p_neu.sum():.10f}")

    if fehler:
        return False, f"{len(fehler)} Fehler. Erstes Beispiel: {fehler[0]}"
    return True, "Alle 7 Aktionen erhalten Summe=1 ueber 100 Zufallsportfolios"


# =============================================================================
# TEST 3: Long-only-Garantie ueber 100 Zufallsportfolios
# =============================================================================

def test_3_long_only(tickers, zusatzdaten, test_datum):
    """Aktionen 4-7 muessen Long-only erhalten (alle Gewichte >= 0)."""
    aktionen = [
        ("Aktion 4", aktion_4_defensive_rotation),
        ("Aktion 5", aktion_5_momentum_tilt),
        ("Aktion 6", aktion_6_segment_tilt),
        ("Aktion 7", aktion_7_reversal),
    ]
    fehler = []
    for name, fn in aktionen:
        for seed in range(100):
            p = zufallsportfolio(tickers, seed=seed)
            try:
                p_neu = fn(p, test_datum, zusatzdaten)
            except AssertionError as e:
                fehler.append(f"{name} seed={seed}: AssertionError - {str(e)[:100]}")
                continue
            if (p_neu < -1e-9).any():
                fehler.append(f"{name} seed={seed}: negative Gewichte, "
                              f"min={p_neu.min():.6f}")

    if fehler:
        return False, f"{len(fehler)} Fehler. Erstes Beispiel: {fehler[0]}"
    return True, ("Aktionen 4-7 erhalten Long-only ueber "
                  "100 Zufallsportfolios")


# =============================================================================
# TEST 4: Konvergenz Aktion 4
# =============================================================================

def test_4_konvergenz(tickers, zusatzdaten, test_datum):
    """
    Aktion 4 200x angewendet -> stabiler Endzustand.

    Erwartung:
      - Geber-Aktien (hoechste Vola) konvergieren gegen 0
      - Stabilitaet: max-Aenderung in den letzten 10 Iterationen < 1e-6
    """
    p = pd.Series(1.0 / len(tickers), index=tickers)  # Start: 1/N

    historie = []
    for i in range(200):
        p = aktion_4_defensive_rotation(p, test_datum, zusatzdaten)
        historie.append(p.copy())

    # Stabilitaet: max-Aenderung zwischen Iteration 190 und 199
    diff = (historie[-1] - historie[-10]).abs().max()
    if diff > 1e-6:
        return False, (f"Konvergenz nicht erreicht: max-Aenderung in "
                       f"letzten 10 Iter = {diff:.8f}")

    # Plausibilitaet: hoechst-volatile Aktien sollten praktisch bei 0 sein
    vola = zusatzdaten["aktien_volatilitaet_20d"].loc[test_datum]
    top_vola_ticker = vola.sort_values().tail(5).index
    geber_endwerte = p.loc[top_vola_ticker]
    if (geber_endwerte > 1e-3).any():  # mehr als 0.1% Restgewicht
        return False, (f"Geber nicht hinreichend gegen 0 konvergiert: "
                       f"{geber_endwerte.round(6).to_dict()}")

    return True, (f"Konvergenz nach 200 Iterationen erreicht. "
                  f"Geber praktisch bei 0, max-Aenderung={diff:.2e}")


# =============================================================================
# MAIN
# =============================================================================

def main():
    print("=" * 65)
    print("SANITY-TESTS BAUSTEIN 6")
    print("=" * 65)

    tickers, zusatzdaten, test_datum = lade_daten()

    tests = [
        ("Test 1: Hold-Identitaet",      test_1_hold_identitaet),
        ("Test 2: Summen-Erhaltung",     test_2_summen_erhaltung),
        ("Test 3: Long-only-Garantie",   test_3_long_only),
        ("Test 4: Konvergenz Aktion 4",  test_4_konvergenz),
    ]

    alle_bestanden = True
    for name, fn in tests:
        ok, msg = fn(tickers, zusatzdaten, test_datum)
        status = "PASS" if ok else "FAIL"
        print(f"\n[{status}] {name}")
        print(f"        {msg}")
        if not ok:
            alle_bestanden = False

    print("\n" + "=" * 65)
    if alle_bestanden:
        print("Alle Sanity-Tests bestanden. Aktionsraum validiert.")
    else:
        print("MINDESTENS EIN TEST FEHLGESCHLAGEN. Vor Backtest klaeren.")
    print("=" * 65)


if __name__ == "__main__":
    main()
