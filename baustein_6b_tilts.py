"""
Baustein 6b: Aktien-Tilt-Aktionen (Aktionen 4, 5, 7).

Alle drei teilen dieselbe Struktur: Top-5/Bottom-5 nach einem Aktien-Feature,
dann pfadabhaengiger relativer Tilt (gekapselt in _relative_tilt).

  - Aktion 4: Defensive Rotation (Feature: Volatilitaet 20d)
  - Aktion 5: Momentum Tilt       (Feature: Momentum 20d)
  - Aktion 7: Reversal            (Feature: Momentum 5d)

Mechanik: Der Tilt wirkt auf das aktuelle gedriftete Portfolio, nicht auf 1/N
als Anker. Jeder Geber gibt ALPHA_TILT = 20% seines aktuellen Gewichts ab,
keine Floor- oder Cap-Constraints. Long-only ist mathematisch garantiert, da
ein Geber 20% von w >= 0 abgibt und damit nicht negativ werden kann.

Voraussetzungen: baustein_6 (Aktionen 1-3) und baustein_4c.
"""

import pandas as pd
import numpy as np


# =============================================================================
# HYPERPARAMETER (Modul-Konstanten)
# =============================================================================
# Zentrale Designentscheidung. Aenderung hier wirkt auf alle Tilt-Aktionen.

ALPHA_TILT = 0.20  # Geber gibt 20% seines aktuellen Gewichts ab


# =============================================================================
# HILFSFUNKTION: Relativer Tilt
# =============================================================================
# Gemeinsame Logik fuer alle pfadabhaengigen Tilt-Aktionen (4, 5, 6, 7).
#
# Geberseite gibt jeweils ALPHA_TILT % ihres aktuellen Gewichts ab.
# Pool wird gleichmaessig auf Nehmerseite verteilt.

def _relative_tilt(aktuelle_gewichte, geber_ticker, nehmer_ticker):
    """
    Pfadabhaengiger relativer Tilt von Geber- zu Nehmer-Tickern.

    Parameter:
        aktuelle_gewichte: pd.Series mit Ticker-Index, Summe = 1.0,
                           alle Werte >= 0 (Long-only)
        geber_ticker: Liste der Ticker, die Gewicht abgeben
        nehmer_ticker: Liste der Ticker, die Gewicht bekommen

    Rueckgabe:
        pd.Series mit neuen Gewichten, Summe = 1.0, alle Werte >= 0.
    """
    # Sicherheits-Check: Geber und Nehmer duerfen nicht ueberlappen
    assert len(set(geber_ticker) & set(nehmer_ticker)) == 0, (
        "Geber- und Nehmer-Liste duerfen nicht ueberlappen."
    )

    # ------- SCHRITT 1: Pool sammeln -------
    # Jeder Geber gibt ALPHA_TILT % seines aktuellen Gewichts ab.

    w_neu = aktuelle_gewichte.copy()
    pool = 0.0

    for ticker in geber_ticker:
        abgang = aktuelle_gewichte.loc[ticker] * ALPHA_TILT
        w_neu.loc[ticker] = aktuelle_gewichte.loc[ticker] - abgang
        pool += abgang

    # ------- SCHRITT 2: Pool gleichmaessig auf Nehmer verteilen -------

    if len(nehmer_ticker) > 0 and pool > 0:
        anteil_pro_nehmer = pool / len(nehmer_ticker)
        for ticker in nehmer_ticker:
            w_neu.loc[ticker] += anteil_pro_nehmer

    # ------- SCHRITT 3: Numerische Renormierung -------
    # Floating-Point-Rundungsfehler kompensieren

    w_neu = w_neu / w_neu.sum()

    # ------- SCHRITT 4: Sanity-Assertions -------
    # Long-only: alle Gewichte >= 0 (mit numerischer Toleranz).
    # Summenerhaltung: |Summe - 1| < numerische Toleranz.

    assert (w_neu >= -1e-9).all(), (
        f"Long-only verletzt: {w_neu[w_neu < -1e-9].to_dict()}"
    )
    assert abs(w_neu.sum() - 1.0) < 1e-9, (
        f"Summe nicht 1.0: {w_neu.sum()}"
    )

    return w_neu


# =============================================================================
# AKTION 4: Defensive Rotation
# =============================================================================
# Geber: Top-5 nach 20d-Volatilitaet (volatilste Aktien)
# Nehmer: Bottom-5 nach 20d-Volatilitaet (ruhigste Aktien)
# Feature: aktien_volatilitaet_20d

def aktion_4_defensive_rotation(aktuelle_gewichte, datum, zusatzdaten):
    """
    Verlagert Gewicht von hochvolatilen zu niedrigvolatilen Aktien.

    Im Baseline-Tree typisch gewaehlt bei hohem Drawdown und hoher Vola.
    """
    vola_df = zusatzdaten["aktien_volatilitaet_20d"]
    vola_am_tag = vola_df.loc[datum]

    sortiert = vola_am_tag.sort_values()
    nehmer_ticker = sortiert.head(5).index.tolist()  # niedrigste Vola
    geber_ticker = sortiert.tail(5).index.tolist()   # hoechste Vola

    return _relative_tilt(aktuelle_gewichte, geber_ticker, nehmer_ticker)


# =============================================================================
# AKTION 5: Momentum Tilt
# =============================================================================
# Geber: Bottom-5 nach 20d-Momentum (schwaechste Performer)
# Nehmer: Top-5 nach 20d-Momentum (staerkste Performer)
# Feature: aktien_momentum_20d

def aktion_5_momentum_tilt(aktuelle_gewichte, datum, zusatzdaten):
    """
    Verlagert Gewicht auf Aktien mit hoechstem 20-Tage-Momentum.

    Literatur: Jegadeesh & Titman (1993, Journal of Finance).
    """
    mom_df = zusatzdaten["aktien_momentum_20d"]
    mom_am_tag = mom_df.loc[datum]

    sortiert = mom_am_tag.sort_values()
    geber_ticker = sortiert.head(5).index.tolist()   # niedrigstes Momentum
    nehmer_ticker = sortiert.tail(5).index.tolist()  # hoechstes Momentum

    return _relative_tilt(aktuelle_gewichte, geber_ticker, nehmer_ticker)


# =============================================================================
# AKTION 7: Reversal (Short-Term)
# =============================================================================
# Geber: Top-5 nach 5d-Momentum (kurzfristige Outperformer)
# Nehmer: Bottom-5 nach 5d-Momentum (kurzfristige Underperformer)
# Feature: aktien_momentum_5d

def aktion_7_reversal(aktuelle_gewichte, datum, zusatzdaten):
    """
    Wettet gegen kurzfristige Preisbewegungen (Mean Reversion).

    Literatur: Lehmann (1990, Quarterly Journal of Economics);
               Jegadeesh (1990, Journal of Finance).
    """
    mom5d_df = zusatzdaten["aktien_momentum_5d"]
    mom5d_am_tag = mom5d_df.loc[datum]

    sortiert = mom5d_am_tag.sort_values()
    nehmer_ticker = sortiert.head(5).index.tolist()  # niedrigste 5d-Rendite
    geber_ticker = sortiert.tail(5).index.tolist()   # hoechste 5d-Rendite

    return _relative_tilt(aktuelle_gewichte, geber_ticker, nehmer_ticker)


# =============================================================================
# DEMO: Aktionen 4, 5, 7 auf historische Tage anwenden
# =============================================================================
# Systematische Tests in baustein_6_sanity_tests.py.

if __name__ == "__main__":
    # --- Daten laden ---
    zuordnung = pd.read_csv("icb_zuordnung.csv")
    tickers = zuordnung["Ticker"].tolist()
    N = len(tickers)

    aktien_vola = pd.read_csv("aktien_volatilitaet_20d.csv", index_col=0, parse_dates=True)
    aktien_mom20 = pd.read_csv("aktien_momentum_20d.csv", index_col=0, parse_dates=True)
    aktien_mom5 = pd.read_csv("aktien_momentum_5d.csv", index_col=0, parse_dates=True)

    zusatzdaten = {
        "aktien_volatilitaet_20d": aktien_vola,
        "aktien_momentum_20d": aktien_mom20,
        "aktien_momentum_5d": aktien_mom5,
    }

    # Start-Portfolio: 1/N
    start_gewichte = pd.Series(1.0 / N, index=tickers)

    # Test-Datum: Corona-Crash
    test_datum = pd.Timestamp("2020-03-20")

    print(f"Hyperparameter: ALPHA_TILT={ALPHA_TILT}")
    print(f"Test-Datum: {test_datum.date()}")
    print(f"Start: 1/N = {1.0/N:.4f} fuer alle {N} Aktien\n")

    # --- Aktion 4: Defensive Rotation ---
    print("=" * 65)
    print("AKTION 4: Defensive Rotation")
    print("=" * 65)
    ergebnis_4 = aktion_4_defensive_rotation(start_gewichte, test_datum, zusatzdaten)
    vola_tag = aktien_vola.loc[test_datum].sort_values()
    print("Hoechste 5 Vola (GEBER, geben 20% ab):")
    for t in vola_tag.tail(5).index:
        print(f"  {t:10s} Vola={vola_tag[t]:.4f}  alt={start_gewichte[t]:.4f} -> neu={ergebnis_4[t]:.4f}")
    print("Niedrigste 5 Vola (NEHMER):")
    for t in vola_tag.head(5).index:
        print(f"  {t:10s} Vola={vola_tag[t]:.4f}  alt={start_gewichte[t]:.4f} -> neu={ergebnis_4[t]:.4f}")
    print(f"Summe: {ergebnis_4.sum():.6f}")
    print(f"Min Gewicht: {ergebnis_4.min():.4f}")
    print(f"Max Gewicht: {ergebnis_4.max():.4f}")

    # --- Aktion 5: Momentum Tilt ---
    print("\n" + "=" * 65)
    print("AKTION 5: Momentum Tilt")
    print("=" * 65)
    ergebnis_5 = aktion_5_momentum_tilt(start_gewichte, test_datum, zusatzdaten)
    mom20_tag = aktien_mom20.loc[test_datum].sort_values()
    print("Niedrigstes 20d-Momentum (GEBER):")
    for t in mom20_tag.head(5).index:
        print(f"  {t:10s} Mom20={mom20_tag[t]:+.4f}  alt={start_gewichte[t]:.4f} -> neu={ergebnis_5[t]:.4f}")
    print("Hoechstes 20d-Momentum (NEHMER):")
    for t in mom20_tag.tail(5).index:
        print(f"  {t:10s} Mom20={mom20_tag[t]:+.4f}  alt={start_gewichte[t]:.4f} -> neu={ergebnis_5[t]:.4f}")
    print(f"Summe: {ergebnis_5.sum():.6f}")
    print(f"Min Gewicht: {ergebnis_5.min():.4f}")
    print(f"Max Gewicht: {ergebnis_5.max():.4f}")

    # --- Aktion 7: Reversal ---
    print("\n" + "=" * 65)
    print("AKTION 7: Reversal")
    print("=" * 65)
    ergebnis_7 = aktion_7_reversal(start_gewichte, test_datum, zusatzdaten)
    mom5_tag = aktien_mom5.loc[test_datum].sort_values()
    print("Hoechstes 5d-Momentum (GEBER, antizyklisch abgebaut):")
    for t in mom5_tag.tail(5).index:
        print(f"  {t:10s} Mom5={mom5_tag[t]:+.4f}  alt={start_gewichte[t]:.4f} -> neu={ergebnis_7[t]:.4f}")
    print("Niedrigstes 5d-Momentum (NEHMER, Reversion erwartet):")
    for t in mom5_tag.head(5).index:
        print(f"  {t:10s} Mom5={mom5_tag[t]:+.4f}  alt={start_gewichte[t]:.4f} -> neu={ergebnis_7[t]:.4f}")
    print(f"Summe: {ergebnis_7.sum():.6f}")
    print(f"Min Gewicht: {ergebnis_7.min():.4f}")
    print(f"Max Gewicht: {ergebnis_7.max():.4f}")

    print("\nAlle drei Aktionen liefern gueltige Portfolios "
          "(Summe=1, Long-only).")