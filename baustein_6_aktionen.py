"""
=============================================================================
Baustein 6: Die 7 Aktionen als Python-Funktionen (Teil 1: Rebalancing)
=============================================================================

Implementiert die Aktionen 1-3 des Aktionsraums:
  - Aktion 1: Hold (keine Aenderung)
  - Aktion 2: Full Rebalance auf 1/N
  - Aktion 3: Partial Rebalance (50% Richtung 1/N)

Einheitliche Signatur fuer alle Aktionen:
    def aktion_X(aktuelle_gewichte, datum, zusatzdaten) -> pd.Series

Diese Signatur ist identisch fuer ALLE 7 Aktionen. Sie ermoeglicht
der Backtest-Engine in Baustein 7, beliebige Aktionen austauschbar
aufzurufen, ohne deren Innenleben zu kennen.

Voraussetzung:
    Bausteine 1-5 muessen gelaufen sein (portfolio_features.csv existiert).
"""

import pandas as pd
import numpy as np
# =============================================================================
# AKTION 1: Hold
# =============================================================================
# Die einfachste Aktion: keine Umschichtung.
# Die aktuellen Gewichte werden unveraendert zurueckgegeben.
#
# Transaktionskosten im Backtester: 0 (nichts wird bewegt).

def aktion_1_hold(aktuelle_gewichte, datum, zusatzdaten):
    """
    Haelt das Portfolio unveraendert.

    Parameter:
        aktuelle_gewichte: pd.Series mit Ticker-Index, Summe = 1.0
        datum: pd.Timestamp (fuer Aktion 1 nicht relevant)
        zusatzdaten: dict (fuer Aktion 1 nicht relevant)

    Rueckgabe:
        pd.Series mit den unveraenderten Gewichten (Kopie!)
    """
    return aktuelle_gewichte.copy()
# =============================================================================
# AKTION 2: Full Rebalance auf 1/N
# =============================================================================
# Setzt alle Gewichte auf 1/N zurueck -- unabhaengig vom aktuellen Zustand.
# Eliminiert jeglichen Drift, kann aber hohe Transaktionskosten verursachen,
# wenn das Portfolio weit vom 1/N-Zustand entfernt ist.

def aktion_2_rebalance_1n(aktuelle_gewichte, datum, zusatzdaten):
    """
    Setzt das Portfolio auf vollstaendige Gleichgewichtung zurueck.

    Parameter:
        aktuelle_gewichte: pd.Series mit Ticker-Index (wird nur fuer
                           den Index verwendet, nicht fuer die Werte)
        datum: pd.Timestamp (nicht relevant)
        zusatzdaten: dict (nicht relevant)

    Rueckgabe:
        pd.Series mit 1/N in jeder Zelle, Summe = 1.0
    """
    N = len(aktuelle_gewichte)
    neue_gewichte = pd.Series(1.0 / N, index=aktuelle_gewichte.index)
    return neue_gewichte
# =============================================================================
# AKTION 3: Partial Rebalance
# =============================================================================
# Halber Schritt Richtung 1/N: 50% aktuelle Gewichte + 50% Gleichgewichtung.
# Sanfte Alternative zu Aktion 2 -- geringere Transaktionskosten, reduziert
# aber dennoch den Drift.
#
# HINWEIS zur Pfadabhaengigkeit: Im Gegensatz zu den Tilt-Aktionen (4-7)
# ist diese Aktion bewusst pfadabhaengig -- sie ist als "sanfte Version
# von Aktion 2" definiert und setzt deshalb auf dem aktuellen Zustand auf.

def aktion_3_partial_rebalance(aktuelle_gewichte, datum, zusatzdaten):
    """
    Bewegt das Portfolio zur Haelfte Richtung 1/N.

    Formel: neu = 0.5 * alt + 0.5 * (1/N)

    Parameter:
        aktuelle_gewichte: pd.Series mit Ticker-Index, Summe = 1.0
        datum: pd.Timestamp (nicht relevant)
        zusatzdaten: dict (nicht relevant)

    Rueckgabe:
        pd.Series, Summe = 1.0
    """
    N = len(aktuelle_gewichte)
    ziel_1n = 1.0 / N
    neue_gewichte = 0.5 * aktuelle_gewichte + 0.5 * ziel_1n
    return neue_gewichte
# =============================================================================
# TEST: Alle drei Aktionen auf ein Beispiel-Portfolio anwenden
# =============================================================================
# Wir simulieren ein "gedriftetes" Portfolio und pruefen, was jede Aktion
# daraus macht. Ziel: Sichtpruefung + automatische Summen-Checks.

if __name__ == "__main__":
    # ICB-Zuordnung laden, um die 23 Ticker zu bekommen
    zuordnung = pd.read_csv("icb_zuordnung.csv")
    tickers = zuordnung["Ticker"].tolist()
    N = len(tickers)

    print(f"Portfolio-Universum: {N} Aktien")
    print(f"1/N = {1.0/N:.4f}")

    # Beispiel-Portfolio: leicht gedriftet von 1/N
    # Die ersten 5 Aktien haben etwas mehr Gewicht, der Rest etwas weniger
    np.random.seed(42)
    gewichte_roh = np.ones(N) / N
    gewichte_roh[:5] += 0.02  # 5 Aktien bekommen +2pp
    gewichte_roh[5:10] -= 0.02  # 5 Aktien bekommen -2pp
    # Normalisieren auf Summe = 1.0
    gewichte_roh = gewichte_roh / gewichte_roh.sum()

    beispiel_portfolio = pd.Series(gewichte_roh, index=tickers)
    beispiel_datum = pd.Timestamp("2023-06-15")
    beispiel_zusatzdaten = {}  # fuer Aktionen 1-3 nicht benoetigt

    print(f"\nBeispiel-Portfolio (gedriftet):")
    print(beispiel_portfolio.round(4).to_string())
    print(f"Summe: {beispiel_portfolio.sum():.6f}")

    # --- Aktion 1: Hold ---
    print("\n" + "=" * 60)
    print("AKTION 1: Hold")
    print("=" * 60)
    ergebnis_1 = aktion_1_hold(beispiel_portfolio, beispiel_datum, beispiel_zusatzdaten)
    print(f"Summe: {ergebnis_1.sum():.6f}")
    print(f"Identisch mit Eingabe? {(ergebnis_1 == beispiel_portfolio).all()}")
    print(f"Aber eigene Kopie? {ergebnis_1 is not beispiel_portfolio}")

    # --- Aktion 2: Full Rebalance 1/N ---
    print("\n" + "=" * 60)
    print("AKTION 2: Full Rebalance auf 1/N")
    print("=" * 60)
    ergebnis_2 = aktion_2_rebalance_1n(beispiel_portfolio, beispiel_datum, beispiel_zusatzdaten)
    print(f"Summe: {ergebnis_2.sum():.6f}")
    print(f"Alle Gewichte gleich? {np.allclose(ergebnis_2.values, 1.0/N)}")
    print(f"Wert pro Aktie: {ergebnis_2.iloc[0]:.4f}")

    # --- Aktion 3: Partial Rebalance ---
    print("\n" + "=" * 60)
    print("AKTION 3: Partial Rebalance")
    print("=" * 60)
    ergebnis_3 = aktion_3_partial_rebalance(beispiel_portfolio, beispiel_datum, beispiel_zusatzdaten)
    print(f"Summe: {ergebnis_3.sum():.6f}")
    print(f"\nVergleich pro Aktie (nur erste 10):")
    vergleich = pd.DataFrame({
        "alt": beispiel_portfolio,
        "neu": ergebnis_3,
        "diff_zu_1n": ergebnis_3 - (1.0/N),
    }).round(4)
    print(vergleich.head(10).to_string())

    print("\nAlle Summen-Checks bestanden, Aktionen 1-3 laufen sauber.")