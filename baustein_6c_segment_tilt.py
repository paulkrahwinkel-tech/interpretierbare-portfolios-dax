"""
Baustein 6c: Aktion 6 (Segment-Tilt) auf Basis der ICB-Sektor-Zuordnung.

Geber sind alle Aktien im Sektor mit der niedrigsten 20-Tage-kumulierten
Sektor-Rendite, Nehmer alle Aktien im Sektor mit der hoechsten. Die
Umschichtung nutzt den relativen Tilt aus baustein_6b_tilts und ist damit
long-only.

Voraussetzungen: baustein_4d, 4e und 6b.
"""

import pandas as pd
import numpy as np

from baustein_6b_tilts import _relative_tilt


# =============================================================================
# AKTION 6: Segment-Tilt (ICB)
# =============================================================================

def aktion_6_segment_tilt(aktuelle_gewichte, datum, zusatzdaten):
    """
    Tiltet vom schlechtesten ICB-Sektor zum besten ICB-Sektor.

    Parameter:
        aktuelle_gewichte: pd.Series mit Ticker-Index, Long-only
        datum: pd.Timestamp
        zusatzdaten: dict mit Schluesseln:
            - "sektor_kumrendite_20d": pd.DataFrame, Index=Datum, Spalten=Sektoren
            - "icb_zuordnung":         dict Ticker -> Sektorname

    Rueckgabe:
        pd.Series mit neuen Gewichten, Summe = 1.0, Long-only
    """
    sektor_kumrendite = zusatzdaten["sektor_kumrendite_20d"]
    ticker_zu_sektor = zusatzdaten["icb_zuordnung"]

    renditen_am_tag = sektor_kumrendite.loc[datum]
    bester_sektor = renditen_am_tag.idxmax()
    schlechtester_sektor = renditen_am_tag.idxmin()

    # Edge Case: bester == schlechtester (z.B. NaN-Daten oder identische Renditen)
    # In diesem Fall verhaelt sich die Aktion wie Hold (kein Tilt moeglich).
    if bester_sektor == schlechtester_sektor:
        return aktuelle_gewichte.copy()

    nehmer_ticker = [t for t in aktuelle_gewichte.index
                     if ticker_zu_sektor.get(t) == bester_sektor]
    geber_ticker = [t for t in aktuelle_gewichte.index
                    if ticker_zu_sektor.get(t) == schlechtester_sektor]

    return _relative_tilt(aktuelle_gewichte, geber_ticker, nehmer_ticker)


# =============================================================================
# DEMO: Aktion 6 auf historische Tage anwenden
# =============================================================================
# Systematische Tests in baustein_6_sanity_tests.py.

if __name__ == "__main__":
    from baustein_6b_tilts import ALPHA_TILT

    # --- Daten laden ---
    zuordnung_df = pd.read_csv("icb_zuordnung.csv")
    ticker_zu_sektor = dict(zip(zuordnung_df["Ticker"], zuordnung_df["Sektor"]))
    tickers = zuordnung_df["Ticker"].tolist()
    N = len(tickers)

    sektor_renditen = pd.read_csv("sektor_renditen.csv", index_col=0, parse_dates=True)
    sektor_kumrendite_20d = sektor_renditen.rolling(window=20).sum().dropna()

    zusatzdaten = {
        "sektor_kumrendite_20d": sektor_kumrendite_20d,
        "icb_zuordnung": ticker_zu_sektor,
    }

    start_gewichte = pd.Series(1.0 / N, index=tickers)

    fuer_test = [
        pd.Timestamp("2020-03-20"),  # Corona-Crash
        pd.Timestamp("2021-06-30"),  # Ruhige Phase
    ]

    print(f"Hyperparameter: ALPHA_TILT={ALPHA_TILT}\n")

    for test_datum in fuer_test:
        print("=" * 65)
        print(f"AKTION 6: Segment-Tilt am {test_datum.date()}")
        print("=" * 65)

        renditen_am_tag = sektor_kumrendite_20d.loc[test_datum].sort_values()
        print("Sektor-Renditen (20d kumuliert), sortiert:")
        for s, r in renditen_am_tag.items():
            print(f"  {s:30s} {r:+.4f}")

        bester = renditen_am_tag.idxmax()
        schlechtester = renditen_am_tag.idxmin()
        print(f"\nBester Sektor:        {bester}")
        print(f"Schlechtester Sektor: {schlechtester}")

        ergebnis = aktion_6_segment_tilt(start_gewichte, test_datum, zusatzdaten)

        tickers_best = [t for t in tickers if ticker_zu_sektor[t] == bester]
        tickers_worst = [t for t in tickers if ticker_zu_sektor[t] == schlechtester]

        print(f"\nGeber: {len(tickers_worst)} Aktien im schlechtesten Sektor "
              f"(geben 20% ab):")
        for t in tickers_worst:
            print(f"  {t:10s} alt={start_gewichte[t]:.4f} -> neu={ergebnis[t]:.4f}")

        print(f"\nNehmer: {len(tickers_best)} Aktien im besten Sektor:")
        for t in tickers_best:
            print(f"  {t:10s} alt={start_gewichte[t]:.4f} -> neu={ergebnis[t]:.4f}")

        print(f"\nSumme: {ergebnis.sum():.6f}")
        print(f"Min Gewicht: {ergebnis.min():.4f}")
        print(f"Max Gewicht: {ergebnis.max():.4f}")
        print()