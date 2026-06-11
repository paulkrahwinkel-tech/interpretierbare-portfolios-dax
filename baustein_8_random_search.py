"""
=============================================================================
Baustein 8: Random Search ueber Decision Trees der Tiefe 2
=============================================================================

Sampelt N zufaellige Trees pro Seed, evaluiert jeden via Backtest auf
In-Sample-Daten (2010-04-13 bis 2019-12-31). Speichert:
  - Pro Seed eine CSV mit allen Trees und ihren Metriken
  - Eine JSON mit den besten Trees pro Seed
  - Eine Textdatei mit der Zusammenfassung

Methodische Grundlage:
  - Bergstra & Bengio (2012, JMLR), Random Search for Hyper-Parameter Opt.
  - Fitness = Sharpe Ratio IS (DeMiguel et al. 2009 Konvention)
  - Backtest endet 2019-12-31 (kein OOS-Leak)
  - Schwellen aus IS-Quantilen [5%, 95%] (Look-Ahead-Schutz)

Pilot vs. Vollausbau (umstellbar in KONFIGURATION):
  Pilot:      N_TREES = 50,   SEEDS = [42]                  (~3 min)
  Vollausbau: N_TREES = 2000, SEEDS = [42, 7, 123, 2024, 555]  (~11 h)

Voraussetzungen:
  Bausteine 1-7 muessen gelaufen sein. Alle CSVs aus 4/4b/4c/4d/4e
  muessen im Verzeichnis liegen. tqdm muss installiert sein:
      pip install tqdm
"""

import os
import json
import time
import numpy as np
import pandas as pd
from tqdm import tqdm

from baustein_5_tree_infrastruktur import zaehle_erreichbare_aktionen
from baustein_7_backtest import backtest
from baustein_7b_baseline_backtest import (renditen_aus_wertreihe,
                                            berechne_metriken)


# =============================================================================
# KONFIGURATION (hier Pilot vs. Vollausbau umstellen)
# =============================================================================

N_TREES = 2000            # Pilot: 50  | Vollausbau: 2000
SEEDS   = [42, 7, 123, 2024, 555]  # Pilot: [42] | Vollausbau: [42, 7, 123, 2024, 555]

SPLIT_DATUM   = pd.Timestamp("2020-01-01")
QUANTIL_UNTEN = 0.05
QUANTIL_OBEN  = 0.95

# =============================================================================
# SENSITIVITAETS-PARAMETER (werden an die Backtest-Engine durchgereicht)
# =============================================================================
#   KAPPA:               Transaktionskosten je 100% einseitiges Volumen
#                        Werte: 0.0 (kostenlos), 0.0005 (Baseline 5bp),
#                               0.01 (Stress-Test 1%)
#   REBALANCE_FREQUENZ:  Anzahl Handelstage zwischen Tree-Evaluierungen
#                        Werte: 1 (taeglich/Baseline), 7 (woechentlich),
#                               30 (monatlich)
KAPPA              = 0.0005
REBALANCE_FREQUENZ = 1

# Output-Ordner-Logik:
# - Baseline-Lauf (KAPPA=0.0005, FREQ=1) verwendet aus Konsistenzgruenden
#   den historisch entstandenen Ordnernamen "random_search_output".
# - Alle Sensitivitaetslaeufe bekommen einen parameterisierten Namen,
#   damit sie nebeneinander koexistieren koennen, ohne sich gegenseitig
#   zu ueberschreiben.
if KAPPA == 0.0005 and REBALANCE_FREQUENZ == 1:
    OUTPUT_ORDNER = "random_search_output"
else:
    OUTPUT_ORDNER = (f"random_search_output"
                     f"_kappa{int(round(KAPPA*10000))}bp"
                     f"_freq{REBALANCE_FREQUENZ}")

FEATURE_NAMEN = [
    "momentum_5d", "momentum_10d", "momentum_20d",
    "volatilitaet_20d", "drawdown",
    "markt_regime", "sektor_dispersion_20d",
]
AKTIONS_NUMMERN = [1, 2, 3, 4, 5, 6, 7]


# =============================================================================
# DATEN LADEN (identisch zu Baustein 7b)
# =============================================================================

def lade_daten():
    """Laedt alle Daten, die der Backtest braucht."""
    dax_renditen = pd.read_csv(
        "dax_renditen.csv", index_col=0, parse_dates=True
    )
    aktien_vola = pd.read_csv(
        "aktien_volatilitaet_20d.csv", index_col=0, parse_dates=True
    )
    aktien_mom20 = pd.read_csv(
        "aktien_momentum_20d.csv", index_col=0, parse_dates=True
    )
    aktien_mom5 = pd.read_csv(
        "aktien_momentum_5d.csv", index_col=0, parse_dates=True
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

    return dax_renditen, zusatzdaten, sektor_dispersion, portfolio_features


# =============================================================================
# SCHWELLEN-QUANTILE AUS IS-DATEN
# =============================================================================

def berechne_schwellen_quantile(portfolio_features, split_datum,
                                feature_namen, q_unten=0.05, q_oben=0.95):
    """
    Berechnet pro Feature die (q_unten, q_oben)-Quantile aus dem
    IS-Zeitraum (vor split_datum).

    Schutz vor Look-Ahead-Bias: OOS-Daten (>= split_datum) fliessen
    NICHT in die Quantil-Berechnung ein.
    """
    features_is = portfolio_features.loc[portfolio_features.index < split_datum]

    quantile = {}
    for feature in feature_namen:
        q_lo = float(features_is[feature].quantile(q_unten))
        q_hi = float(features_is[feature].quantile(q_oben))
        quantile[feature] = (q_lo, q_hi)

    return quantile


# =============================================================================
# RANDOM TREE SAMPLING
# =============================================================================

def sample_random_tree(quantile, feature_namen, aktions_nummern):
    """
    Sampelt einen zufaelligen Tree der Tiefe 2.

    Struktur:
      - Wurzelknoten + 2 Kindknoten (3 Splits insgesamt)
      - 4 Blaetter mit jeweils einer Aktion

    Designentscheidungen:
      - Features pro Split unabhaengig gesampelt (Wiederholung erlaubt)
      - Schwellen aus den IS-Quantilen des jeweiligen Features
      - Aktionen: 4 verschiedene aus 7 (np.random.choice mit replace=False)
    """
    # Feature-Auswahl (mit Wiederholung)
    f_root  = str(np.random.choice(feature_namen))
    f_left  = str(np.random.choice(feature_namen))
    f_right = str(np.random.choice(feature_namen))

    # Schwellen aus IS-Quantilen des jeweiligen Features
    t_root  = float(np.random.uniform(*quantile[f_root]))
    t_left  = float(np.random.uniform(*quantile[f_left]))
    t_right = float(np.random.uniform(*quantile[f_right]))

    # 4 verschiedene Aktionen ohne Wiederholung
    aktionen = np.random.choice(aktions_nummern, size=4, replace=False)

    tree = {
        "feature":  f_root,
        "schwelle": t_root,
        "links": {
            "feature":  f_left,
            "schwelle": t_left,
            "links":  {"aktion": int(aktionen[0])},
            "rechts": {"aktion": int(aktionen[1])},
        },
        "rechts": {
            "feature":  f_right,
            "schwelle": t_right,
            "links":  {"aktion": int(aktionen[2])},
            "rechts": {"aktion": int(aktionen[3])},
        },
    }
    return tree


# =============================================================================
# RANDOM SEARCH FUER EINEN SEED
# =============================================================================

def random_search_einzelner_seed(seed, n_trees, quantile,
                                 dax_renditen, zusatzdaten,
                                 sektor_dispersion,
                                 backtest_start, backtest_ende_is):
    """
    Fuehrt n_trees Random-Samples + Backtest fuer einen Seed durch.
    Gibt zurueck: DataFrame mit allen Ergebnissen, bester Tree, bester Sharpe.

    Benutzt die globalen Konstanten KAPPA und REBALANCE_FREQUENZ aus dem
    KONFIGURATIONS-Block am Dateianfang.
    """
    np.random.seed(seed)

    ergebnisse = []
    bester_sharpe = -np.inf
    bester_tree = None

    for tree_id in tqdm(range(n_trees), desc=f"Seed {seed}"):
        # 1. Zufalls-Tree
        tree = sample_random_tree(quantile, FEATURE_NAMEN, AKTIONS_NUMMERN)

        # 2. Backtest auf IS
        bt_log = backtest(
            tree=tree,
            dax_renditen=dax_renditen,
            zusatzdaten=zusatzdaten,
            sektor_dispersion=sektor_dispersion,
            start_datum=backtest_start,
            end_datum=backtest_ende_is,
            kappa=KAPPA,
            rebalance_frequenz=REBALANCE_FREQUENZ,
        )

        # 3. Metriken aus IS-Tagesrenditen
        returns_is = renditen_aus_wertreihe(bt_log["V_tree"])
        m = berechne_metriken(returns_is, label="tmp")

        # 4. Wie viele verschiedene Aktionen kann der Tree strukturell erreichen?
        #    Strukturell aus dem Tree, NICHT mehr ueber das Backtest-Log:
        #    nunique() haette den erzwungenen Warmup-Hold mitgezaehlt.
        #    Aendert die Sieger-Auswahl nicht (Auswahl nach Sharpe/V_end/V_avg).
        n_aktionen_used = zaehle_erreichbare_aktionen(tree)

        # 5. Zeile fuer die CSV-Logdatei
        zeile = {
            "tree_id":          tree_id,
            "sharpe_is":        m["sharpe"],
            "cagr_is":          m["cagr"],
            "vol_is":           m["vol_ann"],
            "maxdd_is":         m["max_dd"],
            "v_end_is":         m["V_end"],
            "v_avg_is":         m["V_avg"],
            "n_aktionen_used":  n_aktionen_used,
            "f_root":  tree["feature"],
            "t_root":  tree["schwelle"],
            "f_left":  tree["links"]["feature"],
            "t_left":  tree["links"]["schwelle"],
            "f_right": tree["rechts"]["feature"],
            "t_right": tree["rechts"]["schwelle"],
            "a_ll":    tree["links"]["links"]["aktion"],
            "a_lr":    tree["links"]["rechts"]["aktion"],
            "a_rl":    tree["rechts"]["links"]["aktion"],
            "a_rr":    tree["rechts"]["rechts"]["aktion"],
        }
        ergebnisse.append(zeile)

        # 6. Bester Tree updaten (NaN-Sharpes ueberspringen)
        if not np.isnan(m["sharpe"]) and m["sharpe"] > bester_sharpe:
            bester_sharpe = m["sharpe"]
            bester_tree = tree

    return pd.DataFrame(ergebnisse), bester_tree, bester_sharpe


# =============================================================================
# MAIN
# =============================================================================

if __name__ == "__main__":
    print("=" * 65)
    print("BAUSTEIN 8: RANDOM SEARCH ueber Trees der Tiefe 2")
    print("=" * 65)
    print(f"Konfiguration: N_TREES={N_TREES}, SEEDS={SEEDS}")
    print(f"Transaktionskosten kappa  = {KAPPA:.4f} ({KAPPA*10000:.0f} bp)")
    print(f"Rebalance-Frequenz        = {REBALANCE_FREQUENZ} Tag(e)")
    print(f"Output-Ordner             = {OUTPUT_ORDNER}")
    # 1. Daten laden
    print("\nLade Daten...")
    (dax_renditen, zusatzdaten,
     sektor_dispersion, portfolio_features) = lade_daten()

    # 2. Backtest-Fenster (IS only)
    backtest_start   = max(dax_renditen.index[0], portfolio_features.index[0])
    backtest_ende_is = SPLIT_DATUM - pd.Timedelta(days=1)
    print(f"Backtest-Fenster (IS): "
          f"{backtest_start.date()} bis {backtest_ende_is.date()}")

    # 3. Schwellen-Quantile aus IS
    print("\nBerechne IS-Quantile fuer Schwellen-Sampling...")
    quantile = berechne_schwellen_quantile(
        portfolio_features, SPLIT_DATUM,
        FEATURE_NAMEN, QUANTIL_UNTEN, QUANTIL_OBEN,
    )
    for feature, (q_lo, q_hi) in quantile.items():
        print(f"  {feature:25s}: [{q_lo:+.4f}, {q_hi:+.4f}]")

    # 4. Output-Ordner anlegen
    os.makedirs(OUTPUT_ORDNER, exist_ok=True)

    # 5. Random Search pro Seed
    beste_trees   = {}
    beste_sharpes = {}

    t_start = time.time()
    for seed in SEEDS:
        print("\n" + "-" * 65)
        print(f"Random Search mit Seed {seed}...")
        print("-" * 65)

        df, bester_tree, bester_sharpe = random_search_einzelner_seed(
            seed=seed,
            n_trees=N_TREES,
            quantile=quantile,
            dax_renditen=dax_renditen,
            zusatzdaten=zusatzdaten,
            sektor_dispersion=sektor_dispersion,
            backtest_start=backtest_start,
            backtest_ende_is=backtest_ende_is,
        )

        # CSV speichern
        csv_pfad = os.path.join(OUTPUT_ORDNER, f"random_search_seed{seed}.csv")
        df.to_csv(csv_pfad, index=False)
        print(f"  Gespeichert: {csv_pfad}")
        print(f"  Bester Sharpe IS: {bester_sharpe:.4f}")

        beste_trees[seed]   = bester_tree
        beste_sharpes[seed] = bester_sharpe

    # 6. Beste Trees als JSON
    json_pfad = os.path.join(OUTPUT_ORDNER, "beste_trees.json")
    with open(json_pfad, "w") as f:
        json.dump({str(k): v for k, v in beste_trees.items()}, f, indent=2)
    print(f"\nBeste Trees gespeichert: {json_pfad}")

    # 7. Zusammenfassung
    t_total = time.time() - t_start
    print("\n" + "=" * 65)
    print("ZUSAMMENFASSUNG")
    print("=" * 65)
    print(f"Anzahl Seeds:        {len(SEEDS)}")
    print(f"Trees pro Seed:      {N_TREES}")
    print(f"KAPPA:               {KAPPA:.4f} ({KAPPA*10000:.0f} bp)")
    print(f"REBALANCE_FREQUENZ:  {REBALANCE_FREQUENZ}")
    print(f"Gesamt-Laufzeit:     {t_total/60:.1f} min ({t_total:.0f} s)")
    print(f"\nBeste Sharpes pro Seed (IS):")
    for seed, sharpe in beste_sharpes.items():
        print(f"  Seed {seed:>4d}: {sharpe:.4f}")

    sharpes = list(beste_sharpes.values())
    print(f"\nMittelwert: {np.mean(sharpes):.4f}")
    if len(sharpes) > 1:
        print(f"Std:        {np.std(sharpes, ddof=1):.4f}")
    print(f"Min/Max:    {min(sharpes):.4f} / {max(sharpes):.4f}")

    # Zusammenfassung auch als Textdatei
    summary_pfad = os.path.join(OUTPUT_ORDNER, "zusammenfassung.txt")
    with open(summary_pfad, "w") as f:
        f.write("Random Search Zusammenfassung\n")
        f.write("=" * 50 + "\n")
        f.write(f"N_TREES:             {N_TREES}\n")
        f.write(f"SEEDS:               {SEEDS}\n")
        f.write(f"KAPPA:               {KAPPA:.4f} "
                f"({KAPPA*10000:.0f} bp)\n")
        f.write(f"REBALANCE_FREQUENZ:  {REBALANCE_FREQUENZ}\n")
        f.write(f"Backtest IS:         {backtest_start.date()} "
                f"bis {backtest_ende_is.date()}\n")
        f.write(f"Laufzeit:            {t_total/60:.1f} min\n\n")
        f.write("Beste Sharpes pro Seed:\n")
        for seed, sharpe in beste_sharpes.items():
            f.write(f"  Seed {seed}: {sharpe:.4f}\n")
        f.write(f"\nMittelwert: {np.mean(sharpes):.4f}\n")
        if len(sharpes) > 1:
            f.write(f"Std:        {np.std(sharpes, ddof=1):.4f}\n")

    print(f"\nZusammenfassung gespeichert: {summary_pfad}")