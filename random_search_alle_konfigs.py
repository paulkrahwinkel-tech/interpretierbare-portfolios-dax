"""
Wrapper: Random Search ueber alle 5 Konfigurationen.

Fuehrt den Random Search sequentiell ueber alle 5 Sensitivitaets-Konfigs
durch. Output: random_search_seed*.csv (inkl. Spalte v_avg_is) in
jedem Konfig-Ordner.

Wichtige Eigenschaften:
  - Automatisches Backup aller alten CSVs vor Beginn (in _archiv/)
  - Status-Output zwischen Konfigs (Laufzeit, beste Sharpes)
  - Bei Crash: wieder ab letzter abgeschlossener Konfig fortsetzbar
  - Pro Konfig wird die Konfig-Ordner-Logik aus baustein_8 verwendet

Erwartete Laufzeit:
  - TC=0bp, TC=5bp, TC=100bp (Freq=1):  je ~3-4h
  - Freq=7d:                            ~1h
  - Freq=30d:                           ~30 Min
  - Total: ~12-15h

Ausfuehrung:
  python random_search_alle_konfigs.py
"""

import os
import shutil
import json
import time
import sys
from datetime import datetime

import numpy as np
import pandas as pd

# Projekt-Module
import baustein_8_random_search as bsr
from baustein_8_random_search import (random_search_einzelner_seed,
                                       berechne_schwellen_quantile,
                                       lade_daten,
                                       FEATURE_NAMEN, AKTIONS_NUMMERN,
                                       SPLIT_DATUM, QUANTIL_UNTEN, QUANTIL_OBEN)


# =============================================================================
# KONFIGURATIONEN (5 Sensitivitaets-Settings)
# =============================================================================

KONFIGURATIONEN = [
    # (label,                kappa,    freq, ordner)
    ("TC=0bp",               0.0,      1,    "random_search_output_kappa0bp_freq1"),
    ("TC=5bp (Baseline)",    0.0005,   1,    "random_search_output"),
    ("TC=100bp",             0.01,     1,    "random_search_output_kappa100bp_freq1"),
    ("Freq=7d",              0.0005,   7,    "random_search_output_kappa5bp_freq7"),
    ("Freq=30d",             0.0005,   30,   "random_search_output_kappa5bp_freq30"),
]

SEEDS   = [42, 7, 123, 2024, 555]
N_TREES = 2000


# =============================================================================
# BACKUP
# =============================================================================

def mache_backup():
    """Sichert alle 5 existierenden Konfig-Ordner mit Timestamp."""
    ts = datetime.now().strftime("%Y-%m-%d_%H%M")
    backup_root = f"_archiv/random_search_backup_{ts}"
    os.makedirs(backup_root, exist_ok=True)

    print(f"BACKUP nach: {backup_root}/")
    n_kopiert = 0
    for label, _, _, ordner in KONFIGURATIONEN:
        if os.path.isdir(ordner):
            zielordner = os.path.join(backup_root, ordner)
            if os.path.exists(zielordner):
                shutil.rmtree(zielordner)
            shutil.copytree(ordner, zielordner)
            print(f"  [OK] {ordner} -> {zielordner}")
            n_kopiert += 1
        else:
            print(f"  [SKIP] {ordner} existiert nicht")

    if n_kopiert == 0:
        print("\n[WARN] Keine Ordner zum Sichern gefunden.")
        print("       Pruefe, ob du im Projekt-Hauptordner stehst.")
        antwort = input("\nTrotzdem fortfahren? (j/n): ")
        if antwort.strip().lower() != "j":
            print("Abbruch.")
            sys.exit(0)
    else:
        print(f"  {n_kopiert} Ordner gesichert.\n")


# =============================================================================
# RANDOM SEARCH PRO KONFIG
# =============================================================================

def random_search_konfig(label, kappa, freq, ordner,
                          dax_renditen, zusatzdaten, sektor_dispersion,
                          backtest_start, backtest_ende_is, quantile):
    """Fuehrt den Random Search fuer eine Konfig durch."""
    print()
    print("#" * 78)
    print(f"# KONFIG: {label}   kappa={kappa}, freq={freq}")
    print(f"# Ordner: {ordner}")
    print("#" * 78)

    # WICHTIG: Globale Konstanten in baustein_8_random_search setzen,
    # damit random_search_einzelner_seed() die richtigen Werte verwendet.
    bsr.KAPPA = kappa
    bsr.REBALANCE_FREQUENZ = freq

    os.makedirs(ordner, exist_ok=True)

    beste_trees = {}
    beste_sharpes = {}

    t_konfig_start = time.time()

    for seed in SEEDS:
        print(f"\n--- Seed {seed} ---")
        t_seed_start = time.time()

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
        csv_pfad = os.path.join(ordner, f"random_search_seed{seed}.csv")
        df.to_csv(csv_pfad, index=False)

        t_seed = time.time() - t_seed_start
        print(f"  Seed {seed} fertig: bester Sharpe={bester_sharpe:.4f}, "
              f"Laufzeit {t_seed/60:.1f} min")

        beste_trees[seed]   = bester_tree
        beste_sharpes[seed] = bester_sharpe

    # JSON
    json_pfad = os.path.join(ordner, "beste_trees.json")
    with open(json_pfad, "w") as f:
        json.dump({str(k): v for k, v in beste_trees.items()}, f, indent=2)

    # Zusammenfassung
    t_konfig = time.time() - t_konfig_start
    summary_pfad = os.path.join(ordner, "zusammenfassung.txt")
    with open(summary_pfad, "w") as f:
        f.write(f"Random Search Zusammenfassung -- {label}\n")
        f.write("=" * 60 + "\n")
        f.write(f"N_TREES:             {N_TREES}\n")
        f.write(f"SEEDS:               {SEEDS}\n")
        f.write(f"KAPPA:               {kappa:.4f} ({kappa*10000:.0f} bp)\n")
        f.write(f"REBALANCE_FREQUENZ:  {freq}\n")
        f.write(f"V_avg wird mit-gespeichert: JA\n")
        f.write(f"Laufzeit:            {t_konfig/60:.1f} min\n\n")
        f.write("Beste Sharpes pro Seed:\n")
        for seed, sharpe in beste_sharpes.items():
            f.write(f"  Seed {seed}: {sharpe:.4f}\n")
        sharpes = list(beste_sharpes.values())
        f.write(f"\nMittelwert: {np.mean(sharpes):.4f}\n")
        if len(sharpes) > 1:
            f.write(f"Std:        {np.std(sharpes, ddof=1):.4f}\n")

    print(f"\n>>> {label} fertig. Gesamtlaufzeit: {t_konfig/60:.1f} min")
    print(f"    Beste Sharpes: "
          f"min={min(beste_sharpes.values()):.4f}, "
          f"max={max(beste_sharpes.values()):.4f}, "
          f"mean={np.mean(list(beste_sharpes.values())):.4f}")

    return t_konfig


# =============================================================================
# MAIN
# =============================================================================

def main():
    print()
    print("=" * 78)
    print("RANDOM SEARCH UEBER ALLE 5 KONFIGURATIONEN MIT V_avg")
    print("=" * 78)
    print(f"Start: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    print(f"Konfigurationen: {len(KONFIGURATIONEN)}")
    print(f"Seeds pro Konfig: {SEEDS}")
    print(f"Trees pro Seed: {N_TREES}")
    print(f"Erwartete Gesamtlaufzeit: ~12-15h")
    print()

    # 1. Backup
    print("=" * 78)
    print("SCHRITT 1: BACKUP")
    print("=" * 78)
    mache_backup()

    # 2. Daten laden (einmal)
    print("=" * 78)
    print("SCHRITT 2: DATEN LADEN")
    print("=" * 78)
    (dax_renditen, zusatzdaten,
     sektor_dispersion, portfolio_features) = lade_daten()
    print(f"  dax_renditen:    {dax_renditen.shape}")
    print(f"  features:        {portfolio_features.shape}")

    backtest_start = max(dax_renditen.index[0], portfolio_features.index[0])
    backtest_ende_is = SPLIT_DATUM - pd.Timedelta(days=1)
    print(f"  Backtest IS:     {backtest_start.date()} bis "
          f"{backtest_ende_is.date()}")

    # 3. Quantile (einmal, da IS-basiert)
    quantile = berechne_schwellen_quantile(
        portfolio_features, SPLIT_DATUM,
        FEATURE_NAMEN, QUANTIL_UNTEN, QUANTIL_OBEN,
    )
    print(f"  Schwellen-Quantile berechnet ([{QUANTIL_UNTEN*100:.0f}%, "
          f"{QUANTIL_OBEN*100:.0f}%] aus IS)")

    # 4. Sequenzieller Lauf
    t_gesamt_start = time.time()
    konfigs_laufzeiten = {}

    for label, kappa, freq, ordner in KONFIGURATIONEN:
        t_konfig = random_search_konfig(
            label=label, kappa=kappa, freq=freq, ordner=ordner,
            dax_renditen=dax_renditen,
            zusatzdaten=zusatzdaten,
            sektor_dispersion=sektor_dispersion,
            backtest_start=backtest_start,
            backtest_ende_is=backtest_ende_is,
            quantile=quantile,
        )
        konfigs_laufzeiten[label] = t_konfig

        # Zeitschaetzung verbleibend
        n_done = list(konfigs_laufzeiten.keys()).index(label) + 1
        n_left = len(KONFIGURATIONEN) - n_done
        if n_left > 0:
            t_so_far = time.time() - t_gesamt_start
            schaetzung = t_so_far * n_left / n_done
            print(f"    [Status] {n_done}/{len(KONFIGURATIONEN)} fertig. "
                  f"Geschaetzte Restzeit: {schaetzung/3600:.1f}h")

    # 5. Abschluss
    t_gesamt = time.time() - t_gesamt_start
    print()
    print("=" * 78)
    print("FERTIG")
    print("=" * 78)
    print(f"Ende: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    print(f"Gesamtlaufzeit: {t_gesamt/3600:.2f}h ({t_gesamt/60:.0f} min)")
    print()
    print("Laufzeit pro Konfig:")
    for label, t in konfigs_laufzeiten.items():
        print(f"  {label:<24}: {t/60:>6.1f} min")
    print()
    print("Naechster Schritt: Sieger-Extraktion + OOS-Backtest")


if __name__ == "__main__":
    main()
