"""
Skript A: Sieger-Extraktion aus den Random-Search-Ergebnissen.

Liest pro Konfiguration die fuenf Seed-CSVs und extrahiert je Konfig die drei
Sieger nach den Kriterien Sharpe_is, V_end_is und V_avg_is (Variante B). Die
Sieger werden ueber (seed, tree_id) dedupliziert. Eine alternative Auswahl pro
Seed (Variante A) ist implementiert, aber per Flag in KONFIGS deaktiviert.

Inputs:
  random_search_output*/random_search_seed*.csv   (5 Konfig-Ordner)

Outputs:
  sieger_output/sieger_<konfig>.json              (pro Konfig)
  sieger_output/unique_trees_alle_konfigs.json    (Input fuer Skript B)
  sieger_output/master_report.txt                 (Uebersicht)
"""

import os
import json
import pandas as pd
import numpy as np

from baustein_5_tree_infrastruktur import zaehle_erreichbare_aktionen


# =============================================================================
# KONFIGURATION
# =============================================================================

# (konfig_name, ordner_name, mache_variante_A)
KONFIGS = [
    ("TC_0bp",       "random_search_output_kappa0bp_freq1",  False),
    ("TC_5bp",       "random_search_output",                  False),
    ("TC_100bp",     "random_search_output_kappa100bp_freq1", False),
    ("Freq_7d",      "random_search_output_kappa5bp_freq7",   False),
    ("Freq_30d",     "random_search_output_kappa5bp_freq30",  False),
]

KRITERIEN = ["sharpe_is", "v_end_is", "v_avg_is"]
SEEDS = [42, 7, 123, 2024, 555]
OUTPUT_ORDNER = "sieger_output"


# =============================================================================
# HILFSFUNKTIONEN
# =============================================================================

def csv_zeile_zu_tree(row):
    """
    Wandelt eine flache CSV-Zeile in die verschachtelte Tree-Struktur,
    wie sie Baustein 5/7 erwartet.

    Eingabe: pd.Series mit Spalten f_root, t_root, f_left, t_left,
             f_right, t_right, a_ll, a_lr, a_rl, a_rr
    Ausgabe: dict mit 'feature'/'schwelle' an Splits und 'aktion' an Blaettern
    """
    return {
        "feature":  row["f_root"],
        "schwelle": float(row["t_root"]),
        "links": {
            "feature":  row["f_left"],
            "schwelle": float(row["t_left"]),
            "links":  {"aktion": int(row["a_ll"])},
            "rechts": {"aktion": int(row["a_lr"])},
        },
        "rechts": {
            "feature":  row["f_right"],
            "schwelle": float(row["t_right"]),
            "links":  {"aktion": int(row["a_rl"])},
            "rechts": {"aktion": int(row["a_rr"])},
        },
    }


def lade_konfig_daten(ordner):
    """
    Laedt alle 5 Seed-CSVs eines Konfig-Ordners, fuegt 'seed'-Spalte hinzu
    und konkateniert zu einem grossen DataFrame (10 000 Zeilen).
    """
    teile = []
    for seed in SEEDS:
        pfad = os.path.join(ordner, f"random_search_seed{seed}.csv")
        if not os.path.exists(pfad):
            raise FileNotFoundError(f"Fehlt: {pfad}")
        df = pd.read_csv(pfad)
        df["seed"] = seed
        teile.append(df)
    return pd.concat(teile, ignore_index=True)


def extrahiere_sieger_zeile(zeile):
    """
    Wandelt eine pandas Series (eine Sieger-Zeile) in ein JSON-konformes
    Dict mit allen relevanten Infos.

    n_aktionen_used wird strukturell aus dem Tree berechnet. Die gleichnamige
    Spalte der CSV wird BEWUSST ignoriert: sie stammt aus dem kontaminierten
    IS-nunique (inkl. erzwungenem Warmup-Hold) und ist veraltet.
    """
    tree = csv_zeile_zu_tree(zeile)
    return {
        "seed":            int(zeile["seed"]),
        "tree_id":         int(zeile["tree_id"]),
        "n_aktionen_used": zaehle_erreichbare_aktionen(tree),
        "metriken_is": {
            "sharpe_is": float(zeile["sharpe_is"]),
            "cagr_is":   float(zeile["cagr_is"]),
            "vol_is":    float(zeile["vol_is"]),
            "maxdd_is":  float(zeile["maxdd_is"]),
            "v_end_is":  float(zeile["v_end_is"]),
            "v_avg_is":  float(zeile["v_avg_is"]),
        },
        "tree": tree,
    }

# =============================================================================
# HAUPT-LOGIK PRO KONFIG
# =============================================================================

def verarbeite_konfig(konfig_name, ordner, mache_variante_a):
    """
    Verarbeitet eine Konfig: laedt Daten, extrahiert Sieger aus Variante B
    (immer) und Variante A (nur falls mache_variante_a=True), und baut
    die Liste der unique Trees fuer den OOS-Backtest.
    """
    print(f"\n--- Konfig: {konfig_name} ({ordner}) ---")
    df = lade_konfig_daten(ordner)
    print(f"  Trees geladen: {len(df)}")

    # NaN-Check pro Kriterium (sollten 0 sein, aber sicher ist sicher)
    nan_drops = {}
    for k in KRITERIEN:
        n_nan = int(df[k].isna().sum())
        nan_drops[k] = n_nan
        if n_nan > 0:
            print(f"  WARNUNG: {n_nan} NaN in {k}")

    # ---------- Variante B: gepoolt, 3 Sieger ----------
    variante_b = {}
    for k in KRITERIEN:
        df_clean = df.dropna(subset=[k])
        idx = df_clean[k].idxmax()
        sieger = extrahiere_sieger_zeile(df_clean.loc[idx])
        variante_b[k] = sieger
        m = sieger["metriken_is"]
        print(f"  B[{k:10s}]: seed={sieger['seed']:4d} "
              f"tree_id={sieger['tree_id']:4d} | "
              f"sharpe={m['sharpe_is']:.4f}  "
              f"v_end={m['v_end_is']:.4f}  "
              f"v_avg={m['v_avg_is']:.4f}")

    # ---------- Variante A: pro Seed (per Flag deaktiviert) ----------
    variante_a = None
    if mache_variante_a:
        variante_a = {}
        for seed in SEEDS:
            df_seed = df[df["seed"] == seed]
            variante_a[f"seed_{seed}"] = {}
            for k in KRITERIEN:
                df_clean = df_seed.dropna(subset=[k])
                idx = df_clean[k].idxmax()
                sieger = extrahiere_sieger_zeile(df_clean.loc[idx])
                variante_a[f"seed_{seed}"][k] = sieger

        # Kurze Konsolen-Zusammenfassung Variante A
        print(f"  A: 5 Seeds x 3 Kriterien = 15 Sieger-Slots extrahiert")

    # ---------- Unique Trees fuer OOS aufbauen ----------
    unique_trees = build_unique_trees(konfig_name, variante_a, variante_b)
    slots_anzahl = 3 + (15 if mache_variante_a else 0)
    print(f"  Slots gesamt: {slots_anzahl}, unique Trees: {len(unique_trees)}")

    return {
        "konfig":                konfig_name,
        "ordner":                ordner,
        "mache_variante_a":      mache_variante_a,
        "n_trees_geladen":       len(df),
        "nan_drops":             nan_drops,
        "variante_A":            variante_a,
        "variante_B":            variante_b,
        "unique_trees_fuer_oos": unique_trees,
    }


# =============================================================================
# UNIQUE-TREES-AUFBAU (Deduplikation ueber (seed, tree_id))
# =============================================================================

def build_unique_trees(konfig_name, variante_a, variante_b):
    """
    Sammelt alle Sieger aus Variante A und B, dedupliziert ueber
    (seed, tree_id), und merkt sich pro Tree, in welchen Slots er gewinnt.
    """
    unique = {}  # key = (seed, tree_id) -> tree-eintrag

    def add(sieger, vorkommen_label):
        key = (sieger["seed"], sieger["tree_id"])
        if key not in unique:
            unique[key] = {
                "key":             f"{konfig_name}__seed{key[0]}__tree{key[1]}",
                "konfig":          konfig_name,
                "seed":            key[0],
                "tree_id":         key[1],
                "n_aktionen_used": sieger["n_aktionen_used"],
                "metriken_is":     sieger["metriken_is"],
                "tree":            sieger["tree"],
                "vorkommen":       [],
            }
        unique[key]["vorkommen"].append(vorkommen_label)

    # Variante B
    for k, sieger in variante_b.items():
        add(sieger, f"B_{k}")

    # Variante A (nur TC=5bp)
    if variante_a is not None:
        for seed_key, krit_dict in variante_a.items():
            for k, sieger in krit_dict.items():
                add(sieger, f"A_{seed_key}_{k}")

    return list(unique.values())


# =============================================================================
# MAIN
# =============================================================================

def main():
    os.makedirs(OUTPUT_ORDNER, exist_ok=True)

    print("=" * 70)
    print("SKRIPT A: SIEGER-EXTRAKTION")
    print("=" * 70)

    alle_konfigs = {}
    alle_unique_trees = []

    for konfig_name, ordner, mache_a in KONFIGS:
        konfig_data = verarbeite_konfig(konfig_name, ordner, mache_a)
        alle_konfigs[konfig_name] = konfig_data

        # Pro-Konfig-JSON schreiben
        out_path = os.path.join(OUTPUT_ORDNER, f"sieger_{konfig_name}.json")
        with open(out_path, "w") as f:
            json.dump(konfig_data, f, indent=2)
        print(f"  -> {out_path}")

        alle_unique_trees.extend(konfig_data["unique_trees_fuer_oos"])

    # ---------- Master-JSON fuer Skript B ----------
    master_path = os.path.join(OUTPUT_ORDNER, "unique_trees_alle_konfigs.json")
    with open(master_path, "w") as f:
        json.dump({
            "n_total_unique": len(alle_unique_trees),
            "trees":          alle_unique_trees,
        }, f, indent=2)
    print(f"\n[Master] {master_path}: {len(alle_unique_trees)} Trees fuer OOS")

    # ---------- Report-Datei ----------
    lines = []
    lines.append("=" * 70)
    lines.append("SIEGER-EXTRAKTION MASTER-REPORT")
    lines.append("=" * 70)
    lines.append("")

    total_slots = 0
    total_unique = 0
    for konfig_name, _, mache_a in KONFIGS:
        d = alle_konfigs[konfig_name]
        slots = 3 + (15 if mache_a else 0)
        uniques = len(d["unique_trees_fuer_oos"])
        total_slots += slots
        total_unique += uniques
        dedup = (slots - uniques) / slots if slots > 0 else 0
        lines.append(f"{konfig_name:10s}: {slots:2d} Slots -> {uniques:2d} unique "
                     f"(Dedup: {dedup:.0%}) | NaN: {d['nan_drops']}")

    lines.append("")
    lines.append("=" * 70)
    lines.append(f"GESAMT: {total_slots} Sieger-Slots -> {total_unique} unique Trees")
    lines.append(f"Geschaetzte OOS-Laufzeit (Annahme 30s/Tree): "
                 f"~{total_unique * 0.5:.1f} min")
    lines.append("=" * 70)

    text = "\n".join(lines)
    print("\n" + text)
    with open(os.path.join(OUTPUT_ORDNER, "master_report.txt"), "w") as f:
        f.write(text)


if __name__ == "__main__":
    main()