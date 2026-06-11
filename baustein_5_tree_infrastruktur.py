"""
=============================================================================
Baustein 5: Tree-Infrastruktur
=============================================================================

Baut die Datenstruktur und die Hilfsfunktionen fuer Decision Trees.
Wir bauen nur die Werkzeuge, mit denen man spaeter Trees beschreiben, durchlaufen und anzeigen kann.

Drei Kernkomponenten:
  1. Die Tree-Datenstruktur (als verschachteltes Dictionary)
  2. evaluiere_tree() -- gibt fuer Feature-Werte die gewaehlte Aktion zurueck
  3. visualisiere_tree() -- druckt den Tree lesbar aus

Zum Testen: Wir bauen einen handgemachten Tree der Tiefe 2.
"""

import pandas as pd


# =============================================================================
# KONSTANTEN: Die 7 Aktionen mit Klartext-Namen
# =============================================================================
# Ein Dictionary, das Aktions-Nummern auf lesbare Namen abbildet.
# Wird von visualisiere_tree() benutzt.

AKTIONEN = {
    1: "Hold",
    2: "Rebalance auf 1/N",
    3: "Partial Rebalance (50% Richtung 1/N)",
    4: "Defensive Rotation (Vola Top-5 raus, Bottom-5 rein)",
    5: "Momentum Tilt (Mom20d Top-5 rein, Bottom-5 raus)",
    6: "Segment-Tilt (bester ICB-Sektor rein, schlechtester raus)",
    7: "Reversal (Mom5d Top-5 raus, Bottom-5 rein)",
}


# =============================================================================
# FUNKTION 1: evaluiere_tree
# =============================================================================
# Gegeben: ein Tree (Dictionary) und die aktuellen Feature-Werte (Dictionary)
# Gesucht: die Aktions-Nummer, die der Tree fuer diese Features ausgibt
#
# Rekursive Logik:
#   - Wenn der Knoten ein Blatt ist (enthaelt "aktion"): gib die Aktion zurueck
#   - Sonst: schaue welches Feature gesplittet wird, vergleiche mit Schwelle,
#     rufe die Funktion rekursiv auf dem linken oder rechten Subtree auf

def evaluiere_tree(tree, features):
    """
    Durchlaeuft einen Decision Tree und gibt die resultierende Aktion zurueck.

    Parameter:
        tree: Dictionary mit Tree-Struktur (entweder Blatt oder Split-Knoten)
        features: Dictionary mit Feature-Werten, z.B. {"drawdown": -0.08, ...}

    Rueckgabe:
        Integer zwischen 1 und 7 (die gewaehlte Aktion)
    """
    # Abbruchbedingung: Blatt erreicht
    if "aktion" in tree:
        return tree["aktion"]

    # Sonst: Split-Knoten -- welches Feature wird gesplittet?
    feature_name = tree["feature"]
    schwelle = tree["schwelle"]
    feature_wert = features[feature_name]

    # Vergleich und rekursiver Aufruf
    if feature_wert <= schwelle:
        return evaluiere_tree(tree["links"], features)
    else:
        return evaluiere_tree(tree["rechts"], features)

# =============================================================================
# FUNKTION 1b: zaehle_erreichbare_aktionen
# =============================================================================
# Strukturelle Erreichbarkeit: Wie viele VERSCHIEDENE Aktionen kann dieser
# Tree ueberhaupt ausgeben? Voellig unabhaengig von Daten, Backtest, Warmup
# oder Rebalance-Frequenz -- nur aus der Schwellen-Logik des Trees.
#
# Bei einem Tiefe-2-Tree fuehren vier Pfade zu vier Blaettern. Ein Blatt ist
# genau dann unerreichbar, wenn sein Pfad sich logisch widerspricht. Das kann
# nur passieren, wenn ein Kind-Split DASSELBE Feature wie die Wurzel benutzt
# und die Schwelle den passenden Bereich ausschliesst.
# Konvention (wie evaluiere_tree): feature_wert <= schwelle -> links, sonst rechts.

def zaehle_erreichbare_aktionen(tree):
    """
    Gibt die Anzahl verschiedener strukturell erreichbarer Aktionen zurueck.

    Erwartet einen voll besetzten Tiefe-2-Tree (Wurzel + 2 Innen-Splits +
    4 Blaetter), wie ihn sample_random_tree und baseline_tree erzeugen.

    Rueckgabe: int in {1, ..., 4}. Bei 4 verschiedenen Blatt-Aktionen
    (Standard hier) gleichbedeutend mit der Anzahl erreichbarer Blaetter.
    """
    # --- Struktur-Pruefung: laut scheitern statt still falsch zaehlen ---
    assert "feature" in tree, "erwartet einen Split-Knoten als Wurzel"
    links  = tree["links"]
    rechts = tree["rechts"]
    assert "feature" in links and "feature" in rechts, \
        "erwartet Tiefe 2 (beide Kinder sind Splits)"

    # --- Wurzel und die beiden Innen-Splits auslesen ---
    f0, t0 = tree["feature"],   tree["schwelle"]
    fL, tL = links["feature"],  links["schwelle"]
    fR, tR = rechts["feature"], rechts["schwelle"]

    # --- Die vier Blatt-Aktionen mit ihren Pfadbedingungen ---
    a_ll = links["links"]["aktion"]    # f0 <= t0  und  fL <= tL
    a_lr = links["rechts"]["aktion"]   # f0 <= t0  und  fL >  tL
    a_rl = rechts["links"]["aktion"]   # f0 >  t0  und  fR <= tR
    a_rr = rechts["rechts"]["aktion"]  # f0 >  t0  und  fR >  tR

    # --- Erreichbarkeit bestimmen ---
    erreichbar = set()
    erreichbar.add(a_ll)   # immer erreichbar
    erreichbar.add(a_rr)   # immer erreichbar

    # a_lr braucht f0 <= t0 UND fL > tL. Bei gleichem Feature nur moeglich,
    # wenn es einen Wert zwischen tL und t0 gibt, also tL < t0.
    if not (fL == f0 and tL >= t0):
        erreichbar.add(a_lr)

    # a_rl braucht f0 > t0 UND fR <= tR. Bei gleichem Feature nur moeglich,
    # wenn es einen Wert zwischen t0 und tR gibt, also tR > t0.
    if not (fR == f0 and tR <= t0):
        erreichbar.add(a_rl)

    return len(erreichbar)
# =============================================================================
# FUNKTION 2: visualisiere_tree
# =============================================================================
# Druckt den Tree in lesbarer Form aus -- mit Einrueckung,
# damit man die Struktur sofort sieht.
#
# Auch rekursiv: gleiche Logik, gleicher Trick.

def visualisiere_tree(tree, einrueckung=0):
    """
    Druckt einen Decision Tree lesbar aus.

    Parameter:
        tree: Dictionary mit Tree-Struktur
        einrueckung: Wie weit eingerueckt werden soll (wird rekursiv erhoeht)
    """
    # Einrueckung als Leerzeichen
    prefix = "    " * einrueckung

    # Blatt -- einfach die Aktion ausdrucken
    if "aktion" in tree:
        aktion_nummer = tree["aktion"]
        aktion_name = AKTIONEN[aktion_nummer]
        print(f"{prefix}-> Aktion {aktion_nummer}: {aktion_name}")
        return

    # Split-Knoten -- erst die Bedingung, dann links und rechts rekursiv
    feature_name = tree["feature"]
    schwelle = tree["schwelle"]

    print(f"{prefix}WENN {feature_name} <= {schwelle}:")
    visualisiere_tree(tree["links"], einrueckung + 1)
    print(f"{prefix}SONST ({feature_name} > {schwelle}):")
    visualisiere_tree(tree["rechts"], einrueckung + 1)


# =============================================================================
# TEST: Handgemachter Tree der Tiefe 2
# =============================================================================
# Dies ist ein willkuerlicher Tree zum Testen der Infrastruktur.

test_tree = {
    "feature": "drawdown",
    "schwelle": -0.10,
    "links": {
        # Wir sind im Drawdown, jetzt nach Volatilitaet unterscheiden
        "feature": "volatilitaet_20d",
        "schwelle": 0.25,
        "links":  {"aktion": 3},  # Moderate Krise -> Partial Rebalance
        "rechts": {"aktion": 4},  # Heftige Krise -> Defensive Rotation
    },
    "rechts": {
        # Kein groesserer Drawdown, nach Momentum unterscheiden
        "feature": "momentum_20d",
        "schwelle": 0.02,
        "links":  {"aktion": 1},  # Kein Momentum -> Hold
        "rechts": {"aktion": 5},  # Positives Momentum -> Momentum Tilt
    },
}


# =============================================================================
# TEST-LAUF 1: Tree visualisieren
# =============================================================================
if __name__ == "__main__":
    # =========================================================================
    # TEST-LAUF 1: Tree visualisieren
    # =========================================================================
    print("=" * 60)
    print("TEST-TREE (handgemacht)")
    print("=" * 60)
    visualisiere_tree(test_tree)

    # =========================================================================
    # TEST-LAUF 2: Tree auf echte Feature-Werte anwenden
    # =========================================================================
    print("\n" + "=" * 60)
    print("TEST-LAUF: Tree auf historische Tage anwenden")
    print("=" * 60)

    features_df = pd.read_csv("portfolio_features.csv", index_col=0, parse_dates=True)

    test_tage = [
        "2015-08-24",  # Schwarzer Montag China-Crash
        "2020-03-20",  # Corona-Crash
        "2021-06-30",  # Ruhige Phase
        "2024-01-15",  # Neuere Phase
    ]

    for tag in test_tage:
        # Die Feature-Werte an diesem Tag als Dictionary
        features_tag = features_df.loc[tag].to_dict()

        # Tree durchlaufen
        aktion = evaluiere_tree(test_tree, features_tag)

        # Ausgabe
        print(f"\n{tag}:")
        print(f"  drawdown:         {features_tag['drawdown']:+.4f}")
        print(f"  volatilitaet_20d: {features_tag['volatilitaet_20d']:.4f}")
        print(f"  momentum_20d:     {features_tag['momentum_20d']:+.4f}")
        print(f"  -> Aktion {aktion}: {AKTIONEN[aktion]}")

    print("\nFertig!")
