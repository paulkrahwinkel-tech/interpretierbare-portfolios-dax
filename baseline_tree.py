"""
=============================================================================
Baseline-Tree: Expert-informierter Entscheidungsbaum
=============================================================================

Dieser Tree wurde manuell auf Basis ökonomischer Überlegungen konstruiert.
Er dient als Referenz und Infrastruktur-Test für die Random-Search-Optimierung.

Ökonomische Logik:
  Im Drawdown defensiv handeln — sanft bei geordneter Korrektur,
  aggressiv bei Panik. Im Normalzustand nur handeln, wenn Sektoren
  klare Signale geben.

Design-Entscheidungen:
  Wurzel:      drawdown < -0.08
  Links-Sub:   volatilitaet_20d < 0.25
  Rechts-Sub:  sektor_dispersion_20d < 0.05
  Blätter:     Aktion 3, 4, 1, 6

Ungenutzte Aktionen: 2 (Rebalance auf 1/N), 5 (Momentum Tilt), 7 (Reversal).
"""

# Das Baseline-Tree-Dictionary im selben Format wie in Baustein 5 definiert

baseline_tree = {
    "feature": "drawdown",
    "schwelle": -0.08,
    "links": {
        # Krise (Drawdown < -8%)
        "feature": "volatilitaet_20d",
        "schwelle": 0.25,
        "links":  {"aktion": 3},   # Geordnete Korrektur -> Partial Rebalance
        "rechts": {"aktion": 4},   # Panik-Krise -> Defensive Rotation
    },
    "rechts": {
        # Normalzustand (Drawdown >= -8%)
        "feature": "sektor_dispersion_20d",
        "schwelle": 0.05,
        "links":  {"aktion": 1},   # Kein Sektor-Signal -> Hold
        "rechts": {"aktion": 6},   # Starkes Sektor-Signal -> Segment-Tilt
    },
}


# =============================================================================
# TEST: Baseline-Tree visualisieren
# =============================================================================
# Nutzt die Funktionen aus Baustein 5.

if __name__ == "__main__":
    from baustein_5_tree_infrastruktur import visualisiere_tree, evaluiere_tree, AKTIONEN
    import pandas as pd

    print("=" * 60)
    print("BASELINE-TREE (Expert-informiert, Tiefe 2)")
    print("=" * 60)
    visualisiere_tree(baseline_tree)

    # Test-Lauf an vier charakteristischen Tagen
    print("\n" + "=" * 60)
    print("TEST: Baseline-Tree auf historische Tage anwenden")
    print("=" * 60)

    features_df = pd.read_csv("portfolio_features.csv", index_col=0, parse_dates=True)

    test_tage = [
        "2015-08-24",  # China-Crash
        "2020-03-20",  # Corona-Crash
        "2021-06-30",  # Ruhige Phase
        "2024-01-15",  # Neuere Phase
    ]

    for tag in test_tage:
        features_tag = features_df.loc[tag].to_dict()
        aktion = evaluiere_tree(baseline_tree, features_tag)
        print(f"\n{tag}:")
        print(f"  drawdown:                {features_tag['drawdown']:+.4f}")
        print(f"  volatilitaet_20d:        {features_tag['volatilitaet_20d']:.4f}")
        print(f"  sektor_dispersion_20d:   {features_tag['sektor_dispersion_20d']:.4f}")
        print(f"  -> Aktion {aktion}: {AKTIONEN[aktion]}")

    print("\nFertig!")