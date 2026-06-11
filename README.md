# Interpretierbare Portfoliooptimierung durch Entscheidungsbäume

Code und Ergebnisdaten zur Bachelorarbeit *„Interpretierbare Portfoliooptimierung
durch Entscheidungsbäume"* (Universität Passau, 2026).

Untersucht wird, wie gut Random-Search-optimierte Entscheidungsbäume der Tiefe 2
als interpretierbare Portfolio-Strategien im DAX-Universum funktionieren und
unter welchen methodischen Bedingungen (Sieger-Auswahlkriterium,
Transaktionskosten, Auswertungsfrequenz) sie die 1/N-Benchmark übertreffen.
Datengrundlage sind 23 DAX-Aktien (Tagesschlusskurse 2010–2025, nach
Datenverfügbarkeits-Filter aus 26 Kandidaten), Train/Test-Split am 2020-01-01.

## Maßgebliche Ergebnisse

Die in der Arbeit berichteten Zahlen entsprechen exakt den mitgelieferten
Ergebnisdateien in `sieger_output/`:

| Datei | Inhalt |
|---|---|
| `oos_metriken.csv` | IS- und OOS-Metriken aller Sieger-Konstellationen, Benchmarks und Baseline |
| `oos_tagesrenditen.csv` | OOS-Tagesrenditen aller Strategien (Sieger, Baseline, 1/N BH, 1/N monatlich) |
| `is_aktionsverteilung.csv` | In-Sample-Aktionsverteilung der Sieger (nur Entscheidungstage) |
| `cross_konfig_helden_tree.csv` | OOS-Metriken des Anschauungsbaums in allen 5 Konfigurationen |
| `cross_konfig_helden_tree_tagesrenditen.csv` | zugehörige Tagesrenditen |
| `sieger_<Konfig>.json` (5 Dateien) | extrahierte Sieger-Trees pro Konfiguration inkl. IS-Metriken |
| `unique_trees_alle_konfigs.json` | deduplizierte Master-Liste der Sieger-Trees (Input für Skript B und C) |

## Datenherkunft und Reproduzierbarkeit

**Wichtiger Hinweis:** Die Kursdaten stammen von Yahoo Finance und werden aus
lizenzrechtlichen Gründen nicht mitgeliefert. Das betrifft die Rohdaten
(`dax_kurse.csv`, `dax_renditen.csv`) ebenso wie alle daraus abgeleiteten
Feature-Dateien.

Nur `baustein_1_bis_4.py` lädt extern (über `yfinance`, `auto_adjust=True`);
alle übrigen Skripte lesen und erzeugen lokale CSV-Dateien. Yahoo Finance
re-adjustiert Kurse rückwirkend (Dividenden, Splits, Datenkorrekturen). Ein
erneuter Download liefert deshalb nicht exakt dieselben Kursreihen wie der
Download, der den Ergebnissen der Arbeit zugrunde liegt. Ein vollständiger
Re-Lauf der Pipeline reproduziert die Methodik, aber nicht bitgenau die Zahlen
der Arbeit. Die maßgeblichen Zahlen sind die CSV-Dateien in `sieger_output/`.

**Direkt aus dem Repository reproduzierbar** sind alle Abbildungen und
Tabellen der Arbeit: `skript_c_plots_tabellen.py` liest ausschließlich
`sieger_output/` und `baseline_tree.py` und benötigt keine Kursdaten.

```
pip3 install pandas numpy matplotlib openpyxl
python3 skript_c_plots_tabellen.py
```

Die Abbildungen werden nach `_plots/` geschrieben (PNG, 300 dpi, und PDF),
die Excel-Tabellen nach `_tabellen/tabellen_arbeit.xlsx`.

## Pipeline und Ausführ-Reihenfolge

Vier Schichten. Für einen vollständigen Re-Lauf (siehe Hinweis oben) gilt die
Reihenfolge:

**Schicht 1 — Datenfundament** (einmalig, benötigt Internet):

```
python3 baustein_1_bis_4.py            # Kurse + Renditen + Basis-Features (yfinance)
python3 baustein_4b_features.py        # erweiterte Portfolio-Features
python3 baustein_4c_aktien_features.py # Aktien-Level-Features (Momentum, Volatilität)
python3 baustein_4d_icb_zuordnung.py   # ICB-Sektor-Zuordnung
python3 baustein_4e_sektor_dispersion.py # Sektor-Renditen + Dispersions-Feature
```

**Schicht 2 — Module** (werden importiert, laufen nicht eigenständig in der
Pipeline): `baseline_tree.py`, `baustein_5_tree_infrastruktur.py`,
`baustein_6_aktionen.py`, `baustein_6b_tilts.py`, `baustein_6c_segment_tilt.py`,
`baustein_7_backtest.py` (Kern-Backtest-Engine, End-of-Day-Konvention).

**Schicht 3 — Random Search** (Laufzeit ca. 12–15 h):

```
python3 random_search_alle_konfigs.py
```

Orchestriert `baustein_8_random_search.py` über alle 5 Konfigurationen und
erzeugt die Ordner `random_search_output*/` (je 5 Seed-CSVs à 2000 Trees).

**Schicht 4 — Auswertung:**

```
python3 skript_a_sieger_extraktion.py  # Sieger je Konfig und Kriterium -> sieger_output/
python3 skript_b_oos_backtest.py       # OOS-Restart-Backtests -> Ergebnis-CSVs
python3 skript_c_plots_tabellen.py     # Abbildungen + Excel-Tabellen
```

**Eigenständig, kein Pipeline-Bestandteil:**
`baustein_6_sanity_tests.py` validiert die Eigenschaften der 7 Aktionen
(Hold-Identität, Summenerhaltung, Long-only, Konvergenz);
`baustein_7b_baseline_backtest.py` backtestet den manuell konstruierten
Baseline-Tree (wird zugleich als Helfer-Modul von Schicht 3 und 4 importiert).

## Zentrale Parameter

| Parameter | Wert |
|---|---|
| Seeds | 42, 7, 123, 2024, 555 |
| Trees pro Seed und Konfiguration | 2 000 |
| Baum-Tiefe | 2 (3 Splits, 4 Blätter) |
| Schwellen-Sampling | aus In-Sample-Quantilen [5 %, 95 %] |
| Train/Test-Split | 2020-01-01 |
| Hold-Warmup | 50 Handelstage |
| Tilt-Stärke (ALPHA_TILT) | 0,20 |
| Konfigurationen | TC_0bp, TC_5bp (Basis), TC_100bp, Freq_7d, Freq_30d |

## Software-Umgebung

Die Ergebnisse wurden erzeugt mit:

| Komponente | Version |
|---|---|
| Python | 3.9.6 (macOS) |
| pandas | 2.3.3 |
| numpy | 2.0.2 |
| matplotlib | 3.9.4 |
| yfinance | 1.2.0 |

Zusätzlich benötigt: `tqdm` (Fortschrittsanzeige in Schicht 3 und Skript B)
und `openpyxl` (Excel-Export in Skript C); für beide liegt keine verifizierte
Versionsangabe vor. Die Ergebnis-CSVs in `sieger_output/` hängen von keinem
der beiden Pakete ab.

## Nicht enthalten

Bewusst nicht Teil des Repositories: die Yahoo-Rohdaten und alle daraus
abgeleiteten Feature-CSVs (Lizenz, siehe oben), die Zwischenergebnisse der
Random Search (`random_search_output*/`, regenerierbar) sowie die erzeugten
Abbildungen und Tabellen (`_plots/`, `_tabellen/`, regenerierbar über
Skript C).
