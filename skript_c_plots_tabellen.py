"""
Skript C: Erzeugt alle Abbildungen und Excel-Tabellen aus den Ergebnissen
der Skripte A und B.

Inputs (aus sieger_output/):
  - oos_metriken.csv                            (Skript B)
  - oos_tagesrenditen.csv                       (Skript B)
  - unique_trees_alle_konfigs.json              (Skript A)
  - cross_konfig_helden_tree.csv                (Skript B)
  - cross_konfig_helden_tree_tagesrenditen.csv  (Skript B)

Outputs (je als .png mit dpi=300 UND .pdf):
  _plots/
    tree_schema_abstrakt
    tree_baseline
    is_oos_scatter
    sharpe_pro_konfig
    drei_metriken_heatmap
    aktionsverteilung_heatmap
    wertverlauf_tc0bp / _tc5bp / _tc100bp / _freq7d / _freq30d
    trees_tc0bp / _tc5bp / _tc100bp / _freq7d / _freq30d
    anschauungsbaum_detail
    entarteter_baum_detail
    cross_konfig_anschauungsbaum
    wertverhaeltnis_anschauungsbaum
  _tabellen/
    tabellen_arbeit.xlsx (6 Sheets: 5 Konfig + Cross-Konfig)

  -> 20 Plot-Basisnamen insgesamt.

Konventionen:
  - Plots ohne interne Haupttitel; die Beschriftung uebernimmt die
    Bildunterschrift im Fliesstext. Erhalten bleiben funktionale
    Beschriftungen (Achsen, Legenden, Subplot-/Panel-Labels, Colorbar-Labels).
  - Split-Notation in den Tree-Zeichnungen: "<=" (CART-Konvention nach
    Breiman et al. 1984).
"""

import os
import json
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import matplotlib.dates as mdates
from matplotlib.patches import FancyBboxPatch, Circle
from matplotlib.ticker import LogLocator, ScalarFormatter

from baseline_tree import baseline_tree


# =============================================================================
# SETUP - BA-Layout, Pfade, Konstanten
# =============================================================================

PLOT_ORDNER     = "_plots"
TABELLEN_ORDNER = "_tabellen"
SIEGER_ORDNER   = "sieger_output"

# Flache Unterordner-Struktur nach Kapitel + Typ. Sprechende Dateinamen
# bleiben erhalten; os.makedirs legt den uebergeordneten _plots-Ordner mit an.
PLOT_SUB = {
    "kap3":              os.path.join(PLOT_ORDNER, "kap3"),
    "uebersicht":        os.path.join(PLOT_ORDNER, "kap4_uebersicht"),
    "wertverlaeufe":     os.path.join(PLOT_ORDNER, "kap4_wertverlaeufe"),
    "trees":             os.path.join(PLOT_ORDNER, "kap4_trees"),
    "aktionsverteilung": os.path.join(PLOT_ORDNER, "kap4_aktionsverteilungen"),
}
os.makedirs(TABELLEN_ORDNER, exist_ok=True)
for _ordner in PLOT_SUB.values():
    os.makedirs(_ordner, exist_ok=True)

# Schriftart und -groessen fuer BA-Druck.
plt.rcParams.update({
    "font.family":     "serif",
    "font.serif":      ["DejaVu Serif", "Times New Roman", "serif"],
    "font.size":       11,
    "axes.titlesize":  14,
    "axes.labelsize":  12,
    "xtick.labelsize": 11,
    "ytick.labelsize": 11,
    "legend.fontsize": 10,
    "figure.dpi":      100,    # Bildschirm-Vorschau
    "savefig.dpi":     300,    # PNG-Druckqualitaet
    "savefig.bbox":    "tight",
    "pdf.fonttype":    42,     # Echte Fonts (kein Vektor-Pfad-Embedding)
})

# Konfig-Reihenfolge und deutsche Labels
KONFIG_ORDER = ["TC_0bp", "TC_5bp", "TC_100bp", "Freq_7d", "Freq_30d"]
KONFIG_LABELS = {
    "TC_0bp":   "TC = 0 bp",
    "TC_5bp":   "TC = 5 bp",
    "TC_100bp": "TC = 100 bp",
    "Freq_7d":  "Freq = 7d",
    "Freq_30d": "Freq = 30d",
}
KONFIG_LABELS_LANG = {
    "TC_0bp":   "Transaktionskosten 0 bp",
    "TC_5bp":   "Transaktionskosten 5 bp (Grundkonfiguration)",
    "TC_100bp": "Transaktionskosten 100 bp",
    "Freq_7d":  "Rebalancing-Frequenz 7 Tage",
    "Freq_30d": "Rebalancing-Frequenz 30 Tage",
}

# Drei Sieger-Kriterien (Label, Spalten-Suffix, Vorkommen-Substring, Farbe)
KRITERIEN_LISTE = [
    ("Sharpe", "sharpe", "B_sharpe_is", "#1F77B4"),  # Blau
    ("V_end",  "v_end",  "B_v_end_is",  "#FF7F0E"),  # Orange
    ("V_avg",  "v_avg",  "B_v_avg_is",  "#2CA02C"),  # Gruen
]

# Farben fuer Wertverlaufs-Plots
FARBEN = {
    "sharpe":       "#1F77B4",  # Blau
    "v_end":        "#FF7F0E",  # Orange
    "v_avg":        "#2CA02C",  # Gruen
    "baseline":     "#7B3F99",  # Violett (Baseline-Tree)
    "bh":           "#000000",  # Schwarz (1/N BH)
    "bh_monatlich": "#808080",  # Grau (1/N monatlich)
}

# Frequenz-Ebenen fuer den IS-OOS-Scatter (Label, Farbe, Marker)
FREQ_STYLES = {
    1.0:  ("Frequenz = 1 (t\u00e4glich)", "#D62728", "o"),
    7.0:  ("Frequenz = 7 Tage",          "#1F77B4", "s"),
    30.0: ("Frequenz = 30 Tage",         "#2CA02C", "^"),
}

# Deutsche Aktions-Kurzbezeichnungen
AKTIONEN_KURZ = {
    1: "Hold",
    2: "Rebal. 1/N",
    3: "Part. Rebal.",
    4: "Def. Rot.",
    5: "Mom. Tilt",
    6: "Seg. Tilt",
    7: "Reversal",
}

# Deutsche Feature-Labels (fuer Tree-Knoten)
FEATURE_LABELS_DE = {
    "momentum_5d":           "Momentum 5d",
    "momentum_10d":          "Momentum 10d",
    "momentum_20d":          "Momentum 20d",
    "volatilitaet_20d":      "Volatilitaet 20d",
    "drawdown":              "Drawdown",
    "markt_regime":          "Markt-Regime",
    "sektor_dispersion_20d": "Sektor-Dispersion 20d",
}


# =============================================================================
# DATEN LADEN
# =============================================================================

def lade_inputs():
    """Laedt die fuenf Skript-B-Outputs + Master-JSON."""
    df = pd.read_csv(os.path.join(SIEGER_ORDNER, "oos_metriken.csv"))
    df_ret = pd.read_csv(
        os.path.join(SIEGER_ORDNER, "oos_tagesrenditen.csv"),
        index_col=0, parse_dates=True,
    )
    with open(os.path.join(SIEGER_ORDNER,
                           "unique_trees_alle_konfigs.json")) as f:
        master = json.load(f)

    df_cross = pd.read_csv(
        os.path.join(SIEGER_ORDNER, "cross_konfig_helden_tree.csv"),
    )
    df_cross_ret = pd.read_csv(
        os.path.join(SIEGER_ORDNER,
                     "cross_konfig_helden_tree_tagesrenditen.csv"),
        index_col=0, parse_dates=True,
    )
    return df, df_ret, master, df_cross, df_cross_ret


# =============================================================================
# HILFSFUNKTIONEN - Sieger-Selektion aus den DataFrames
# =============================================================================

def get_b_sieger(df, konfig, vorkommen_label):
    """Findet den Variante-B-Sieger einer Konfig nach Kriterium."""
    df_k = df[(df["konfig"] == konfig) & (df["kategorie"] == "sieger")]
    mask = df_k["vorkommen"].fillna("").str.contains(
        vorkommen_label, regex=False,
    )
    df_match = df_k[mask]
    return df_match.iloc[0] if not df_match.empty else None


def get_baseline(df, konfig):
    """Baseline-Tree-Zeile fuer eine Konfig."""
    df_bl = df[(df["konfig"] == konfig) & (df["kategorie"] == "baseline")]
    return df_bl.iloc[0] if not df_bl.empty else None


def get_bh(df):
    """1/N BH-Zeile."""
    return df[df["kategorie"] == "bh"].iloc[0]


def get_bh_monatlich(df, konfig):
    """1/N-monatlich-Zeile fuer eine spezifische Konfig."""
    df_m = df[(df["konfig"] == konfig) & (df["kategorie"] == "bh_monatlich")]
    return df_m.iloc[0] if not df_m.empty else None


def speichere(fig, basisname):
    """Speichert eine Figure als PNG und PDF unter demselben Basisnamen."""
    fig.savefig(f"{basisname}.png")
    fig.savefig(f"{basisname}.pdf")


def _jahres_ticks(ax):
    """
    Einheitliche Zeitachse fuer ALLE Zeitreihen-Plots.

    OOS-Fenster ~2020-2025 (6 Jahre): Jahres-Major-Ticks (horizontal, ein
    Label pro Jahr) statt halbjaehrlicher 45-Grad-Labels. Quartals-Minor-Ticks
    (Apr/Jul/Okt; Jan ist bereits Major) als leises Hilfsraster ohne Label.
    """
    ax.xaxis.set_major_locator(mdates.YearLocator())
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%Y"))
    ax.xaxis.set_minor_locator(mdates.MonthLocator(bymonth=[4, 7, 10]))
    ax.tick_params(axis="x", rotation=0)


# =============================================================================
# HILFSFUNKTION - Erreichbarkeitspruefung Tiefe-2-Tree
# =============================================================================

def pruefe_erreichbarkeit(tree):
    """
    Prueft fuer einen Tiefe-2-Tree, welche Blaetter strukturell erreichbar sind.

    Mathematische Regel (Split-Konvention: feature <= S -> links, sonst rechts):
    Ein Tree-Pfad ist tot, wenn die Wurzel-Bedingung in Kombination mit der
    Kind-Bedingung logisch unerfuellbar ist. Das passiert nur dann, wenn
    Wurzel-Feature == Kind-Feature ist und die Schwellen sich widersprechen.

    Konkret fuer linken Child (Wurzel-ja: feature <= S_R, Child: feature <= S_L):
      - Wenn Root-Feature == Child-Feature und S_R <= S_L:
        Dann impliziert "feature <= S_R" auch "feature <= S_L".
        Pfad (Root_ja, Child_nein) ist tot (rechtes Blatt links unerreichbar).
      - Andere Faelle: kein toter Pfad in dieser Richtung.

    Fuer rechten Child (Wurzel-nein: feature > S_R, Child: feature <= S_RC):
      - Wenn Root-Feature == Child-Feature und S_R >= S_RC:
        Dann impliziert "feature > S_R" auch "feature > S_RC".
        Pfad (Root_nein, Child_ja) ist tot (linkes Blatt rechts unerreichbar).
      - Andere Faelle: kein toter Pfad in dieser Richtung.

    Wenn ein Child gar kein Split ist (sondern direkt ein Blatt mit "aktion"),
    gibt es nur einen Pfad in diese Richtung; Erreichbarkeit ist trivial True.

    Rueckgabe
    ---------
    dict mit den vier Pfad-Erreichbarkeiten:
      - "ll" (Root_ja & Child_ja)    : True/False
      - "lr" (Root_ja & Child_nein)  : True/False
      - "rl" (Root_nein & Child_ja)  : True/False
      - "rr" (Root_nein & Child_nein): True/False
    Falls ein Child kein Split ist, sind die zugehoerigen Eintraege None.
    """
    root_feat = tree["feature"]
    root_S    = tree["schwelle"]
    erg = {"ll": None, "lr": None, "rl": None, "rr": None}

    # Linker Child (Root_ja)
    links = tree["links"]
    if "feature" in links:
        link_feat = links["feature"]
        link_S    = links["schwelle"]
        if link_feat == root_feat and root_S <= link_S:
            erg["ll"] = True       # erreichbar
            erg["lr"] = False      # rechtes Blatt links ist tot
        else:
            erg["ll"] = True
            erg["lr"] = True

    # Rechter Child (Root_nein)
    rechts = tree["rechts"]
    if "feature" in rechts:
        rec_feat = rechts["feature"]
        rec_S    = rechts["schwelle"]
        if rec_feat == root_feat and root_S >= rec_S:
            erg["rl"] = False      # linkes Blatt rechts ist tot
            erg["rr"] = True
        else:
            erg["rl"] = True
            erg["rr"] = True

    return erg


def hat_tote_zweige(tree):
    """Convenience: True wenn mindestens ein Blatt im Tree tot ist."""
    erg = pruefe_erreichbarkeit(tree)
    return any(v is False for v in erg.values())


def anzahl_tote_blaetter(tree):
    """Convenience: Anzahl toter Blaetter im Tree."""
    erg = pruefe_erreichbarkeit(tree)
    return sum(1 for v in erg.values() if v is False)


# =============================================================================
# HILFSFUNKTION - Tree-Zeichner (nominell und reduziert)
# =============================================================================

def _feat_label(feature):
    """Wandelt internen Feature-Namen in deutsches Plot-Label um."""
    return FEATURE_LABELS_DE.get(feature, feature)


def zeichne_tree_nominell(ax, tree, titel="", textsize=10,
                          markiere_tote=True):
    """
    Zeichnet einen Tiefe-2-Tree mit ALLEN 4 Blaettern (nominelle Struktur).

    Schwarz-weisse Darstellung:
      - Knoten/Blaetter: weiss mit schwarzem Rand
      - Tote Blaetter: hellgrau gefuellt (visuell unterscheidbar)
      - Lebende Linien: schwarz, durchgezogen
      - Tote Linien: hellgrau, gestrichelt
      - ja/nein-Labels: schwarz kursiv

    Split-Beschriftung mit "<=" (Konvention: erfuellt -> linker Ast).
    Der Parameter `titel` wird (wenn gesetzt) als Subplot-/Panel-Label genutzt.
    """
    ax.set_xlim(0, 10)
    ax.set_ylim(0, 10)
    ax.axis("off")
    if titel:
        ax.set_title(titel, fontsize=textsize + 1, pad=4)

    erreich = pruefe_erreichbarkeit(tree) if markiere_tote else \
              {"ll": None, "lr": None, "rl": None, "rr": None}

    def _blatt(x, y, aktion, lebt):
        farbe = "#E0E0E0" if lebt is False else "white"
        ax.text(x, y, f"A{aktion}", ha="center", va="center",
                fontsize=textsize,
                bbox=dict(boxstyle="circle,pad=0.35",
                          facecolor=farbe, edgecolor="black",
                          linewidth=0.8))

    def _linien_stil(lebt):
        if lebt is False:
            return {"color": "#A0A0A0", "linewidth": 0.9, "linestyle": "--"}
        return {"color": "black", "linewidth": 0.9, "linestyle": "-"}

    # Root-Box (weiss)
    ax.text(5, 8.7, f"{_feat_label(tree['feature'])}\n\u2264 {tree['schwelle']:.3f}",
            ha="center", va="center", fontsize=textsize,
            bbox=dict(boxstyle="round,pad=0.4",
                      facecolor="white", edgecolor="black",
                      linewidth=0.8))

    # --- Linker Subtree ---
    links = tree["links"]
    ax.plot([4.5, 2.5], [8.0, 6.0], color="black", linewidth=0.9)
    ax.text(3.2, 7.0, "ja", ha="center", fontsize=textsize - 1,
            color="black", style="italic")

    if "feature" in links:
        ax.text(2.5, 5.3,
                f"{_feat_label(links['feature'])}\n\u2264 {links['schwelle']:.3f}",
                ha="center", va="center", fontsize=textsize,
                bbox=dict(boxstyle="round,pad=0.4",
                          facecolor="white", edgecolor="black",
                          linewidth=0.8))
        ax.plot([2.0, 1.0], [4.7, 2.5], **_linien_stil(erreich["ll"]))
        ax.plot([3.0, 4.0], [4.7, 2.5], **_linien_stil(erreich["lr"]))
        _blatt(1.0, 1.9, links["links"]["aktion"],  erreich["ll"])
        _blatt(4.0, 1.9, links["rechts"]["aktion"], erreich["lr"])
    else:
        _blatt(2.5, 5.3, links["aktion"], None)

    # --- Rechter Subtree ---
    rechts = tree["rechts"]
    ax.plot([5.5, 7.5], [8.0, 6.0], color="black", linewidth=0.9)
    ax.text(6.8, 7.0, "nein", ha="center", fontsize=textsize - 1,
            color="black", style="italic")

    if "feature" in rechts:
        ax.text(7.5, 5.3,
                f"{_feat_label(rechts['feature'])}\n\u2264 {rechts['schwelle']:.3f}",
                ha="center", va="center", fontsize=textsize,
                bbox=dict(boxstyle="round,pad=0.4",
                          facecolor="white", edgecolor="black",
                          linewidth=0.8))
        ax.plot([7.0, 6.0], [4.7, 2.5], **_linien_stil(erreich["rl"]))
        ax.plot([8.0, 9.0], [4.7, 2.5], **_linien_stil(erreich["rr"]))
        _blatt(6.0, 1.9, rechts["links"]["aktion"],  erreich["rl"])
        _blatt(9.0, 1.9, rechts["rechts"]["aktion"], erreich["rr"])
    else:
        _blatt(7.5, 5.3, rechts["aktion"], None)


def zeichne_tree_reduziert(ax, tree, titel="", textsize=10):
    """
    Zeichnet die reduzierte effektive Struktur eines Trees (schwarz-weiss):
    Tote Pfade werden weggekuerzt. Wenn ein Child nur einen erreichbaren
    Pfad hat, wird der Child als direktes Blatt (das erreichbare) dargestellt.

    Split-Beschriftung mit "<=" (Konvention: erfuellt -> linker Ast).
    """
    ax.set_xlim(0, 10)
    ax.set_ylim(0, 10)
    ax.axis("off")
    if titel:
        ax.set_title(titel, fontsize=textsize + 1, pad=4)

    erreich = pruefe_erreichbarkeit(tree)

    def _blatt(x, y, aktion):
        ax.text(x, y, f"A{aktion}", ha="center", va="center",
                fontsize=textsize,
                bbox=dict(boxstyle="circle,pad=0.35",
                          facecolor="white", edgecolor="black",
                          linewidth=0.8))

    # Root-Box (weiss)
    ax.text(5, 8.7, f"{_feat_label(tree['feature'])}\n\u2264 {tree['schwelle']:.3f}",
            ha="center", va="center", fontsize=textsize,
            bbox=dict(boxstyle="round,pad=0.4",
                      facecolor="white", edgecolor="black",
                      linewidth=0.8))

    # --- Linker Subtree (reduziert) ---
    links = tree["links"]
    ax.plot([4.5, 2.5], [8.0, 6.0], color="black", linewidth=0.9)
    ax.text(3.2, 7.0, "ja", ha="center", fontsize=textsize - 1,
            color="black", style="italic")

    if "feature" in links:
        ll_lebt = erreich["ll"]
        lr_lebt = erreich["lr"]
        if ll_lebt and lr_lebt:
            ax.text(2.5, 5.3,
                    f"{_feat_label(links['feature'])}\n\u2264 {links['schwelle']:.3f}",
                    ha="center", va="center", fontsize=textsize,
                    bbox=dict(boxstyle="round,pad=0.4",
                              facecolor="white", edgecolor="black",
                              linewidth=0.8))
            ax.plot([2.0, 1.0], [4.7, 2.5], color="black", linewidth=0.9)
            ax.plot([3.0, 4.0], [4.7, 2.5], color="black", linewidth=0.9)
            _blatt(1.0, 1.9, links["links"]["aktion"])
            _blatt(4.0, 1.9, links["rechts"]["aktion"])
        elif ll_lebt:
            _blatt(2.5, 5.3, links["links"]["aktion"])
        else:
            _blatt(2.5, 5.3, links["rechts"]["aktion"])
    else:
        _blatt(2.5, 5.3, links["aktion"])

    # --- Rechter Subtree (reduziert) ---
    rechts = tree["rechts"]
    ax.plot([5.5, 7.5], [8.0, 6.0], color="black", linewidth=0.9)
    ax.text(6.8, 7.0, "nein", ha="center", fontsize=textsize - 1,
            color="black", style="italic")

    if "feature" in rechts:
        rl_lebt = erreich["rl"]
        rr_lebt = erreich["rr"]
        if rl_lebt and rr_lebt:
            ax.text(7.5, 5.3,
                    f"{_feat_label(rechts['feature'])}\n\u2264 {rechts['schwelle']:.3f}",
                    ha="center", va="center", fontsize=textsize,
                    bbox=dict(boxstyle="round,pad=0.4",
                              facecolor="white", edgecolor="black",
                              linewidth=0.8))
            ax.plot([7.0, 6.0], [4.7, 2.5], color="black", linewidth=0.9)
            ax.plot([8.0, 9.0], [4.7, 2.5], color="black", linewidth=0.9)
            _blatt(6.0, 1.9, rechts["links"]["aktion"])
            _blatt(9.0, 1.9, rechts["rechts"]["aktion"])
        elif rl_lebt:
            _blatt(7.5, 5.3, rechts["links"]["aktion"])
        else:
            _blatt(7.5, 5.3, rechts["rechts"]["aktion"])
    else:
        _blatt(7.5, 5.3, rechts["aktion"])


def zeichne_tree_schema(ax, textsize=12):
    """
    Zeichnet ein ABSTRAKTES Tiefe-2-Schema (Abb. 3.1, Kap. 3).

    Generische Beschriftung statt konkreter DAX-Features:
      - drei innere Knoten mit eigenen Splits x_{j_1..3} <= theta_{1..3}
        (die Indizes betonen: jeder Knoten waehlt ein eigenes Feature j
         und eine eigene Schwelle theta)
      - vier Blaetter mit generischen Aktionen a_1..a_4

    Gleicher Box/Kreis-Stil wie die konkreten Tree-Zeichnungen, damit
    Schema und Anwendungsbaeume visuell zusammengehoeren.
    """
    ax.set_xlim(0, 10)
    ax.set_ylim(0, 10)
    ax.axis("off")

    def _knoten(x, y, text):
        ax.text(x, y, text, ha="center", va="center", fontsize=textsize,
                bbox=dict(boxstyle="round,pad=0.4",
                          facecolor="white", edgecolor="black",
                          linewidth=0.8))

    def _blatt(x, y, text):
        ax.text(x, y, text, ha="center", va="center", fontsize=textsize,
                bbox=dict(boxstyle="circle,pad=0.35",
                          facecolor="white", edgecolor="black",
                          linewidth=0.8))

    # Wurzel
    _knoten(5, 8.7, r"$x_{j_1} \leq \theta_1$")

    # Linker Ast
    ax.plot([4.5, 2.5], [8.0, 6.0], color="black", linewidth=0.9)
    ax.text(3.2, 7.0, "ja", ha="center", fontsize=textsize - 1,
            color="black", style="italic")
    _knoten(2.5, 5.3, r"$x_{j_2} \leq \theta_2$")
    ax.plot([2.0, 1.0], [4.7, 2.5], color="black", linewidth=0.9)
    ax.plot([3.0, 4.0], [4.7, 2.5], color="black", linewidth=0.9)
    _blatt(1.0, 1.9, r"$a_1$")
    _blatt(4.0, 1.9, r"$a_2$")

    # Rechter Ast
    ax.plot([5.5, 7.5], [8.0, 6.0], color="black", linewidth=0.9)
    ax.text(6.8, 7.0, "nein", ha="center", fontsize=textsize - 1,
            color="black", style="italic")
    _knoten(7.5, 5.3, r"$x_{j_3} \leq \theta_3$")
    ax.plot([7.0, 6.0], [4.7, 2.5], color="black", linewidth=0.9)
    ax.plot([8.0, 9.0], [4.7, 2.5], color="black", linewidth=0.9)
    _blatt(6.0, 1.9, r"$a_3$")
    _blatt(9.0, 1.9, r"$a_4$")


def plot_tree_schema(basisname):
    """Abb. 3.1: abstraktes Tiefe-2-Schema als eigene Datei."""
    fig, ax = plt.subplots(figsize=(6.5, 5.5))
    zeichne_tree_schema(ax, textsize=13)
    plt.tight_layout()
    speichere(fig, basisname)
    plt.close(fig)
    print(f"  [ABB 3.1 SCHEMA] {basisname}.png/.pdf")


# =============================================================================
# PLOT: Sharpe OOS pro Konfig und Sieger-Kriterium
# =============================================================================

def plot_sharpe_pro_konfig(df, basisname):
    """
    X = 5 Konfigs, gruppierte Saeulen = 3 Sieger-Kriterien + Baseline-Tree.
    Absolute Sharpe-OOS-Werte ab Nulllinie (ehrliche Saeulen-Basis), dazu
    die horizontale 1/N-BH-Referenzlinie. Keine Verbindungslinien mehr (die
    x-Kategorien mischen TC- und Frequenz-Achse, eine Linie waere irrefuehrend).
    """
    fig, ax = plt.subplots(figsize=(11, 6.5))
    x = np.arange(len(KONFIG_ORDER))

    # Vier Saeulen-Serien: die drei Kriteriums-Sieger + der Baseline-Tree.
    # vorkommen_label = None markiert die Baseline (andere Selektions-Funktion).
    serien = [(f"Sieger nach {lbl} IS", vk, col)
              for (lbl, _, vk, col) in KRITERIEN_LISTE]
    serien.append(("Baseline-Tree", None, FARBEN["baseline"]))

    n_serien      = len(serien)          # 4 Saeulen pro Konfig-Gruppe
    balken_breite = 0.8 / n_serien       # Gruppe fuellt 80 % des Konfig-Slots

    werte_max = 0.0
    for i, (label, vorkommen_label, color) in enumerate(serien):
        y = []
        for konfig in KONFIG_ORDER:
            if vorkommen_label is None:                 # Baseline-Zeile
                row = get_baseline(df, konfig)
            else:                                        # Sieger nach Kriterium
                row = get_b_sieger(df, konfig, vorkommen_label)
            y.append(row["sharpe_oos"] if row is not None else np.nan)
        # Versatz zentriert die vier Saeulen symmetrisch um die Konfig-Position.
        versatz = (i - (n_serien - 1) / 2) * balken_breite
        ax.bar(x + versatz, y, width=balken_breite, label=label,
               color=color, edgecolor="black", linewidth=0.6)
        werte_max = max(werte_max, np.nanmax(y))

    bh_s = get_bh(df)["sharpe_oos"]
    ax.axhline(y=bh_s, color=FARBEN["bh"], linestyle="--", linewidth=2,
               label=f"1/N BH (Referenz: {bh_s:.4f})", zorder=5)

    ax.set_xticks(x)
    ax.set_xticklabels([KONFIG_LABELS[k] for k in KONFIG_ORDER])
    ax.set_ylabel("Sharpe Ratio (Out-of-Sample)")
    ax.set_ylim(0, max(werte_max, bh_s) * 1.12)   # Nulllinie -> keine Verzerrung
    # Legende oberhalb der Achse: Saeulen fuellen die Flaeche, innen kein Platz.
    ax.legend(loc="lower center", bbox_to_anchor=(0.5, 1.01),
              ncol=3, framealpha=0.95)
    ax.grid(True, axis="y", alpha=0.3)
    plt.tight_layout()

    speichere(fig, basisname)
    plt.close(fig)
    print(f"  [SHARPE PRO KONFIG] {basisname}.png/.pdf")


# =============================================================================
# PLOT: Drei-Metriken-Heatmap (Sieger vs. 1/N BH)
# =============================================================================

def plot_drei_metriken_heatmap(df, basisname):
    """15 Zeilen (5 Konfig x 3 Kriterium), 3 Spalten (Sharpe/V_end/V_avg-Diff)."""
    bh = get_bh(df)
    bh_s, bh_ve, bh_va = bh["sharpe_oos"], bh["v_end_oos"], bh["v_avg_oos"]

    zeilen_labels = []
    matrix = []
    for konfig in KONFIG_ORDER:
        for label, _, vorkommen_label, _ in KRITERIEN_LISTE:
            row = get_b_sieger(df, konfig, vorkommen_label)
            zeilen_labels.append(
                f"{KONFIG_LABELS[konfig].replace(chr(10), ' ')} \u2013 {label}"
            )
            if row is None:
                matrix.append([np.nan, np.nan, np.nan])
            else:
                matrix.append([
                    row["sharpe_oos"] - bh_s,
                    row["v_end_oos"]  - bh_ve,
                    row["v_avg_oos"]  - bh_va,
                ])
    matrix = np.array(matrix)

    vmax = 0.20
    fig, ax = plt.subplots(figsize=(9.5, 11))
    im = ax.imshow(matrix, cmap="RdYlGn", vmin=-vmax, vmax=vmax, aspect="auto")

    ax.set_xticks(range(3))
    ax.set_xticklabels(["Sharpe-Diff.", "$V_{\\mathrm{end}}$-Diff.",
                        "$V_{\\mathrm{avg}}$-Diff."])
    ax.set_yticks(range(len(zeilen_labels)))
    ax.set_yticklabels(zeilen_labels)

    for i in range(matrix.shape[0]):
        for j in range(matrix.shape[1]):
            val = matrix[i, j]
            if not np.isnan(val):
                text_color = "white" if abs(val) > 0.6 * vmax else "black"
                ax.text(j, i, f"{val:+.3f}",
                        ha="center", va="center",
                        color=text_color, fontsize=10)

    for i in range(3, len(zeilen_labels), 3):
        ax.axhline(y=i - 0.5, color="black", linewidth=0.6)

    # Grün/Rot-Bedeutung wandert ins Colorbar-Label (Legende der Heatmap).
    fig.colorbar(
        im, ax=ax,
        label="Differenz zur 1/N-BH-Referenz, OOS "
              "(gr\u00fcn = Sieger besser, rot = 1/N besser)",
    )
    plt.tight_layout()

    speichere(fig, basisname)
    plt.close(fig)
    print(f"  [DREI-METRIKEN-HEATMAP] {basisname}.png/.pdf")

def plot_drei_metriken_heatmap_is(df, basisname):
    """
    IS-Pendant zur OOS-Heatmap: 15 Zeilen (5 Konfig x 3
    Kriterium), 3 Spalten (Sharpe/V_end/V_avg-Differenz zur 1/N-BH-IS-Referenz).

    Die IS-Differenzen sind selektions-
    optimistisch -- jeder Sieger wurde auf maximalen IS-Wert gesiebt und schlaegt
    1/N in-sample daher per Konstruktion (flaechig gruen). Die Aussage entsteht
    erst im Kontrast zur OOS-Heatmap (Backtest-Overfitting). Eigene, datengetriebene
    Farbskala, weil die IS-Differenzen (v.a. V_end/V_avg) eine Groessenordnung
    ueber den OOS-Differenzen liegen.
    """
    bh = get_bh(df)
    bh_s, bh_ve, bh_va = bh["sharpe_is"], bh["v_end_is"], bh["v_avg_is"]

    zeilen_labels = []
    matrix = []
    for konfig in KONFIG_ORDER:
        for label, _, vorkommen_label, _ in KRITERIEN_LISTE:
            row = get_b_sieger(df, konfig, vorkommen_label)
            zeilen_labels.append(
                f"{KONFIG_LABELS[konfig].replace(chr(10), ' ')} \u2013 {label}"
            )
            if row is None:
                matrix.append([np.nan, np.nan, np.nan])
            else:
                matrix.append([
                    row["sharpe_is"] - bh_s,
                    row["v_end_is"]  - bh_ve,
                    row["v_avg_is"]  - bh_va,
                ])
    matrix = np.array(matrix)

    # Datengetriebene, symmetrische Skala (0 bleibt neutral/gelb) -> ehrliche Colorbar
    vmax = float(np.nanmax(np.abs(matrix)))
    vmax = np.ceil(vmax * 10) / 10

    fig, ax = plt.subplots(figsize=(9.5, 11))
    im = ax.imshow(matrix, cmap="RdYlGn", vmin=-vmax, vmax=vmax, aspect="auto")

    ax.set_xticks(range(3))
    ax.set_xticklabels(["Sharpe-Diff.", "$V_{\\mathrm{end}}$-Diff.",
                        "$V_{\\mathrm{avg}}$-Diff."])
    ax.set_yticks(range(len(zeilen_labels)))
    ax.set_yticklabels(zeilen_labels)

    for i in range(matrix.shape[0]):
        for j in range(matrix.shape[1]):
            val = matrix[i, j]
            if not np.isnan(val):
                text_color = "white" if abs(val) > 0.6 * vmax else "black"
                ax.text(j, i, f"{val:+.3f}",
                        ha="center", va="center",
                        color=text_color, fontsize=10)

    for i in range(3, len(zeilen_labels), 3):
        ax.axhline(y=i - 0.5, color="black", linewidth=0.6)

    fig.colorbar(
        im, ax=ax,
        label="Differenz zur 1/N-BH-Referenz, In-Sample "
              "(gr\u00fcn = Sieger besser, rot = 1/N besser)",
    )
    plt.tight_layout()

    speichere(fig, basisname)
    plt.close(fig)
    print(f"  [DREI-METRIKEN-HEATMAP IS] {basisname}.png/.pdf  (vmax={vmax:.2f})")

# =============================================================================
# PLOT (5 Dateien): Wertverlaufs-Plots pro Konfig
# =============================================================================

def plot_wertverlauf_einzeln(df, df_ret, konfig, basisname):
    """
    Ein Wertverlaufs-Plot fuer EINE Konfig (6 Linien, Log-Skala):
      Sieger Sharpe/V_end/V_avg, Baseline-Tree, 1/N BH, 1/N monatlich.
    Linien zusaetzlich ueber Linienstil getrennt (Graustufen-Druck): die drei
    Sieger durchgezogen/gestrichelt/strichpunktiert, Baseline gepunktet,
    1/N BH dick durchgezogen (Anker), 1/N monatlich locker gestrichelt.
    """
    fig, ax = plt.subplots(figsize=(11, 6.5))

    krit_linestyles = ["-", "-", "-"]   # Variante B: alle Sieger durchgezogen, Farbe trennt
    for i, (label, _, vorkommen_label, color) in enumerate(KRITERIEN_LISTE):
        row = get_b_sieger(df, konfig, vorkommen_label)
        if row is None or row["key"] not in df_ret.columns:
            continue
        renditen = df_ret[row["key"]].dropna()
        wertkurve = (1 + renditen).cumprod()
        ax.plot(wertkurve.index, wertkurve.values,
                label=f"Sieger nach {label}",
                color=color, linewidth=1.1, linestyle=krit_linestyles[i])

    # Baseline-Tree
    bl = get_baseline(df, konfig)
    if bl is not None and bl["key"] in df_ret.columns:
        renditen = df_ret[bl["key"]].dropna()
        wertkurve = (1 + renditen).cumprod()
        ax.plot(wertkurve.index, wertkurve.values,
                label="Baseline-Tree",
                color=FARBEN["baseline"], linewidth=1.1, linestyle="-")

    # 1/N BH (Anker: dick und durchgezogen)
    if "1n_bh" in df_ret.columns:
        renditen = df_ret["1n_bh"].dropna()
        wertkurve = (1 + renditen).cumprod()
        ax.plot(wertkurve.index, wertkurve.values,
                label="1/N Buy-and-Hold",
                color=FARBEN["bh"], linewidth=1.8, linestyle="-")

    # 1/N monatlich (locker gestrichelt -> nicht mit V_end-Strichen verwechselbar)
    key_mon = f"1n_monatlich_{konfig}"
    if key_mon in df_ret.columns:
        renditen = df_ret[key_mon].dropna()
        wertkurve = (1 + renditen).cumprod()
        ax.plot(wertkurve.index, wertkurve.values,
                label="1/N monatlich rebalanciert",
                color=FARBEN["bh_monatlich"], linewidth=1.1,
                linestyle="-")

    ax.set_yscale("log")
    ax.set_ylabel("Portfoliowert (logarithmische Skala, Startwert = 1)")
    ax.legend(loc="upper left", framealpha=0.95)
    ax.grid(True, which="major", alpha=0.3)
    ax.grid(True, which="minor", alpha=0.12)

    ax.yaxis.set_major_locator(
        LogLocator(base=10.0, subs=(1.0, 1.5, 2.0, 3.0, 5.0, 7.0)),
    )
    ax.yaxis.set_major_formatter(ScalarFormatter())

    _jahres_ticks(ax)
    plt.tight_layout()

    speichere(fig, basisname)
    plt.close(fig)
    print(f"  [WERTVERLAUF-{konfig}] {basisname}.png/.pdf")
# =============================================================================
# PLOT (pro Konfig): Tree-Strukturen der unique Sieger der jeweiligen Konfig
# =============================================================================

def _primary_kriterium_index(vorkommen_list):
    """Primaeres Sieger-Kriterium: Sharpe (0) < V_end (1) < V_avg (2)."""
    if any("B_sharpe_is" in v for v in vorkommen_list):
        return 0
    if any("B_v_end_is" in v for v in vorkommen_list):
        return 1
    if any("B_v_avg_is" in v for v in vorkommen_list):
        return 2
    return 99


def _kriterien_label(vorkommen_list):
    """Vorkommen-Liste -> lesbares Sieger-Label, z.B. 'Sharpe / V_end'."""
    labels = []
    if any("B_sharpe_is" in v for v in vorkommen_list):
        labels.append("Sharpe")
    if any("B_v_end_is" in v for v in vorkommen_list):
        labels.append("V_end")
    if any("B_v_avg_is" in v for v in vorkommen_list):
        labels.append("V_avg")
    return " / ".join(labels) if labels else "?"


def _krit_dateisuffix(vorkommen_list):
    """Kompakter Datei-Suffix aus den Sieger-Kriterien, z.B. 'sharpe_vend'."""
    teile = []
    if any("B_sharpe_is" in v for v in vorkommen_list):
        teile.append("sharpe")
    if any("B_v_end_is" in v for v in vorkommen_list):
        teile.append("vend")
    if any("B_v_avg_is" in v for v in vorkommen_list):
        teile.append("vavg")
    return "_".join(teile) if teile else "unbekannt"


def plot_trees_pro_konfig(master, konfig, prefix):
    """
    Eine Datei PRO unique Sieger-Tree dieser Konfig (kein Panel-Titel),
    sortiert nach Sharpe -> V_end -> V_avg.

    Das Sieger-Kriterium und die Kennzahlen (seed, tree_id, n_aktionen,
    tote Blaetter) wandern in die Word-Bildunterschrift; zur direkten
    Uebernahme wird pro Datei eine Caption-Hilfszeile in die Konsole gedruckt.
    Der Dateiname kodiert Konfig/Kriterium/seed/tree, damit jede Datei
    eindeutig ihrer Beschriftung zuordenbar ist.
    """
    trees_dieser_konfig = [e for e in master["trees"]
                           if e["konfig"] == konfig]
    if not trees_dieser_konfig:
        print(f"  [WARN] Keine Sieger-Trees fuer Konfig {konfig}.")
        return

    trees_sortiert = sorted(
        trees_dieser_konfig,
        key=lambda e: _primary_kriterium_index(e["vorkommen"]),
    )

    for entry in trees_sortiert:
        krit_label  = _kriterien_label(entry["vorkommen"])    # 'Sharpe / V_end'
        krit_suffix = _krit_dateisuffix(entry["vorkommen"])   # 'sharpe_vend'
        tote        = anzahl_tote_blaetter(entry["tree"])
        basisname   = (f"{prefix}_{krit_suffix}"
                       f"_seed{entry['seed']}_t{entry['tree_id']}")

        fig, ax = plt.subplots(figsize=(6.0, 5.5))
        zeichne_tree_nominell(ax, entry["tree"], titel="",
                              textsize=11, markiere_tote=True)
        plt.tight_layout()
        speichere(fig, basisname)
        plt.close(fig)

        # Caption-Hilfszeile (Metrik + Kennzahlen) zum Uebernehmen in Word.
        print(f"  [TREE] {os.path.basename(basisname)}")
        print(f"         {krit_label}-Sieger | {KONFIG_LABELS_LANG[konfig]} | "
              f"seed={entry['seed']}, tree_id={entry['tree_id']}, "
              f"n_aktionen={entry['n_aktionen_used']}, tote Blaetter={tote}")


def plot_baseline_tree(basisname):
    """Separate Datei fuer den Baseline-Tree (deterministisch, expertengestuetzt)."""
    fig, ax = plt.subplots(figsize=(6.0, 5.5))
    zeichne_tree_nominell(
        ax, baseline_tree, titel="", textsize=11, markiere_tote=False,
    )
    plt.tight_layout()
    speichere(fig, basisname)
    plt.close(fig)
    print(f"  [BASELINE-TREE] {basisname}.png/.pdf")


# =============================================================================
# PLOT: Aktionsverteilung Heatmap
# =============================================================================

def plot_aktionsverteilung_heatmap(df, basisname):
    """Alle Sieger + Baseline + 1/N BH, 7 Aktions-Spalten."""
    rows_data, rows_labels = [], []

    for konfig in KONFIG_ORDER:
        for label, _, vorkommen_label, _ in KRITERIEN_LISTE:
            row = get_b_sieger(df, konfig, vorkommen_label)
            if row is None:
                continue
            rows_labels.append(f"{konfig} / {label}")
            rows_data.append([row[f"anteil_aktion_{a}"] for a in range(1, 8)])

    for konfig in KONFIG_ORDER:
        row = get_baseline(df, konfig)
        if row is None:
            continue
        rows_labels.append(f"Baseline {konfig}")
        rows_data.append([row[f"anteil_aktion_{a}"] for a in range(1, 8)])

    bh = get_bh(df)
    rows_labels.append("1/N BH")
    rows_data.append([bh[f"anteil_aktion_{a}"] for a in range(1, 8)])

    matrix = np.array(rows_data)
    fig, ax = plt.subplots(figsize=(10, max(7, 0.35 * len(rows_labels))))
    im = ax.imshow(matrix, cmap="Blues", vmin=0, vmax=1, aspect="auto")

    ax.set_xticks(range(7))
    ax.set_xticklabels([f"A{a}\n{AKTIONEN_KURZ[a]}" for a in range(1, 8)],
                       fontsize=11)
    ax.set_yticks(range(len(rows_labels)))
    ax.set_yticklabels(rows_labels, fontsize=10)

    for i in range(matrix.shape[0]):
        for j in range(matrix.shape[1]):
            val = matrix[i, j]
            if val > 0.01:
                text_color = "white" if val > 0.5 else "black"
                ax.text(j, i, f"{val*100:.0f}%", ha="center", va="center",
                        color=text_color, fontsize=9)

    fig.colorbar(im, ax=ax, label="Anteil der Aktion an Entscheidungstagen")
    plt.tight_layout()

    speichere(fig, basisname)
    plt.close(fig)
    print(f"  [AKTIONSVERTEILUNG] {basisname}.png/.pdf")


# =============================================================================
# PLOT: Anschauungsbaum-Detail (Freq=7d V_avg-Sieger)
# =============================================================================

def _plot_aktionsverteilung_einzeln(row, basisname):
    """
    Aktionsverteilung eines EINZELNEN Trees als Balken, eigene Datei,
    KEIN Titel (die Beschriftung 'Aktionsverteilung OOS' gehoert in die
    Bildunterschrift). Genutzt von beiden Detail-Plots.
    """
    aktionen = list(range(1, 8))
    anteile  = [row[f"anteil_aktion_{a}"] for a in aktionen]
    labels   = [f"A{a}\n{AKTIONEN_KURZ[a]}" for a in aktionen]

    fig, ax = plt.subplots(figsize=(9.0, 4.5))
    bars = ax.bar(aktionen, anteile,
                  color="steelblue", edgecolor="black", linewidth=0.8)
    ax.set_xticks(aktionen)
    ax.set_xticklabels(labels, fontsize=10)
    ax.set_ylabel("Anteil OOS-Lauf")
    ax.set_ylim(0, 1.05)
    ax.grid(True, axis="y", alpha=0.3)
    for bar, anteil in zip(bars, anteile):
        if anteil > 0.005:
            ax.text(bar.get_x() + bar.get_width() / 2,
                    bar.get_height() + 0.02,
                    f"{anteil*100:.1f}%",
                    ha="center", fontsize=9)
    plt.tight_layout()
    speichere(fig, basisname)
    plt.close(fig)


def plot_anschauungsbaum_detail(df, master, pfad_struktur, pfad_verteilung):
    """
    Anschauungsbaum (Freq_7d V_avg-Sieger), aufgeteilt in ZWEI Dateien:
      - Tree-Struktur (kein Titel)         -> pfad_struktur
      - Aktionsverteilung OOS (kein Titel) -> pfad_verteilung
    Keine toten Zweige. Kennzahlen (IS/OOS) gehoeren in die Bildunterschrift.
    """
    key_substring = "Freq_7d__seed42__tree1111"
    tree_eintrag = next(
        (e for e in master["trees"] if key_substring in e["key"]),
        None,
    )
    if tree_eintrag is None:
        print(f"  [WARN] Anschauungsbaum ({key_substring}) nicht gefunden.")
        return

    row = df[df["key"] == tree_eintrag["key"]].iloc[0]

    # --- Datei 1: Tree-Struktur (Einzelbaum, kein Titel) ---
    fig, ax = plt.subplots(figsize=(6.0, 5.5))
    zeichne_tree_nominell(ax, tree_eintrag["tree"], titel="",
                          textsize=12, markiere_tote=False)
    plt.tight_layout()
    speichere(fig, pfad_struktur)
    plt.close(fig)
    print(f"  [ANSCHAUUNGSBAUM-STRUKTUR] {pfad_struktur}.png/.pdf")

    # --- Datei 2: Aktionsverteilung ---
    _plot_aktionsverteilung_einzeln(row, pfad_verteilung)
    print(f"  [ANSCHAUUNGSBAUM-AKTIONSVERTEILUNG] {pfad_verteilung}.png/.pdf")


# =============================================================================
# PLOT: Entarteter Baum Detail (nominelle + reduzierte Struktur)
# =============================================================================

def plot_reduzierter_baum_detail(df, master, pfad_struktur, pfad_verteilung):
    """
    Entarteter Baum (TC_5bp Sharpe-/V_end-Sieger), aufgeteilt in ZWEI Dateien:
      - Struktur-Vergleich nominell|reduziert (GEPAART, kein Panel-Titel)
                                                -> pfad_struktur
      - Aktionsverteilung OOS (kein Titel)      -> pfad_verteilung

    Das Nebeneinander nominell/reduziert IST das Entartungs-Argument, deshalb
    bleiben beide in einer Abbildung. Die Panel-Bedeutung (links nominell,
    graue Blaetter unerreichbar; rechts reduziert, tote Pfade gekuerzt) und
    die Kennzahlen gehoeren in die Bildunterschrift.
    """
    key_substring = "TC_5bp__seed7__tree191"
    tree_eintrag = next(
        (e for e in master["trees"] if key_substring in e["key"]),
        None,
    )
    if tree_eintrag is None:
        print(f"  [WARN] Entarteter Baum ({key_substring}) nicht gefunden.")
        return

    row = df[df["key"] == tree_eintrag["key"]].iloc[0]

    # --- Datei 1: Struktur-Vergleich (nominell links, reduziert rechts) ---
    fig, axes = plt.subplots(1, 2, figsize=(12, 5.5))
    zeichne_tree_nominell(axes[0], tree_eintrag["tree"], titel="",
                          textsize=12, markiere_tote=True)
    zeichne_tree_reduziert(axes[1], tree_eintrag["tree"], titel="",
                           textsize=12)
    plt.tight_layout()
    speichere(fig, pfad_struktur)
    plt.close(fig)
    print(f"  [ENTARTETER-BAUM-STRUKTUR] {pfad_struktur}.png/.pdf")

    # --- Datei 2: Aktionsverteilung ---
    _plot_aktionsverteilung_einzeln(row, pfad_verteilung)
    print(f"  [ENTARTETER-BAUM-AKTIONSVERTEILUNG] {pfad_verteilung}.png/.pdf")


# =============================================================================
# PLOT: Cross-Konfig-Anwendung des Anschauungsbaums
# =============================================================================

def plot_cross_konfig_anschauungsbaum(df_cross_ret, df, basisname):
    """
    Wertkurven des Anschauungsbaums in allen 5 Konfigs + 1/N BH als Referenz.
    Log-Skala. Konfigs zusaetzlich ueber Linienstil getrennt (Graustufen-Druck);
    1/N BH dick durchgezogen. Anmerkung zur konfig-invarianten 1/N-BH-Referenz
    gehoert in die Bildunterschrift.
    """
    konfig_farben = {
        "TC_0bp":   "#1F77B4",
        "TC_5bp":   "#FF7F0E",
        "TC_100bp": "#D62728",
        "Freq_7d":  "#2CA02C",
        "Freq_30d": "#9467BD",
    }
    konfig_linestyles = {
        "TC_0bp":   "-",
        "TC_5bp":   "-",
        "TC_100bp": "-",
        "Freq_7d":  "-",
        "Freq_30d": "-",
    }

    fig, ax = plt.subplots(figsize=(11, 6.5))

    for konfig in KONFIG_ORDER:
        if konfig not in df_cross_ret.columns:
            continue
        renditen = df_cross_ret[konfig].dropna()
        wertkurve = (1 + renditen).cumprod()
        label_extra = ""
        ax.plot(wertkurve.index, wertkurve.values,
                label=f"Anschauungsbaum in "
                      f"{KONFIG_LABELS[konfig].replace(chr(10), ' ')}"
                      f"{label_extra}",
                color=konfig_farben[konfig], linewidth=1.1,
                linestyle=konfig_linestyles[konfig])

    pfad_ret_oos = os.path.join(SIEGER_ORDNER, "oos_tagesrenditen.csv")
    df_ret_oos = pd.read_csv(pfad_ret_oos, index_col=0, parse_dates=True)
    if "1n_bh" in df_ret_oos.columns:
        renditen_bh = df_ret_oos["1n_bh"].dropna()
        wertkurve_bh = (1 + renditen_bh).cumprod()
        ax.plot(wertkurve_bh.index, wertkurve_bh.values,
                label="1/N Buy-and-Hold (konfig-invariant)",
                color="black", linewidth=1.8, linestyle="-")

    ax.set_yscale("log")
    ax.set_ylabel("Portfoliowert (logarithmische Skala, Startwert = 1)")
    ax.legend(loc="upper left", framealpha=0.95, fontsize=9)
    ax.grid(True, which="major", alpha=0.3)
    ax.grid(True, which="minor", alpha=0.12)

    ax.yaxis.set_major_locator(
        LogLocator(base=10.0, subs=(1.0, 1.5, 2.0, 3.0, 5.0, 7.0)),
    )
    ax.yaxis.set_major_formatter(ScalarFormatter())

    _jahres_ticks(ax)

    plt.tight_layout()
    speichere(fig, basisname)
    plt.close(fig)
    print(f"  [CROSS-KONFIG-ANSCHAUUNGSBAUM] {basisname}.png/.pdf")

# =============================================================================
# PLOT (NEU): IS-OOS-Sharpe-Scatter der 12 Sieger (Abb. 4.2)
# =============================================================================

def plot_is_oos_scatter(df, basisname):
    """
    Streudiagramm IS-Sharpe (x) vs. OOS-Sharpe (y) der 12 Sieger.

    Zweck: die negative IS-OOS-Korrelation als Dekomposition zeigen (Frequenz-
    Cluster), NICHT als Tree-Level-Gesetz. Datenpunkte einheitlich gross,
    Faerbung/Form nach Frequenz-Ebene. 1/N BH als eigener Punkt (x=IS, y=OOS)
    mit Stern-Marker. Cluster-Mittelwerte gehoeren in die
    Bildunterschrift und werden in die Konsole gedruckt, aber nicht im Plot
    markiert. Entarteter Baum seed7/191 (3x) und Anschauungs-
    baum seed42/1111 annotiert. BEWUSST keine Regressionsgerade.
    """
    sieger = df[df["kategorie"] == "sieger"].copy()
    bh = get_bh(df)
    bh_is, bh_oos = bh["sharpe_is"], bh["sharpe_oos"]

    fig, ax = plt.subplots(figsize=(9.5, 7))

    cluster_mittel = []          # (Label, IS-Mittel, OOS-Mittel) nur fuer Caption
    for freq, (label, farbe, marker) in FREQ_STYLES.items():
        grp = sieger[sieger["freq"] == freq]
        if grp.empty:
            continue
        ax.scatter(grp["sharpe_is"], grp["sharpe_oos"],
                   s=70, c=farbe, marker=marker, edgecolors="black",
                   linewidths=0.6, alpha=0.85, label=label, zorder=3)
        mx, my = grp["sharpe_is"].mean(), grp["sharpe_oos"].mean()
        cluster_mittel.append((label, mx, my))

    # 1/N BH als eigener Punkt (x=IS, y=OOS) -- deutlich abgesetzter Stern
    ax.scatter(bh_is, bh_oos, s=240, c="black", marker="*",
               edgecolors="black", linewidths=0.6, zorder=6,
               label=f"1/N BH (IS {bh_is:.3f} / OOS {bh_oos:.3f})")

    deg = sieger[(sieger["seed"] == 7) & (sieger["tree_id"] == 191)]
    if not deg.empty:
        dx, dy = deg["sharpe_is"].mean(), deg["sharpe_oos"].mean()
        ax.annotate("reduzierter Baum\nseed7/191 (3\u00d7)",
                    xy=(dx, dy), xytext=(dx - 0.085, dy + 0.045),
                    fontsize=10, ha="center",
                    arrowprops=dict(arrowstyle="->", lw=0.9))

    held = sieger[(sieger["seed"] == 42) & (sieger["tree_id"] == 1111)]
    if not held.empty:
        hx, hy = held["sharpe_is"].iloc[0], held["sharpe_oos"].iloc[0]
        ax.annotate("Anschauungsbaum\nseed42/1111",
                    xy=(hx, hy), xytext=(hx - 0.045, hy - 0.052),
                    fontsize=10, ha="center",
                    arrowprops=dict(arrowstyle="->", lw=0.9))
        
    ax.set_ylim(0.412, 0.642)   # feste Grenzen: Annotation bleibt im Plot (Daten final)
    ax.set_xlabel("Sharpe Ratio In-Sample")
    ax.set_ylabel("Sharpe Ratio Out-of-Sample")
    ax.legend(loc="upper right", framealpha=0.95)
    ax.grid(True, alpha=0.3)
    plt.tight_layout()

    speichere(fig, basisname)
    plt.close(fig)
    print(f"  [IS-OOS-SCATTER] {basisname}.png/.pdf")
    print("       Cluster-Mittel (fuer die Bildunterschrift):")
    for lbl, mx, my in cluster_mittel:
        print(f"         {lbl}: IS {mx:.3f} / OOS {my:.3f}")
# =============================================================================
# PLOT (NEU): Kumuliertes Wertverhaeltnis Anschauungsbaum / 1N-BH (Abb. 4.14)
# =============================================================================

def plot_wertverhaeltnis_anschauungsbaum(df_ret, basisname):
    """
    Kumuliertes Wertverhaeltnis V_Anschauungsbaum(t) / V_1N-BH(t) ueber die Zeit.

    Zeigt, dass der OOS-Vorsprung zeitlich konzentriert ist (Schwerpunkt 2024).
    Referenzlinie bei 1.0 = Gleichstand; oberhalb schlaegt der Baum 1/N.
    Das Jahr 2024 wird dezent hinterlegt, um die Konzentration sichtbar zu machen.
    """
    tree_key = "Freq_7d__seed42__tree1111"
    if tree_key not in df_ret.columns or "1n_bh" not in df_ret.columns:
        print(f"  [WARN] Wertverhaeltnis: Spalten fehlen ({tree_key}/1n_bh).")
        return

    V_tree  = (1 + df_ret[tree_key].dropna()).cumprod()
    V_bench = (1 + df_ret["1n_bh"].dropna()).cumprod()
    ratio = (V_tree / V_bench).dropna()

    fig, ax = plt.subplots(figsize=(11, 6.0))

    # 2024 dezent hinterlegen
    ax.axvspan(pd.Timestamp("2024-01-01"), pd.Timestamp("2024-12-31"),
               color="#FFE08A", alpha=0.35, zorder=0, label="Jahr 2024")

    # Wertverhaeltnis-Linie
    ax.plot(ratio.index, ratio.values, color="#2CA02C", linewidth=1.4,
            zorder=3)

    # Gleichstand-Referenz
    ax.axhline(y=1.0, color="black", linestyle="--", linewidth=1.4,
               label="Gleichstand mit 1/N BH", zorder=2)

    ax.set_ylabel("Wertverh\u00e4ltnis  Anschauungsbaum / 1/N BH")
    ax.legend(loc="upper left", framealpha=0.95)
    ax.grid(True, alpha=0.3)

    _jahres_ticks(ax)
    plt.tight_layout()

    speichere(fig, basisname)
    plt.close(fig)
    print(f"  [WERTVERHAELTNIS-ANSCHAUUNGSBAUM] {basisname}.png/.pdf")


# =============================================================================
# EXCEL-TABELLEN: 6 Sheets (5 Konfig-spezifisch + 1 Cross-Konfig)
# =============================================================================

def tabelle_konfig_df(df, konfig):
    """
    Tabelle fuer eine Konfig: 6 Zeilen x 3 Spalten (Sharpe/V_end/V_avg OOS).
    Zeilen: Sieger Sharpe/V_end/V_avg, Baseline-Tree, 1/N BH, 1/N monatlich.
    Zusammenfallende Sieger werden als Fussnoten-Zeile aufgenommen.
    """
    zeilen = []
    siegers = {}

    for label, _, vorkommen_label, _ in KRITERIEN_LISTE:
        row = get_b_sieger(df, konfig, vorkommen_label)
        if row is None:
            zeilen.append({"Strategie": f"Sieger {label}",
                           "Sharpe OOS": None,
                           "V_end OOS":  None,
                           "V_avg OOS":  None})
            continue
        sid = (int(row["seed"]), int(row["tree_id"]))
        siegers[label] = sid
        zeilen.append({"Strategie":   f"Sieger {label}",
                       "Sharpe OOS":  row["sharpe_oos"],
                       "V_end OOS":   row["v_end_oos"],
                       "V_avg OOS":   row["v_avg_oos"]})

    bl = get_baseline(df, konfig)
    if bl is not None:
        zeilen.append({"Strategie":   "Baseline-Tree",
                       "Sharpe OOS":  bl["sharpe_oos"],
                       "V_end OOS":   bl["v_end_oos"],
                       "V_avg OOS":   bl["v_avg_oos"]})

    bh = get_bh(df)
    zeilen.append({"Strategie":   "1/N BH",
                   "Sharpe OOS":  bh["sharpe_oos"],
                   "V_end OOS":   bh["v_end_oos"],
                   "V_avg OOS":   bh["v_avg_oos"]})

    bm = get_bh_monatlich(df, konfig)
    if bm is not None:
        zeilen.append({"Strategie":   "1/N monatlich",
                       "Sharpe OOS":  bm["sharpe_oos"],
                       "V_end OOS":   bm["v_end_oos"],
                       "V_avg OOS":   bm["v_avg_oos"]})

    paare = []
    keys = list(siegers.keys())
    for i, k1 in enumerate(keys):
        for k2 in keys[i+1:]:
            if siegers[k1] == siegers[k2]:
                paare.append((k1, k2, siegers[k1]))

    if paare:
        for k1, k2, (s, t) in paare:
            zeilen.append({
                "Strategie":  f"  Hinweis: Sieger {k1} und Sieger {k2} "
                              f"fallen auf denselben Tree zusammen "
                              f"(seed={s}, tree={t}).",
                "Sharpe OOS": None, "V_end OOS": None, "V_avg OOS": None,
            })

    return pd.DataFrame(zeilen)


def tabelle_cross_konfig_df(df_cross):
    """
    Cross-Konfig-Tabelle: 5 Zeilen, Spalten fuer Anschauungsbaum + 1/N BH.
    """
    zeilen = []
    konfig_to_label = {
        "TC_0bp":   "TC=0bp",
        "TC_5bp":   "TC=5bp",
        "TC_100bp": "TC=100bp",
        "Freq_7d":  "Freq=7d",
        "Freq_30d": "Freq=30d",
    }
    for konfig in KONFIG_ORDER:
        row = df_cross[df_cross["konfig"] == konfig]
        if row.empty:
            continue
        r = row.iloc[0]
        zeilen.append({
            "Konfig":                       konfig_to_label[konfig],
            "Anschauungsbaum Sharpe OOS":   r["sharpe_oos"],
            "Anschauungsbaum V_end OOS":    r["v_end_oos"],
            "Anschauungsbaum V_avg OOS":    r["v_avg_oos"],
            "1/N BH Sharpe OOS":            r["bh_sharpe_oos"],
            "1/N BH V_end OOS":             r["bh_v_end_oos"],
            "1/N BH V_avg OOS":             r["bh_v_avg_oos"],
            "Schl\u00e4gt 1/N (3 Metriken)": "ja" if r["schlaegt_1n_bh"] else "nein",
        })
    return pd.DataFrame(zeilen)


def schreibe_excel(df, df_cross, output_path):
    """Schreibt 6 Sheets: 5 Konfig-spezifisch + 1 Cross-Konfig."""
    sheets = {}
    for konfig in KONFIG_ORDER:
        sheets[konfig] = tabelle_konfig_df(df, konfig)

    sheets["Cross_Konfig"] = tabelle_cross_konfig_df(df_cross)

    with pd.ExcelWriter(output_path, engine="openpyxl") as writer:
        for sheet_name, df_t in sheets.items():
            df_t.to_excel(writer, sheet_name=sheet_name, index=False)
            sheet = writer.sheets[sheet_name]
            for i, col in enumerate(df_t.columns, start=1):
                max_len = max(
                    len(str(col)),
                    df_t[col].astype(str).str.len().max() if len(df_t) > 0 else 0,
                )
                sheet.column_dimensions[
                    sheet.cell(row=1, column=i).column_letter
                ].width = min(max_len + 2, 60)

    print(f"  [EXCEL] {output_path} (6 Sheets: 5 Konfig + Cross-Konfig)")


# =============================================================================
# MAIN
# =============================================================================

def main():
    print("=" * 80)
    print("SKRIPT C: Plots und Excel-Tabellen")
    print("=" * 80)

    print("\nLade Inputs...")
    df, df_ret, master, df_cross, df_cross_ret = lade_inputs()
    print(f"  oos_metriken.csv:                          {df.shape}")
    print(f"  oos_tagesrenditen.csv:                     {df_ret.shape}")
    print(f"  unique_trees:                              {len(master['trees'])}")
    print(f"  cross_konfig_helden_tree.csv:              {df_cross.shape}")
    print(f"  cross_konfig_helden_tree_tagesrenditen.csv: {df_cross_ret.shape}")

    print("\n--- KAP. 3: ABSTRAKTES SCHEMA ---")
    plot_tree_schema(
        os.path.join(PLOT_SUB["kap3"], "tree_schema_abstrakt"),
    )

    print("\n--- KAP. 4: UEBERSICHT & DEKOMPOSITION ---")
    plot_baseline_tree(
        os.path.join(PLOT_SUB["uebersicht"], "tree_baseline"),
    )
    plot_is_oos_scatter(
        df, os.path.join(PLOT_SUB["uebersicht"], "is_oos_scatter"),
    )
    plot_sharpe_pro_konfig(
        df, os.path.join(PLOT_SUB["uebersicht"], "sharpe_pro_konfig"),
    )
    plot_drei_metriken_heatmap(
        df, os.path.join(PLOT_SUB["uebersicht"], "drei_metriken_heatmap"),
    )
    plot_drei_metriken_heatmap_is(
        df, os.path.join(PLOT_SUB["uebersicht"], "drei_metriken_heatmap_is"),
    )
    plot_aktionsverteilung_heatmap(
        df, os.path.join(PLOT_SUB["uebersicht"], "aktionsverteilung_heatmap"),
    )

    print("\n--- KAP. 4: WERTVERLAEUFE PRO KONFIG ---")
    for konfig in KONFIG_ORDER:
        suffix = konfig.lower().replace("_", "")
        plot_wertverlauf_einzeln(
            df, df_ret, konfig,
            os.path.join(PLOT_SUB["wertverlaeufe"], f"wertverlauf_{suffix}"),
        )

    print("\n--- KAP. 4: TREE-STRUKTUREN PRO KONFIG (je Baum eine Datei) ---")
    for konfig in KONFIG_ORDER:
        suffix = konfig.lower().replace("_", "")
        plot_trees_pro_konfig(
            master, konfig,
            os.path.join(PLOT_SUB["trees"], f"trees_{suffix}"),
        )

    print("\n--- KAP. 4: ANSCHAUUNGSBAUM & ENTARTETER BAUM (gesplittet) ---")
    plot_anschauungsbaum_detail(
        df, master,
        os.path.join(PLOT_SUB["trees"], "anschauungsbaum_struktur"),
        os.path.join(PLOT_SUB["aktionsverteilung"],
                     "anschauungsbaum_aktionsverteilung"),
    )
    plot_reduzierter_baum_detail(
        df, master,
        os.path.join(PLOT_SUB["trees"], "reduzierter_baum_struktur"),
        os.path.join(PLOT_SUB["aktionsverteilung"],
                     "reduzierter_baum_aktionsverteilung"),
    )
    plot_cross_konfig_anschauungsbaum(
        df_cross_ret, df_ret,
        os.path.join(PLOT_SUB["wertverlaeufe"], "cross_konfig_anschauungsbaum"),
    )
    plot_wertverhaeltnis_anschauungsbaum(
        df_ret,
        os.path.join(PLOT_SUB["wertverlaeufe"],
                     "wertverhaeltnis_anschauungsbaum"),
    )

    print("\n--- EXCEL-TABELLEN ---")
    schreibe_excel(
        df, df_cross,
        os.path.join(TABELLEN_ORDNER, "tabellen_arbeit.xlsx"),
    )

    print("\n" + "=" * 80)
    print("FERTIG. Outputs:")
    print(f"  Plots:    {PLOT_ORDNER}/ (21 Basisnamen je als .png und .pdf)")
    print(f"            Kap. 3: tree_schema_abstrakt")
    print(f"            Kap. 4 Uebersicht: tree_baseline, is_oos_scatter,")
    print(f"                    sharpe_pro_konfig, drei_metriken_heatmap,")
    print(f"                    aktionsverteilung_heatmap")
    print(f"            5 Wertverlaeufe, 5 Tree-Strukturen,")
    print(f"            anschauungsbaum_detail, entarteter_baum_detail,")
    print(f"            cross_konfig_anschauungsbaum, wertverhaeltnis_anschauungsbaum")
    print(f"  Tabellen: {TABELLEN_ORDNER}/tabellen_arbeit.xlsx (6 Sheets)")
    print("=" * 80)


if __name__ == "__main__":
    main()