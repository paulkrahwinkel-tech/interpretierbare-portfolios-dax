"""
Skript B: OOS-Restart-Backtest der Drei-Metriken-Sieger.

Liest die Sieger-Trees aus sieger_output/unique_trees_alle_konfigs.json und
backtestet jeden out-of-sample. kappa und Rebalance-Frequenz werden pro Tree
aus seinem konfig-Feld abgeleitet. Zusaetzlich wird der Baseline-Tree fuer alle
5 Konfigs OOS gebacktestet und die 1/N-Buy-and-Hold-Benchmark einmal berechnet
(mathematisch kappa- und freq-unabhaengig).

Restart-Methodik:
  - OOS startet frisch am SPLIT_DATUM = 2020-01-01 mit 1/N-Initialisierung
  - 50 Tage Hold-Warmup im OOS-Fenster (erste echte Tree-Entscheidung ~ Maerz 2020)
  - 1/N-Benchmark startet ebenfalls frisch (Buy-and-Hold, keine Rebalancing-TC)

Outputs:
  - sieger_output/oos_metriken.csv         (Hauptergebnis-Tabelle)
  - sieger_output/oos_tagesrenditen.csv    (fuer Wertkurven-Plots in Skript C)
  - Konsolen-Report mit Sharpe-Werten pro Konfig

Voraussetzungen:
  - Skript A muss gelaufen sein (sieger_output/unique_trees_alle_konfigs.json)
  - Bausteine 1-7 im Hauptordner, baseline_tree.py importierbar
"""

import os
import json
import pandas as pd
import numpy as np
from tqdm import tqdm

from baustein_5_tree_infrastruktur import zaehle_erreichbare_aktionen
from baustein_7_backtest import backtest
from baustein_7b_baseline_backtest import (renditen_aus_wertreihe,
                                            berechne_metriken)
from baseline_tree import baseline_tree


# =============================================================================
# KONFIGURATION
# =============================================================================

# Mapping konfig_name -> (kappa, rebalance_frequenz)
# Diese Werte muessen identisch zu Skript A und zur Random-Search-Konfiguration sein.
KONFIG_PARAMETER = {
    "TC_0bp":   {"kappa": 0.0,    "freq": 1},
    "TC_5bp":   {"kappa": 0.0005, "freq": 1},
    "TC_100bp": {"kappa": 0.01,   "freq": 1},
    "Freq_7d":  {"kappa": 0.0005, "freq": 7},
    "Freq_30d": {"kappa": 0.0005, "freq": 30},
}

SPLIT_DATUM   = pd.Timestamp("2020-01-01")
SIEGER_ORDNER = "sieger_output"
INPUT_MASTER  = os.path.join(SIEGER_ORDNER, "unique_trees_alle_konfigs.json")


# =============================================================================
# DATEN LADEN (identisch zu Baustein 7b/8/8c)
# =============================================================================

def lade_daten():
    """Laedt alle Daten, die der Backtest braucht."""
    dax_renditen = pd.read_csv("dax_renditen.csv",
                               index_col=0, parse_dates=True)
    aktien_vola  = pd.read_csv("aktien_volatilitaet_20d.csv",
                               index_col=0, parse_dates=True)
    aktien_mom20 = pd.read_csv("aktien_momentum_20d.csv",
                               index_col=0, parse_dates=True)
    aktien_mom5  = pd.read_csv("aktien_momentum_5d.csv",
                               index_col=0, parse_dates=True)
    sektor_renditen = pd.read_csv("sektor_renditen.csv",
                                  index_col=0, parse_dates=True)
    sektor_kumrendite_20d = sektor_renditen.rolling(window=20).sum().dropna()
    zuordnung_df = pd.read_csv("icb_zuordnung.csv")
    icb_zuordnung = dict(zip(zuordnung_df["Ticker"], zuordnung_df["Sektor"]))
    portfolio_features = pd.read_csv("portfolio_features.csv",
                                     index_col=0, parse_dates=True)
    sektor_dispersion = portfolio_features["sektor_dispersion_20d"]

    zusatzdaten = {
        "aktien_volatilitaet_20d": aktien_vola,
        "aktien_momentum_20d":     aktien_mom20,
        "aktien_momentum_5d":      aktien_mom5,
        "sektor_kumrendite_20d":   sektor_kumrendite_20d,
        "icb_zuordnung":           icb_zuordnung,
    }
    return dax_renditen, zusatzdaten, sektor_dispersion


# =============================================================================
# HILFSFUNKTION: Aktionsverteilung NUR ueber Entscheidungstage
# =============================================================================

def aktionsverteilung_entscheidungstage(erg):
    """
    Aktionsanteile ausschliesslich ueber Entscheidungstage.

    Ein Entscheidungstag ist ein Tag, an dem der Tree wirklich befragt wurde
    (Spalte ist_entscheidung == True). Warmup-Tage und Nicht-Rebalance-Tage
    sind erzwungenes Hold und fliessen NICHT ein.

    erg : pd.DataFrame
        Rueckgabe von backtest(), mit Spalten 'aktion' und 'ist_entscheidung'.

    Rueckgabe: dict {1..7 -> Anteil}, alle 7 Aktionen als Keys (auch 0.0).
    """
    nur_entscheidung = erg[erg["ist_entscheidung"]]
    anteile = nur_entscheidung["aktion"].value_counts(normalize=True)
    anteile = {int(k): float(v) for k, v in anteile.items()}
    return {a: anteile.get(a, 0.0) for a in range(1, 8)}


# =============================================================================
# OOS-RESTART-BACKTEST (zentrale Funktion)
# =============================================================================

def backteste_oos(tree, kappa, freq,
                  dax_renditen, zusatzdaten, sektor_dispersion):
    """
    Fuehrt einen OOS-Restart-Backtest aus.

    Restart-Mechanik:
      - backtest() initialisiert intern w=1/N, V=1.0 ab SPLIT_DATUM
      - 50 Tage Warmup (Aktion 1 erzwungen)
      - Erste echte Tree-Entscheidung ca. Mitte Maerz 2020

    Rueckgabe-Dict:
      - metriken:          Sharpe, V_end, V_avg, CAGR, Vol, MaxDD
      - aktionsverteilung: dict {1..7 -> Anteil}, alle 7 Aktionen als Keys
      - tagesrenditen:     pd.Series der OOS-Tagesrenditen
      - v_bh:              pd.Series der 1/N-BH-Wertkurve (Tree-unabhaengig)
    """
    backtest_ende = dax_renditen.index[-1]
    erg = backtest(
        tree=tree,
        dax_renditen=dax_renditen,
        zusatzdaten=zusatzdaten,
        sektor_dispersion=sektor_dispersion,
        start_datum=SPLIT_DATUM,
        end_datum=backtest_ende,
        kappa=kappa,
        rebalance_frequenz=freq,
    )
    returns_oos = renditen_aus_wertreihe(erg["V_tree"])
    metriken    = berechne_metriken(returns_oos, "tmp")

    # Aktionsanteile NUR ueber Entscheidungstage (Warmup + Nicht-Rebalance raus)
    aktionsvert = aktionsverteilung_entscheidungstage(erg)

    return {
        "metriken":          metriken,
        "aktionsverteilung": aktionsvert,
        "tagesrenditen":     returns_oos,
        "v_bh":              erg["V_bh"],
    }

# =============================================================================
# 1/N MONATLICH (DeMiguel-konformer Benchmark)
# =============================================================================

def backtest_1n_monatlich(dax_renditen, start_datum, end_datum, kappa):
    """
    Schlanker 1/N-Benchmark mit monatlichem Rebalancing.

    Mechanik (End-of-Day, konsistent zu baustein_7_backtest.backtest):
      - Initialisierung: w = 1/N am ersten Tag des Fensters
      - Verbuchung mit Vortagsgewichten, danach Drift
      - Am ersten Handelstag jedes neuen Kalendermonats: Reset auf 1/N
        am Tagesende, TC = 0.5 * kappa * sum(|w_target - w_drift|),
        V wird um (1 - tc) reduziert
      - Am allerersten Tag kein Reset (prev_datum is None) -- die
        Initialisierung ist bereits 1/N

    Parameter
    ---------
    dax_renditen : pd.DataFrame
        Index = DatetimeIndex, Spalten = Ticker, Werte = Tagesrenditen.
    start_datum, end_datum : pd.Timestamp
        OOS-Fenster (inklusiv).
    kappa : float
        TC je 100 % einseitigem Volumen (DeMiguel-Konvention).

    Rueckgabe
    ---------
    pd.DataFrame mit Spalten V_1n_mon, tc, ist_rebal; Index = Datum.
    """
    renditen = dax_renditen.loc[start_datum:end_datum]
    aktien   = renditen.columns.tolist()
    N        = len(aktien)

    # Initialisierung
    w = pd.Series(1.0 / N, index=aktien)
    V = 1.0

    prev_datum = None
    log = []

    for datum in renditen.index:
        r_t = renditen.loc[datum]

        # === Schritt 1: Tagesrendite verbuchen (Vortagsgewichte) ===
        r_p = float((w * r_t).sum())
        V   = V * (1 + r_p)

        # === Schritt 2: Drift ===
        w_drift = (w * (1 + r_t)) / (1 + r_p)

        # === Schritt 3: Monatswechsel-Check (robust gegen Wochenenden/Feiertage) ===
        ist_rebal = (prev_datum is not None
                     and datum.month != prev_datum.month)

        # === Schritt 4: Rebalancing am Tagesende ===
        if ist_rebal:
            w_target = pd.Series(1.0 / N, index=aktien)
            tc = 0.5 * kappa * (w_target - w_drift).abs().sum()
            V  = V * (1 - tc)
            w  = w_target.copy()
        else:
            tc = 0.0
            w  = w_drift.copy()

        log.append({
            "datum":     datum,
            "V_1n_mon":  V,
            "tc":        tc,
            "ist_rebal": ist_rebal,
        })

        prev_datum = datum

    return pd.DataFrame(log).set_index("datum")

# =============================================================================
# CROSS-KONFIG-BACKTEST EINES TREES
# =============================================================================

def cross_konfig_backtest(tree_dict, konfig_parameter,
                          dax_renditen, zusatzdaten, sektor_dispersion,
                          bh_metriken):
    """
    Wendet einen Tree unveraendert auf alle 5 Sensitivitaets-Konfigs an.

    Der Tree wird in jeder Konfig nur gegen die 1/N-BH-Benchmark dieser
    Konfig verglichen, nicht gegen andere Sieger.

    Parameter
    ---------
    tree_dict : dict
        Tree im Baustein-5-Format (Blatt/Split-Struktur).
    konfig_parameter : dict
        KONFIG_PARAMETER-Dict aus dem Modul-Header.
    dax_renditen, zusatzdaten, sektor_dispersion :
        Standard-Inputs der Backtest-Engine.
    bh_metriken : dict
        1/N BH OOS-Metriken (konfig-invariant), aus berechne_metriken().

    Rueckgabe
    ---------
    (df_metriken, df_renditen):
        df_metriken : pd.DataFrame mit 5 Zeilen, einer pro Konfig
        df_renditen : pd.DataFrame mit Tagesrenditen-Spalten, eine pro Konfig
    """
    metriken_zeilen = []
    tagesrenditen   = {}

    for konfig_name, params in konfig_parameter.items():
        result = backteste_oos(
            tree=tree_dict,
            kappa=params["kappa"],
            freq=params["freq"],
            dax_renditen=dax_renditen,
            zusatzdaten=zusatzdaten,
            sektor_dispersion=sektor_dispersion,
        )
        m = result["metriken"]

        # Erfolgs-Definition (Kap. 4.5.4): schlaegt 1/N BH in ALLEN 3 Metriken
        schlaegt_1n = (
            m["sharpe"] > bh_metriken["sharpe"]
            and m["V_end"] > bh_metriken["V_end"]
            and m.get("V_avg", float("nan")) > bh_metriken["V_avg"]
        )

        zeile = {
            "konfig":         konfig_name,
            "kappa":          params["kappa"],
            "freq":           params["freq"],
            "sharpe_oos":     m["sharpe"],
            "v_end_oos":      m["V_end"],
            "v_avg_oos":      m.get("V_avg", float("nan")),
            "cagr_oos":       m["cagr"],
            "vol_oos":        m["vol_ann"],
            "maxdd_oos":      m["max_dd"],
            "bh_sharpe_oos":  bh_metriken["sharpe"],
            "bh_v_end_oos":   bh_metriken["V_end"],
            "bh_v_avg_oos":   bh_metriken["V_avg"],
            "diff_sharpe":    m["sharpe"]               - bh_metriken["sharpe"],
            "diff_v_end":     m["V_end"]                - bh_metriken["V_end"],
            "diff_v_avg":     m.get("V_avg", float("nan")) - bh_metriken["V_avg"],
            "schlaegt_1n_bh": schlaegt_1n,
        }
        # Aktionsanteile pro Konfig
        for a in range(1, 8):
            zeile[f"anteil_aktion_{a}"] = result["aktionsverteilung"][a]

        metriken_zeilen.append(zeile)
        tagesrenditen[konfig_name] = result["tagesrenditen"]

    df_metriken = pd.DataFrame(metriken_zeilen)
    df_renditen = pd.DataFrame(tagesrenditen)
    df_renditen.index.name = "Date"
    return df_metriken, df_renditen

# =============================================================================
# HILFSFUNKTION: Eine Ergebnis-Zeile bauen
# =============================================================================

def baue_zeile(key, konfig, kappa, freq, kategorie,
               metriken_is, metriken_oos, aktionsverteilung,
               seed=None, tree_id=None, n_aktionen_used=None, vorkommen=""):
    """
    Baut eine flache Dict-Zeile fuer die Output-CSV.
    metriken_is darf None sein (Baseline-Tree und BH haben keine CSV-IS-Werte).
    """
    zeile = {
        "key":             key,
        "kategorie":       kategorie,    # "sieger" | "baseline" | "bh"
        "konfig":          konfig,
        "kappa":           kappa,
        "freq":            freq,
        "seed":            seed,
        "tree_id":         tree_id,
        "n_aktionen_used": n_aktionen_used,
        "vorkommen":       vorkommen,
    }
    # IS-Metriken
    if metriken_is is not None:
        zeile["sharpe_is"] = metriken_is["sharpe_is"]
        zeile["v_end_is"]  = metriken_is["v_end_is"]
        zeile["v_avg_is"]  = metriken_is["v_avg_is"]
        zeile["cagr_is"]   = metriken_is["cagr_is"]
        zeile["vol_is"]    = metriken_is["vol_is"]
        zeile["maxdd_is"]  = metriken_is["maxdd_is"]
    else:
        for k in ["sharpe_is", "v_end_is", "v_avg_is",
                  "cagr_is", "vol_is", "maxdd_is"]:
            zeile[k] = None
    # OOS-Metriken
    zeile["sharpe_oos"] = metriken_oos["sharpe"]
    zeile["v_end_oos"]  = metriken_oos["V_end"]
    zeile["v_avg_oos"]  = metriken_oos.get("V_avg", float("nan"))
    zeile["cagr_oos"]   = metriken_oos["cagr"]
    zeile["vol_oos"]    = metriken_oos["vol_ann"]
    zeile["maxdd_oos"]  = metriken_oos["max_dd"]
    # Aktionsanteile
    for a in range(1, 8):
        zeile[f"anteil_aktion_{a}"] = aktionsverteilung[a]
    return zeile


# =============================================================================
# MAIN
# =============================================================================

def main():
    print("=" * 80)
    print("SKRIPT B: OOS-Restart-Backtest der Drei-Metriken-Sieger")
    print("=" * 80)

    # ----- 1. Daten laden -----
    print("\nLade Daten...")
    dax_renditen, zusatzdaten, sektor_dispersion = lade_daten()
    print(f"  OOS-Fenster: {SPLIT_DATUM.date()} bis {dax_renditen.index[-1].date()}")

    # ----- 2. Master-JSON laden -----
    print(f"\nLade Master-JSON: {INPUT_MASTER}")
    if not os.path.exists(INPUT_MASTER):
        raise FileNotFoundError(
            f"{INPUT_MASTER} fehlt. Skript A vorher ausfuehren."
        )
    with open(INPUT_MASTER) as f:
        master = json.load(f)
    unique_trees = master["trees"]
    print(f"  {len(unique_trees)} unique Trees zu backtesten")

    alle_zeilen = []
    alle_tagesrenditen = {}    # key -> pd.Series

    # ----- 3. Sieger-Trees OOS -----
    print(f"\n--- {len(unique_trees)} Sieger-Trees OOS ---")
    for entry in tqdm(unique_trees, desc="Sieger"):
        konfig = entry["konfig"]
        params = KONFIG_PARAMETER[konfig]

        result = backteste_oos(
            tree=entry["tree"],
            kappa=params["kappa"],
            freq=params["freq"],
            dax_renditen=dax_renditen,
            zusatzdaten=zusatzdaten,
            sektor_dispersion=sektor_dispersion,
        )

        zeile = baue_zeile(
            key=entry["key"],
            konfig=konfig,
            kappa=params["kappa"],
            freq=params["freq"],
            kategorie="sieger",
            metriken_is=entry["metriken_is"],
            metriken_oos=result["metriken"],
            aktionsverteilung=result["aktionsverteilung"],
            seed=entry["seed"],
            tree_id=entry["tree_id"],
            n_aktionen_used=entry["n_aktionen_used"],
            vorkommen=";".join(entry["vorkommen"]),
        )
        alle_zeilen.append(zeile)
        alle_tagesrenditen[entry["key"]] = result["tagesrenditen"]

    # ----- 4. Baseline-Tree pro Konfig -----
    print("\n--- Baseline-Tree OOS pro Konfig ---")
    for konfig_name, params in KONFIG_PARAMETER.items():
        result = backteste_oos(
            tree=baseline_tree,
            kappa=params["kappa"],
            freq=params["freq"],
            dax_renditen=dax_renditen,
            zusatzdaten=zusatzdaten,
            sektor_dispersion=sektor_dispersion,
        )
        key = f"baseline_{konfig_name}"
        # n_aktionen_used strukturell (konsistent mit den Siegern),
        # nicht mehr aus den OOS-Anteilen abgeleitet.
        n_akt = zaehle_erreichbare_aktionen(baseline_tree)
        zeile = baue_zeile(
            key=key,
            konfig=konfig_name,
            kappa=params["kappa"],
            freq=params["freq"],
            kategorie="baseline",
            metriken_is=None,
            metriken_oos=result["metriken"],
            aktionsverteilung=result["aktionsverteilung"],
            n_aktionen_used=n_akt,
            vorkommen="baseline_tree",
        )
        alle_zeilen.append(zeile)
        alle_tagesrenditen[key] = result["tagesrenditen"]
        print(f"  {konfig_name:10s}: Sharpe OOS = {result['metriken']['sharpe']:.4f}  "
              f"n_aktionen = {n_akt}")

    # ----- 5. 1/N BH (einmal, da TC- und Freq-unabhaengig) -----
    print("\n--- 1/N Buy-and-Hold OOS (Referenz, einmal) ---")
    # Wir nehmen das v_bh aus einem beliebigen Backtest oben.
    # Hier nochmal frisch, mit kappa=0/freq=1 zur Sicherheit.
    erg_bh = backtest(
        tree=baseline_tree,
        dax_renditen=dax_renditen,
        zusatzdaten=zusatzdaten,
        sektor_dispersion=sektor_dispersion,
        start_datum=SPLIT_DATUM,
        end_datum=dax_renditen.index[-1],
        kappa=0.0,
        rebalance_frequenz=1,
    )
    returns_bh = renditen_aus_wertreihe(erg_bh["V_bh"])
    bh_metriken = berechne_metriken(returns_bh, "1/N BH")
    print(f"  1/N BH OOS: Sharpe = {bh_metriken['sharpe']:.4f}  "
          f"V_end = {bh_metriken['V_end']:.4f}")

    # ----- 5a. 1/N BH IN-SAMPLE (fuer den IS-OOS-Scatter, Abb. 4.2) -----
    # 1/N BH soll im IS-OOS-Scatter ein Punkt (x=IS, y=OOS) sein, keine
    # horizontale OOS-Linie. Dafuer braucht die BH-Zeile IS-Metriken.
    # Konvention IDENTISCH zu Baustein 8 (Random-Search-IS der Sieger):
    #   - gleiches IS-Fenster: backtest_start ... (SPLIT_DATUM - 1 Tag)
    #   - backtest_start = max(erster Renditetag, erster Feature-Tag)
    #     (sektor_dispersion teilt den Index von portfolio_features)
    #   - Metriken aus der 1/N-BH-Wertreihe V_bh (nicht V_tree)
    # So sitzt der BH-Punkt auf exakt derselben IS-Konvention wie die Sieger.
    backtest_start   = max(dax_renditen.index[0], sektor_dispersion.index[0])
    backtest_ende_is = SPLIT_DATUM - pd.Timedelta(days=1)
    erg_bh_is = backtest(
        tree=baseline_tree,            # fuer V_bh irrelevant (Benchmark im Backtest)
        dax_renditen=dax_renditen,
        zusatzdaten=zusatzdaten,
        sektor_dispersion=sektor_dispersion,
        start_datum=backtest_start,
        end_datum=backtest_ende_is,
        kappa=0.0,
        rebalance_frequenz=1,
    )
    returns_bh_is  = renditen_aus_wertreihe(erg_bh_is["V_bh"])
    bh_metriken_is = berechne_metriken(returns_bh_is, "1/N BH IS")
    print(f"  1/N BH IS:  Sharpe = {bh_metriken_is['sharpe']:.4f}  "
          f"V_end = {bh_metriken_is['V_end']:.4f}  "
          f"(Fenster {backtest_start.date()} bis {backtest_ende_is.date()})")

    # berechne_metriken liefert OOS-Schluessel (sharpe, V_end, ...);
    # baue_zeile erwartet fuer metriken_is die IS-Schluessel. Daher umbenennen:
    bh_metriken_is_mapped = {
        "sharpe_is": bh_metriken_is["sharpe"],
        "v_end_is":  bh_metriken_is["V_end"],
        "v_avg_is":  bh_metriken_is["V_avg"],
        "cagr_is":   bh_metriken_is["cagr"],
        "vol_is":    bh_metriken_is["vol_ann"],
        "maxdd_is":  bh_metriken_is["max_dd"],
    }

    bh_aktionsvert = {a: (1.0 if a == 1 else 0.0) for a in range(1, 8)}
    zeile_bh = baue_zeile(
        key="1n_bh",
        konfig="alle",
        kappa=None, freq=None,
        kategorie="bh",
        metriken_is=bh_metriken_is_mapped,   # vorher: None
        metriken_oos=bh_metriken,
        aktionsverteilung=bh_aktionsvert,
        vorkommen="1n_buy_and_hold",
    )
    alle_zeilen.append(zeile_bh)
    alle_tagesrenditen["1n_bh"] = returns_bh

# ----- 5b. 1/N monatlich pro Konfig (konfig-spezifische kappa) -----
    print("\n--- 1/N monatlich OOS pro Konfig ---")
    for konfig_name, params in KONFIG_PARAMETER.items():
        erg_mon = backtest_1n_monatlich(
            dax_renditen=dax_renditen,
            start_datum=SPLIT_DATUM,
            end_datum=dax_renditen.index[-1],
            kappa=params["kappa"],
        )
        returns_mon = renditen_aus_wertreihe(erg_mon["V_1n_mon"])
        mon_metriken = berechne_metriken(
            returns_mon, f"1/N monatlich {konfig_name}",
        )

        n_rebal = int(erg_mon["ist_rebal"].sum())
        sum_tc  = float(erg_mon["tc"].sum())
        print(f"  {konfig_name:10s}: Sharpe = {mon_metriken['sharpe']:.4f}  "
              f"V_end = {mon_metriken['V_end']:.4f}  "
              f"n_rebal = {n_rebal:>3d}  sum_tc = {sum_tc:.4f}")

        # 1/N monatlich nutzt den Tree-Aktionsraum nicht -> alle Anteile 0
        mon_aktionsvert = {a: 0.0 for a in range(1, 8)}

        key = f"1n_monatlich_{konfig_name}"
        zeile_mon = baue_zeile(
            key=key,
            konfig=konfig_name,
            kappa=params["kappa"],
            freq=None,                # Frequenz hier kalendarisch, nicht in Handelstagen
            kategorie="bh_monatlich",
            metriken_is=None,
            metriken_oos=mon_metriken,
            aktionsverteilung=mon_aktionsvert,
            vorkommen="1n_monatlich_rebal",
        )
        alle_zeilen.append(zeile_mon)
        alle_tagesrenditen[key] = returns_mon

# ----- 5c. Cross-Konfig-Backtest des Helden-Trees -----
    print("\n--- Cross-Konfig-Backtest: Helden-Tree (seed=42, tree=1111) ---")

    helden_entry = next(
        (e for e in unique_trees
         if e["seed"] == 42 and e["tree_id"] == 1111
         and e["konfig"] == "Freq_7d"),
        None,
    )
    if helden_entry is None:
        raise RuntimeError(
            "Helden-Tree (seed=42, tree=1111, konfig=Freq_7d) nicht in "
            "unique_trees_alle_konfigs.json gefunden. "
            "Skript A neu laufen lassen."
        )

    df_cross_metriken, df_cross_renditen = cross_konfig_backtest(
        tree_dict=helden_entry["tree"],
        konfig_parameter=KONFIG_PARAMETER,
        dax_renditen=dax_renditen,
        zusatzdaten=zusatzdaten,
        sektor_dispersion=sektor_dispersion,
        bh_metriken=bh_metriken,
    )

    # Konsolen-Diagnose
    for _, row in df_cross_metriken.iterrows():
        ist_geburt = "  (Geburt)" if row["konfig"] == "Freq_7d" else ""
        flag       = "X" if row["schlaegt_1n_bh"] else "-"
        print(f"  {row['konfig']:10s}: Sharpe={row['sharpe_oos']:.4f}  "
              f"V_end={row['v_end_oos']:.4f}  "
              f"V_avg={row['v_avg_oos']:.4f}  "
              f"[schlaegt 1/N in 3M: {flag}]{ist_geburt}")

    # Separate CSV-Outputs (NICHT in oos_metriken.csv mergen)
    out_cross_metriken = os.path.join(SIEGER_ORDNER,
                                      "cross_konfig_helden_tree.csv")
    df_cross_metriken.to_csv(out_cross_metriken, index=False)
    print(f"  {out_cross_metriken}: {df_cross_metriken.shape}")

    out_cross_renditen = os.path.join(SIEGER_ORDNER,
                                      "cross_konfig_helden_tree_tagesrenditen.csv")
    df_cross_renditen.to_csv(out_cross_renditen)
    print(f"  {out_cross_renditen}: {df_cross_renditen.shape}")


    # ----- 5d. Sieger IN-SAMPLE: Aktionsverteilung + Konventions-Check -----
    # Zweck 1: IS-Aktionsverteilung der Sieger (Diagnose, separate CSV).
    # Zweck 2: Bestaetigung der <=/>-Konvention. Die hier frisch (neue
    #          Konvention) berechnete IS-Sharpe wird gegen die in der JSON
    #          gespeicherte IS-Sharpe (alte Konvention, aus der Random Search)
    #          verglichen. Erwartung ~ 0, weil sich die Konvention nur bei
    #          feature_wert == schwelle unterscheidet.
    print("\n--- Sieger IN-SAMPLE: Aktionsverteilung + Konventions-Check ---")

    # IS-Fenster identisch zu Baustein 8 (verifiziert) und zum BH-IS-Block 5a.
    is_start = max(dax_renditen.index[0], sektor_dispersion.index[0])
    is_ende  = SPLIT_DATUM - pd.Timedelta(days=1)

    is_zeilen    = []
    max_konv_abw = 0.0   # groesste IS-Sharpe-Abweichung alt vs. neu

    for entry in tqdm(unique_trees, desc="Sieger IS"):
        params = KONFIG_PARAMETER[entry["konfig"]]
        erg_is = backtest(
            tree=entry["tree"],
            dax_renditen=dax_renditen,
            zusatzdaten=zusatzdaten,
            sektor_dispersion=sektor_dispersion,
            start_datum=is_start,
            end_datum=is_ende,
            kappa=params["kappa"],
            rebalance_frequenz=params["freq"],
        )

        # IS-Aktionsverteilung, nur ueber Entscheidungstage
        is_vert = aktionsverteilung_entscheidungstage(erg_is)
        zeile_is = {
            "key":     entry["key"],
            "konfig":  entry["konfig"],
            "seed":    entry["seed"],
            "tree_id": entry["tree_id"],
        }
        for a in range(1, 8):
            zeile_is[f"anteil_aktion_{a}_is"] = is_vert[a]
        is_zeilen.append(zeile_is)

        # Konventions-Check: neue IS-Sharpe vs. gespeicherte (alte) IS-Sharpe.
        # IS-Sharpe ist ein sensibler Proxy: weicht das Routing an nur einem
        # Tag ab, verschiebt sich die gesamte Wertreihe danach.
        returns_is_neu = renditen_aus_wertreihe(erg_is["V_tree"])
        sharpe_neu     = berechne_metriken(returns_is_neu, "tmp")["sharpe"]
        sharpe_alt     = entry["metriken_is"]["sharpe_is"]
        max_konv_abw   = max(max_konv_abw, abs(sharpe_neu - sharpe_alt))

    df_is  = pd.DataFrame(is_zeilen)
    out_is = os.path.join(SIEGER_ORDNER, "is_aktionsverteilung.csv")
    df_is.to_csv(out_is, index=False)
    print(f"  {out_is}: {df_is.shape}")
    print(f"  Konventions-Check: max |IS-Sharpe(neu) - IS-Sharpe(alt)| "
          f"= {max_konv_abw:.2e}")
    if max_konv_abw < 1e-6:
        print("  -> <= und < liefern identische IS-Sharpe der Sieger "
              "(kein feature_wert == schwelle-Fall).")
    else:
        print("  -> WARNUNG: messbare Abweichung, bitte melden.")

    # ----- 6. Outputs schreiben -----
    print("\nSchreibe Outputs...")
    df_metriken = pd.DataFrame(alle_zeilen)
    out_metriken = os.path.join(SIEGER_ORDNER, "oos_metriken.csv")
    df_metriken.to_csv(out_metriken, index=False)
    print(f"  {out_metriken}: {len(df_metriken)} Zeilen, "
          f"{df_metriken.shape[1]} Spalten")

    df_renditen = pd.DataFrame(alle_tagesrenditen)
    df_renditen.index.name = "Date"
    out_renditen = os.path.join(SIEGER_ORDNER, "oos_tagesrenditen.csv")
    df_renditen.to_csv(out_renditen)
    print(f"  {out_renditen}: {df_renditen.shape}")

    # ----- 7. Konsolen-Hauptergebnis: Drei-Metriken-Vergleich -----
    print("\n" + "=" * 80)
    print("HAUPTERGEBNIS: Drei-Metriken-Vergleich pro Konfig")
    print("=" * 80)
    print("Pro Variante-B-Sieger werden alle 3 OOS-Metriken gezeigt.")
    print("Drop entlang des Fokus-Kriteriums (das, nach dem der Tree gesiebt wurde).")

    # 1/N BH-Werte als universelle Referenz (TC- und Freq-unabhaengig)
    bh_row = df_metriken[df_metriken["kategorie"] == "bh"].iloc[0]
    bh_s  = bh_row["sharpe_oos"]
    bh_ve = bh_row["v_end_oos"]
    bh_va = bh_row["v_avg_oos"]

    # Drei Fokus-Kriterien (Label, Spalten-Suffix, Vorkommen-Label)
    KRITERIEN_LISTE = [
        ("Sharpe", "sharpe", "B_sharpe_is"),
        ("V_end",  "v_end",  "B_v_end_is"),
        ("V_avg",  "v_avg",  "B_v_avg_is"),
    ]

    for konfig_name in KONFIG_PARAMETER.keys():
        df_k = df_metriken[df_metriken["konfig"] == konfig_name].copy()
        if df_k.empty:
            continue
        print(f"\n--- {konfig_name} ---")

        df_sieger = df_k[df_k["kategorie"] == "sieger"]

        # Pro Fokus-Kriterium den B-Sieger ausgeben
        for kriterium_label, krit_col, vorkommen_label in KRITERIEN_LISTE:
            mask = df_sieger["vorkommen"].fillna("").str.contains(
                vorkommen_label, regex=False
            )
            df_match = df_sieger[mask]
            if df_match.empty:
                continue
            row = df_match.iloc[0]

            n_akt = int(row["n_aktionen_used"]) if pd.notna(row["n_aktionen_used"]) else "?"
            print(f"  Sieger nach {kriterium_label:6s} IS  "
                  f"(seed={int(row['seed'])}, tree={int(row['tree_id'])}, "
                  f"n_akt={n_akt}):")
            print(f"    IS:  Sharpe={row['sharpe_is']:.4f}  "
                  f"V_end={row['v_end_is']:.4f}  "
                  f"V_avg={row['v_avg_is']:.4f}")
            print(f"    OOS: Sharpe={row['sharpe_oos']:.4f}  "
                  f"V_end={row['v_end_oos']:.4f}  "
                  f"V_avg={row['v_avg_oos']:.4f}")

            # Drop entlang Fokus-Kriterium
            is_wert  = row[f"{krit_col}_is"]
            oos_wert = row[f"{krit_col}_oos"]
            if pd.notna(is_wert) and is_wert > 0:
                drop_pct = (oos_wert - is_wert) / is_wert * 100
                print(f"    Drop {kriterium_label} (IS->OOS): {drop_pct:+.1f}%")

        # Baseline-Tree mit allen drei OOS-Metriken
        df_bl = df_k[df_k["kategorie"] == "baseline"]
        if not df_bl.empty:
            bl = df_bl.iloc[0]
            print(f"  Baseline-Tree (n_akt={int(bl['n_aktionen_used'])}):")
            print(f"    OOS: Sharpe={bl['sharpe_oos']:.4f}  "
                  f"V_end={bl['v_end_oos']:.4f}  "
                  f"V_avg={bl['v_avg_oos']:.4f}")

        # 1/N BH als Referenz mit allen drei OOS-Metriken
        print(f"  1/N BH (Referenz):")
        print(f"    OOS: Sharpe={bh_s:.4f}  "
              f"V_end={bh_ve:.4f}  "
              f"V_avg={bh_va:.4f}")

        # Hinweis Variante-A-Trees fuer TC_5bp
        gezeigt_keys = set()
        for _, row in df_sieger.iterrows():
            if "B_" in (row["vorkommen"] or ""):
                gezeigt_keys.add(row["key"])
        df_a_only = df_sieger[~df_sieger["key"].isin(gezeigt_keys)]
        if not df_a_only.empty:
            print(f"  + {len(df_a_only)} weitere Variante-A-Trees "
                  f"(in CSV vollstaendig)")

    # Kompakter Schluss-Block: Schlaegt die Drei-Metriken-Auswahl das 1/N BH?
    print("\n" + "=" * 80)
    print("VERGLEICH: Sieger vs. 1/N BH OOS (positive Werte = Tree schlaegt 1/N)")
    print("=" * 80)
    print(f"{'Konfig':<10} {'Kriterium':<8} "
          f"{'Sharpe-Diff':>12} {'V_end-Diff':>11} {'V_avg-Diff':>11}")
    print("-" * 60)
    for konfig_name in KONFIG_PARAMETER.keys():
        df_k = df_metriken[df_metriken["konfig"] == konfig_name].copy()
        df_sieger = df_k[df_k["kategorie"] == "sieger"]
        for kriterium_label, krit_col, vorkommen_label in KRITERIEN_LISTE:
            mask = df_sieger["vorkommen"].fillna("").str.contains(
                vorkommen_label, regex=False
            )
            df_match = df_sieger[mask]
            if df_match.empty:
                continue
            row = df_match.iloc[0]
            ds = row["sharpe_oos"] - bh_s
            dv = row["v_end_oos"]  - bh_ve
            da = row["v_avg_oos"]  - bh_va
            print(f"{konfig_name:<10} {kriterium_label:<8} "
                  f"{ds:>+12.4f} {dv:>+11.4f} {da:>+11.4f}")

    print("\n" + "=" * 80)
    print("FERTIG. Naechster Schritt: Skript C (Plots + LaTeX-Tabellen)")
    print("=" * 80)


if __name__ == "__main__":
    main()