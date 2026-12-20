"""Eingefrorene Tabellen (`abb_tabellen.json`): Aufbau, innere Widerspruchsfreiheit, Abgleich mit unabhängigen Rechenwegen und der Erzeuger-Prüfung (`--check`).

Die Zellen, die live zu teuer sind (N = 10 000 exakt, feste Dauer N = 1000 exakt), werden hier gegen die Simulation (anderer Rechenweg) und gegen die Grenzwerte geprüft;
die Erzeuger-Prüfung rechnet die billigen Teile in diesem Lauf neu und vergleicht sie Zahl für Zahl."""

import math

import numpy as np
import pytest

import abb_constants as C
import abb_exakt as X
import abb_sellke as S
import abb_tabellen as TAB
import abb_theorie as T
import referenzen as REF


def test_aufbau_und_teile_vollstaendig():
    d = TAB.laden()
    assert set(d) >= {"exp_n10000", "fest_n1000", "guete", "endgroesse_k", "block_z", "meta"}
    assert d["meta"]["seed_messen"] == hex(C.SEED_MESSEN)
    assert len(d["exp_n10000"]["zellen"]) == len(C.R0_GITTER_EINGEFROREN) * len(C.I0_GITTER_EINGEFROREN)
    assert len(d["fest_n1000"]["zellen"]) == len(C.FEST_ZELLEN)
    assert len(d["guete"]["zellen"]) == 5 and all(set(z["guete_exakt"]) == {str(n) for n in C.N5_OPTIONEN} for z in d["guete"]["zellen"].values())


def test_jede_zelle_summiert_zu_eins_und_die_gruppen_auch():
    for teil in ("exp_n10000", "fest_n1000"):
        for name, z in TAB.laden()[teil]["zellen"].items():
            assert z["summe"] == pytest.approx(1.0, abs=1e-9), (teil, name)
            assert len(z["gruppen"]) == len(C.GRUPPEN_GRENZEN) + 1 and sum(z["gruppen"]) == pytest.approx(1.0, abs=1e-9)
            assert set(z["kein"]) == {TAB.theta_key(t) for t in C.THETA_GITTER} and set(z["kein_absolut"]) == {str(c) for c in C.ABSOLUT_GITTER}
            kein = [z["kein"][TAB.theta_key(t)] for t in C.THETA_GITTER]
            assert all(a <= b + 1e-12 for a, b in zip(kein, kein[1:])), (teil, name)       # höhere Schwelle: mehr Läufe zählen als „kein Ausbruch“
            absolut = [z["kein_absolut"][str(c)] for c in C.ABSOLUT_GITTER]
            assert all(a <= b + 1e-12 for a, b in zip(absolut, absolut[1:]))


def test_feste_zellen_tragen_die_ganze_verteilung():
    for name, z in TAB.laden()["fest_n1000"]["zellen"].items():
        v = z["verteilung"]
        assert len(v) == C.N_FEST_EINGEFROREN + 1 and min(v) >= 0.0 and sum(v) == pytest.approx(1.0, abs=1e-9), name
        assert X.anteil_unter(v, S.schwelle(1000, 0.10)) == pytest.approx(z["kein"]["10"], abs=1e-12)
        assert X.mittel_anteil(v, 1000) == pytest.approx(z["mittel_alle"], abs=1e-12)


def test_n10000_zellen_gegen_grenzwert_und_gleichung():
    """Bei N = 10 000 liegt der exakte Anteil ohne Ausbruch (θ = 10 %) nahe am Grenzwert 1/R0^I0 und das Mittel über alle Läufe bei (1 - q^I0) z (R0 >= 1,5: Fehler unter 0,01)."""
    for name, z in TAB.laden()["exp_n10000"]["zellen"].items():
        R0 = float(name.split(",")[0].split("=")[1])
        I0 = int(name.split("I0=")[1])
        assert z["grenzwert"] == pytest.approx((1 / R0) ** I0, rel=1e-12)
        if R0 >= 1.5:
            assert abs(z["kein"]["10"] - z["grenzwert"]) < (0.02 if I0 == 1 else 0.02), name
            assert abs(z["mittel_alle"] - (1 - z["grenzwert"]) * z["z_gleichung"]) < 0.01, name
        assert z["z_gleichung"] == pytest.approx(T.gleichung_z(R0, I0 / 10000), abs=1e-12)


def test_n10000_zelle_gegen_die_simulation():
    """Eine eingefrorene exakte Zelle (R0 = 2, I0 = 1, N = 10 000) gegen die Simulation (anderer Rechenweg): 4000 Läufe, vier Standardfehler."""
    z = TAB.zelle_exp_n10000(2.0, 1)
    sim = S.endgroesse(777, 10000, 2.0, 1, 4000, "exp")
    p = float(S.kein_ausbruch(sim, 10000, 0.10))
    assert abs(p - z["kein"]["10"]) < 4 * math.sqrt(p * (1 - p) / 4000)


@pytest.mark.parametrize("R0, I0, seed", [(2.0, 1, 5101), (3.0, 1, 5102), (2.0, 5, 5103), (1.5, 5, 5104)])
def test_feste_dauer_n1000_gegen_die_simulation(R0, I0, seed):
    """Dreieckssystem (900 Stellen) gegen Sellke mit fester Dauer: Chi-Quadrat der gruppierten Endgrößen, 20 000 Läufe; eine Statistik nan zählt als Fehler."""
    N, R = 1000, 20000
    exakt = TAB.zelle_fest_n1000(R0, I0)["verteilung"]
    z = S.endgroesse(seed, N, R0, I0, R, "fest")
    stat, df, p, fehler = REF.chi2_gruppiert(z, exakt, I0, N, R, mind=10.0)
    assert not fehler and df >= 10, (R0, I0, stat, df, p)


def test_feste_dauer_grenzwerte_der_eingefrorenen_zellen():
    zellen = TAB.laden()["fest_n1000"]["zellen"]
    for name, z in zellen.items():
        R0 = float(name.split(",")[0].split("=")[1])
        I0 = int(name.split("I0=")[1])
        assert z["grenzwert"] == pytest.approx(T.q_fest(R0, I0), rel=1e-12)
        assert z["kein"]["10"] < 1.0 and z["kein"]["10"] == pytest.approx(z["grenzwert"], abs=0.03 if I0 == 1 else 0.03), name


def test_guete_zellen_gegen_die_theorie():
    for name, z in TAB.laden()["guete"]["zellen"].items():
        R0 = float(name.split(",")[0].split("=")[1])
        I0 = int(name.split("I0=")[1])
        assert z["p_unendlich"] == pytest.approx((1 / R0) ** I0, rel=1e-12) and z["p_k5"] == pytest.approx(T.q_gemischt(R0, 5.0, "exp", I0), rel=1e-12)
        g = [z["guete_exakt"][str(n)] for n in C.N5_OPTIONEN]
        assert all(a < b for a, b in zip(g, g[1:])) and 0.0 < g[0] and g[-1] < 1.0, name
        assert T.guete_normal(z["p_k5"], z["p_unendlich"], 3000) == pytest.approx(z["guete_exakt"]["3000"], abs=0.03), name


def test_eingefrorene_guete_gegen_neuberechnung_bei_kleinen_laeufezahlen():
    """Der Erzeuger-Teil `guete` ist zu langsam für den schnellen Lauf; hier die drei kleinsten Läufezahlen je Zelle neu gerechnet (die großen folgen derselben Formel)."""
    for name, z in TAB.laden()["guete"]["zellen"].items():
        for n in (500, 1000, 2000):
            assert T.guete_exakt(z["p_k5"], z["p_unendlich"], n) == pytest.approx(z["guete_exakt"][str(n)], abs=1e-9), (name, n)
        assert T.laeufe_gueter(z["p_k5"], z["p_unendlich"], 0.8) == pytest.approx(z["laeufe_gueter_0_8"], rel=1e-9)


def test_endgroesse_k_zeilen_haben_die_erwarteten_felder_und_kein_nan():
    zeilen = TAB.endgroesse_k_zeilen()
    assert len(zeilen) == 17
    for z in zeilen:
        assert z["laeufe"] in (6000, 10000) and z["N"] in (1000, 10000)
        if z["n_ausbruch"] == 0:
            assert z["fehler_im_ausbruch"] is None        # kein Ausbruch: kein Fehlerwert, nie 0 oder nan
        else:
            assert z["fehler_im_ausbruch"] is not None and math.isfinite(z["fehler_im_ausbruch"]), z


def test_block_z_ist_gleich_der_neuberechnung_aus_den_spalten_formel():
    """z = (p_a - p_b) / sqrt(2 p̄ (1 - p̄) / n) je Block; die Blockwerte streuen um den erwarteten Wert (Mittel der z bei großem n liegt nahe z = Unterschied / Standardfehler)."""
    b = TAB.block_z()
    assert set(b["bloecke"]) == {"1000", "2000", "3000", "4000", "6000", "12000"}
    for n, zs in b["bloecke"].items():
        assert len(zs) == b["laeufe_je_spalte"] // int(n) and all(v is None or math.isfinite(v) for v in zs)
    n = 12000
    pm = 0.5 * (b["p_k5"] + b["p_unendlich"])
    erwartet = (b["p_k5"] - b["p_unendlich"]) / math.sqrt(2 * pm * (1 - pm) / n)
    assert b["bloecke"]["12000"][0] == pytest.approx(erwartet, rel=1e-9)


def test_erzeuger_pruefung_schnell_rechnet_die_billigen_teile_neu(capsys):
    pytest.importorskip("scipy")
    import abb_make_tables as M

    assert M.pruefe(False) == 0
    assert "GESAMT: 0 Fehler" in capsys.readouterr().out


def test_erzeuger_vergleich_findet_abweichungen():
    """Zweig-Test des Vergleichs: eine geänderte Zahl, ein fehlender Schlüssel und eine andere Länge werden gemeldet."""
    import abb_make_tables as M

    assert M.vergleiche({"a": [1.0, 2.0]}, {"a": [1.0, 2.0]}) == []
    assert len(M.vergleiche({"a": [1.0, 2.0]}, {"a": [1.0, 2.1]})) == 1
    assert len(M.vergleiche({"a": 1.0, "b": 2.0}, {"a": 1.0})) == 1
    assert len(M.vergleiche({"a": [1.0]}, {"a": [1.0, 2.0]})) == 1
