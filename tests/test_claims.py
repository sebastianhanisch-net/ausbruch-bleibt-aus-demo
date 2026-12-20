"""Jede Zahl der README (Abschnitt „Befunde“ und die Zahlen in den Absätzen) wird hier nachgerechnet, über dieselben Rechenfunktionen wie in der App.

Aufzählungen und exakte Werte stimmen auf die gedruckte Stelle; Simulationen stehen als Band (Mittel ± 4 Standardfehler) oder kommen aus den eingefrorenen Tabellen
(Erzeuger `tools/abb_make_tables.py`, Zufalls-Seed `0x5BE0CD19137E2179`). Der Text der README muss die Zahl in genau dieser Schreibweise enthalten."""

import math
from pathlib import Path

import numpy as np
import pytest

import abb_block as B
import abb_constants as C
import abb_evaluation as ev
import abb_exakt as X
import abb_sellke as S
import abb_tabellen as TAB
import abb_theorie as T

README = (Path(__file__).resolve().parent.parent / "README.md").read_text(encoding="utf-8")
APP = (Path(__file__).resolve().parent.parent / "app.py").read_text(encoding="utf-8")
P2 = lambda x: ev.pct(x, 2)  # noqa: E731


def _drin(*fragmente):
    for f in fragmente:
        assert f in README, f"nicht in der README: {f!r}"


def _liste(werte, nd=2, trenner=" / "):
    return trenner.join(ev.pct(w, nd) for w in werte)


def _exakt_n1000(R0, I0, dauer="exp"):
    d = ev.exakte_verteilung(ev.Settings(n=1000, r0=R0, i0=I0, dauer=dauer))[0]
    return X.anteil_unter(d, 100)


# ------------------------------------------------------------------ Zeilen der Befunde
def test_exakt_n10000_gegen_grenzwert():
    for I0, text in ((1, "exakt {} für R0 = 1,5 / 2 / 3; Grenzwert 1/R0 = {}"), (5, "exakt {}; Grenzwert (1/R0)^5 = {}")):
        exakt = [TAB.zelle_exp_n10000(R0, I0)["kein"]["10"] for R0 in (1.5, 2.0, 3.0)]
        grenz = [(1.0 / R0) ** I0 for R0 in (1.5, 2.0, 3.0)]
        assert all(abs(a - b) < 0.0012 for a, b in zip(exakt, grenz))
        _drin(text.format(_liste(exakt), _liste(grenz)))


def test_exakt_n1000_gegen_grenzwert():
    exakt = [_exakt_n1000(R0, 1) for R0 in (1.5, 2.0, 3.0)]
    abstand = max(a - T.q_exp(R0, 1) for a, R0 in zip(exakt, (1.5, 2.0, 3.0)))
    assert 0 < abstand < 0.0066
    _drin(f"exakt {_liste(exakt)} für R0 = 1,5 / 2 / 3: bis {ev.de(100 * abstand, 2)} Prozentpunkte über dem Grenzwert")


def test_gegenprobe_grenzwert_bei_fuenf_anfangsinfizierten():
    """Gegenprobe der Absolutaussage „der Grenzwert trifft“: N = 1000, R0 = 1,5, I0 = 5."""
    a15, a2 = _exakt_n1000(1.5, 5), _exakt_n1000(2.0, 5)
    g15, g2 = T.q_exp(1.5, 5), T.q_exp(2.0, 5)
    assert a15 - g15 == pytest.approx(0.0125, abs=0.0005) and a2 - g2 == pytest.approx(0.0017, abs=0.0005)
    _drin(f"exakt {P2(a15)} gegen Grenzwert {P2(g15)}, {ev.de(100 * (a15 - g15), 1)} Prozentpunkte; R0 = 2: {P2(a2)} gegen {P2(g2)}")
    # bei N = 10 000 trifft er (Abstand unter 0,15 Prozentpunkten)
    assert abs(TAB.zelle_exp_n10000(1.5, 5)["kein"]["10"] - g15) < 0.0015
    # das Preset „Fünf Anfangsinfizierte“ rechnet mit N = 500; die App-Tabelle „Wo die Annahmen enden“ nennt beide Zahlen (Aussagenprüfung)
    d500 = ev.exakte_verteilung(ev.Settings(n=500, r0=1.5, i0=5))[0]
    a500 = X.anteil_unter(d500, S.schwelle(500, 0.10))
    assert C.PRESETS["Fünf Anfangsinfizierte (R0 = 1,5)"]["n"] == 500 and a500 > g15
    assert f"N = 1000: {ev.pct(a15, 2)}, N = 500: {ev.pct(a500, 2)}" in APP


def test_feste_dauer_grenzwerte():
    q15, q2, q3 = T.q_fest(1.5), T.q_fest(2.0), T.q_fest(3.0)
    for R0, q in ((2.0, q2), (3.0, q3)):
        assert q == pytest.approx(math.exp(R0 * (q - 1.0)), abs=1e-12) and q < 1.0 / R0
    _drin(f"{P2(q2)} (R0 = 2) und {P2(q3)} (R0 = 3) gegen {P2(1 / 2)} und {P2(1 / 3)} bei exponentieller Dauer")
    assert q15 == pytest.approx(0.41719, abs=1e-5)


def test_feste_dauer_exakt_n1000():
    z = {k: TAB.zelle_fest_n1000(*k)["kein"]["10"] for k in C.FEST_ZELLEN}
    # Gegenprobe gegen die Simulation steht in test_tabellen.py
    _drin(f"{_liste([z[(1.5, 1)], z[(2.0, 1)], z[(3.0, 1)]])} für R0 = 1,5 / 2 / 3; I0 = 5: {P2(z[(1.5, 5)])} und {P2(z[(2.0, 5)])} für R0 = 1,5 und 2")


def test_gamma_grenzwerte():
    exp_ = T.q_gemischt(3.0, 1.0, "exp")
    fest = T.q_gemischt(3.0, 1.0, "fest")
    assert exp_ == pytest.approx(0.5290, abs=5e-5) and fest == pytest.approx(1 / 3, abs=1e-9)
    _drin(f"exponentielle Dauer {P2(exp_)} (gemischt-geometrisch), feste Dauer {P2(fest)} (negativ binomial); bei exponentieller Dauer liegt die negativ binomiale Zahl um {ev.de(100 * (exp_ - fest), 1)} Prozentpunkte daneben")


def test_zerlegung_des_mittels():
    """N = 10 000, R0 = 2, I0 = 1 (eingefroren, exakt): Gleichung minus Mittel = q^I0 · z; bedingt auf Ausbruch trifft sie bei R0 >= 1,5, nicht bei R0 = 1,1."""
    z = TAB.zelle_exp_n10000(2.0, 1)
    diff = z["z_gleichung"] - z["mittel_alle"]
    assert diff == pytest.approx(0.5 * z["z_gleichung"], abs=0.0005)
    _drin(f"Gleichung z = {ev.de(z['z_gleichung'], 4)}; Mittel über alle Läufe {ev.de(z['mittel_alle'], 4)}, also {ev.de(diff, 4)} darunter (aus den ungerundeten Werten; q^I0 · z = {ev.de(0.5 * z['z_gleichung'], 4)})")
    for R0 in (1.5, 2.0, 3.0, 5.0):
        for I0 in (1, 5):
            c = TAB.zelle_exp_n10000(R0, I0)
            assert abs(c["bedingt_theta10"] - c["z_gleichung"]) < 0.0008, (R0, I0)
    c = TAB.zelle_exp_n10000(1.1, 1)
    bed = c["bedingt_theta10"] - c["z_gleichung"]
    assert bed == pytest.approx(0.0132, abs=0.0005)
    _drin(f"bei R0 = 1,1 nicht (+{ev.de(bed, 4)}); bei N = 1000 ist der Abstand größer")
    # „bei R0 = 1,5 bis 5 innerhalb von 0,001 (Betrag des Abstands)“; bei N = 1000 und R0 = 1,5 liegt der Abstand darüber
    d1000 = ev.exakte_verteilung(ev.Settings(n=1000, r0=1.5))[0]
    assert abs(X.bedingt_mittel_anteil(d1000, 1000, 100) - T.gleichung_z(1.5, 1 / 1000)) > 0.001
    # der exakte Abstand bei k = ∞, R0 = 2 (N = 10 000) ist -0,0002 (README, Zeile Endgröße N = 10 000)
    c2 = TAB.zelle_exp_n10000(2.0, 1)
    assert ev.de(c2["bedingt_theta10"] - c2["z_gleichung"], 4) == "-0,0002"
    # Gegenfall I0 = 5, R0 = 3: die Zerlegung bleibt gültig, der Fehler ist klein
    c5 = TAB.zelle_exp_n10000(3.0, 5)
    assert c5["z_gleichung"] - c5["mittel_alle"] == pytest.approx(0.0040, abs=0.0002)


def test_schwelle_r0_1_1():
    c = TAB.zelle_exp_n10000(1.1, 1)
    kein = {t: c["kein"][TAB.theta_key(t)] for t in C.THETA_GITTER}
    assert kein[0.5] < kein[10.0] < kein[30.0] and c["z_gleichung"] == pytest.approx(0.177, abs=0.0005)
    ueber = [t for t in C.THETA_GITTER if t / 100.0 > c["z_gleichung"]]
    assert ueber[0] == 20.0
    _drin(f"{ev.pct(kein[0.5])} bei θ = 0,5 % bis {ev.pct(kein[10.0])} bei θ = 10 % und {ev.pct(kein[30.0], 2)} bei θ = 30 %; Grenzwert {ev.pct(c['grenzwert'])}; "
          f"ab θ = 20 % liegt θ über der Endgröße der Gleichung ({ev.de(c['z_gleichung'], 3)})")


def test_schwelle_r0_2():
    d = ev.exakte_verteilung(ev.Settings(n=1000, r0=2.0))[0]
    zeile = {t: X.anteil_unter(d, S.schwelle(1000, t / 100)) for t in (1.0, 2.0, 5.0, 10.0)}
    assert zeile[1.0] < zeile[2.0] < zeile[5.0] < zeile[10.0]
    n10000 = TAB.zelle_exp_n10000(2.0, 1)["kein"]
    assert max(abs(n10000[TAB.theta_key(t)] - n10000["1"]) for t in (2.0, 5.0, 10.0, 20.0, 30.0)) < 1e-4
    _drin(f"{_liste([zeile[t] for t in (1.0, 2.0, 5.0, 10.0)])} für θ = 1 / 2 / 5 / 10 %; bei N = 10 000 schon ab θ = 1 % gleich ({P2(n10000['1'])})")


def test_endgroesse_haengt_bei_n1000_an_k():
    zeilen = {(z["R0"], z["dauer"], z["k"]): z for z in TAB.endgroesse_k_zeilen() if z["N"] == 1000}
    f = lambda R0, d, k: zeilen[(R0, d, k)]["fehler_im_ausbruch"]  # noqa: E731
    se = lambda R0, d, k: zeilen[(R0, d, k)]["se_im_ausbruch"]  # noqa: E731
    ks = (0.1, 0.5, 1.0, 5.0, "inf")
    assert f(2.0, "exp", 0.1) < f(2.0, "exp", 0.5) < f(2.0, "exp", 1.0) < f(2.0, "exp", "inf") < 0
    assert abs(f(2.0, "exp", 0.1) + 0.05) < 2 * se(2.0, "exp", 0.1)          # „etwa 0,05 von N unter der Gleichung“: im Rahmen von 2 Standardfehlern
    assert abs(f(2.0, "exp", 5.0) - f(2.0, "exp", "inf")) < 2 * math.hypot(se(2.0, "exp", 5.0), se(2.0, "exp", "inf"))   # k = 5 und k = ∞ nicht zu trennen
    assert all(zeilen[key]["laeufe"] == 10000 for key in zeilen)
    _drin(f"k = 0,1 / 0,5 / 1 / 5 / ∞: {' / '.join(ev.de(f(2.0, 'exp', k), 4) for k in ks)} (Anteil von N; Standardfehler {' / '.join(ev.de(se(2.0, 'exp', k), 4) for k in ks)})",
          f"Messung {ev.de(f(2.0, 'exp', 0.1), 4)} ± {ev.de(se(2.0, 'exp', 0.1), 4)}")


def test_endgroesse_n10000():
    zeilen = [z for z in TAB.endgroesse_k_zeilen() if z["N"] == 10000]
    assert all(z["laeufe"] == 6000 for z in zeilen)
    groesste = max(zeilen, key=lambda z: abs(z["fehler_im_ausbruch"]))
    assert (groesste["R0"], groesste["dauer"], groesste["k"]) == (2.0, "exp", 0.1)
    # jede Zeile liegt innerhalb von vier Standardfehlern des Mittels um 0; die größte hängt bei k = 0,1 deutlich (über drei Standardfehler) darunter
    for z in zeilen:
        assert abs(z["fehler_im_ausbruch"]) < 4 * z["se_im_ausbruch"], z
    verhaeltnis = abs(groesste["fehler_im_ausbruch"]) / groesste["se_im_ausbruch"]
    assert verhaeltnis > 3
    ab_k1 = max(abs(z["fehler_im_ausbruch"]) for z in zeilen if z["k"] in (1.0, "inf"))
    _drin(f"größter Betrag {ev.de(abs(groesste['fehler_im_ausbruch']), 4)} (R0 = 2, k = 0,1: {groesste['n_ausbruch']} Ausbrüche, Standardfehler {ev.de(groesste['se_im_ausbruch'], 4)}, "
          f"also {ev.de(verhaeltnis, 1)} Standardfehler); das ist der größte von sieben verrauschten Werten", f"bei k ≥ 1 und R0 ≥ 2 höchstens {ev.de(ab_k1, 4)} gemessen")
    assert len(zeilen) == 7                                                      # „der größte von sieben“: Auswahlverzerrung (der Prüfer zählte zehn, die Tabelle hat sieben Zeilen)
    assert all(abs(z["fehler_im_ausbruch"]) < 2 * z["se_im_ausbruch"] for z in zeilen if z["k"] in (1.0, "inf") and z["R0"] >= 2.0)   # „im Rahmen des Standardfehlers“


def test_laeufe_fuer_gueter():
    pa, pb = T.q_gemischt(1.5, 5.0, "exp"), T.q_exp(1.5)
    assert P2(pa) == "70,65 %" and P2(pb) == "66,67 %"
    zellen = TAB.laden()["guete"]["zellen"]
    laeufe = {k: z["laeufe_gueter_0_8"] for k, z in zellen.items()}
    assert round(laeufe["R0=1.5,I0=1"]) == 4002 and min(laeufe.values()) == pytest.approx(3309.2, abs=0.1) and max(laeufe.values()) == pytest.approx(13343.4, abs=0.1)
    assert zellen["R0=1.5,I0=1"]["guete_exakt"]["3000"] == pytest.approx(0.6279, abs=1e-4) and zellen["R0=1.5,I0=1"]["guete_exakt"]["4000"] == pytest.approx(0.8000, abs=2e-4)
    _drin("(70,65 % gegen 66,67 %)", "etwa 4002 Läufe je Spalte", "exakte Güte 0,63", "3309 bis 13 343")


def test_block_z():
    b = TAB.block_z()
    assert (b["N"], b["R0"], b["I0"], b["laeufe_je_spalte"]) == (10000, 1.5, 1, 12000)
    se = math.hypot(b["se_k5"], b["se_unendlich"])
    abweichung = (b["unterschied"] - (pa_ := T.q_gemischt(1.5, 5.0, "exp") - T.q_exp(1.5))) / se
    assert pa_ == pytest.approx(0.0398, abs=5e-5) and abs(abweichung) < 3
    bloecke = b["bloecke"]
    ueber3 = {n: sum(1 for v in zs if v is not None and abs(v) > 3) for n, zs in bloecke.items()}
    g = TAB.zelle_guete(1.5, 1)["guete_exakt"]
    _drin(f"{ev.pct(b['p_k5'], 2)} gegen {ev.pct(b['p_unendlich'], 2)}", f"Unterschied {ev.de(100 * b['unterschied'], 2)} Prozentpunkte ± {ev.de(100 * se, 2)} gegen {ev.de(100 * pa_, 2)} nach den Grenzwerten",
          f"{ev.de(abweichung, 1)} Standardfehler über der Theorie",
          f"\\|z\\| > 3 in {ueber3['3000']} von {len(bloecke['3000'])} Blöcken zu je 3000 Läufen (Güte laut Formel {ev.de(g['3000'], 2)}) und in {ueber3['1000']} von {len(bloecke['1000'])} Blöcken zu je 1000 Läufen (Güte {ev.de(g['1000'], 2)})",
          f"(4 von 4 bei Güte 0,63 hätte bei unabhängigen Blöcken die Wahrscheinlichkeit {ev.de(g['3000'] ** 4, 2)})")
    assert ueber3["3000"] == len(bloecke["3000"]) == 4 and 3000 * len(bloecke["3000"]) == 1000 * len(bloecke["1000"]) == b["laeufe_je_spalte"]   # dieselben 12 000 Läufe


def test_gamma_simulation_gegen_grenzwert():
    zeilen = {(z["R0"], z["dauer"], z["k"]): z for z in TAB.endgroesse_k_zeilen() if z["N"] == 10000}
    z = zeilen[(3.0, "exp", 1.0)]
    q = T.q_gemischt(3.0, 1.0, "exp")
    se = math.sqrt(z["kein_ausbruch"] * (1 - z["kein_ausbruch"]) / z["laeufe"])
    assert abs(z["kein_ausbruch"] - q) < 4 * se
    # die negativ binomiale Zahl wäre weit daneben (mehr als 10 Standardfehler)
    assert abs(z["kein_ausbruch"] - T.q_gemischt(3.0, 1.0, "fest")) > 10 * se
    _drin(f"{P2(z['kein_ausbruch'])} ± {P2(se)} ohne Ausbruch gegen den Grenzwert {P2(q)}; die negativ binomiale Zahl {P2(T.q_gemischt(3.0, 1.0, 'fest'))} läge mehr als 10 Standardfehler daneben")


# ------------------------------------------------------------------ Zahlen aus den Absätzen und Grenzen
def test_nicht_monotone_annaeherung_ans_grenzwert():
    abstand = {N: X.anteil_unter(X.verteilung_exp(N, 2.0, 1), S.schwelle(N, 0.10)) - 0.5 for N in (50, 100, 200, 400, 800)}
    assert abstand[50] < 0 < abstand[100] < abstand[200] and abstand[400] < abstand[200]
    _drin("bei N = 50 liegt der exakte Wert unter, ab N = 100 über dem Grenzwert")


def test_poisson_und_geometrisch_der_nachbar_demo():
    """Die Zahlen des Nachbarn, die die README nennt: Poisson(2) hat q = 0,2032, die geometrische Kinderzahl mit Mittel 1,2 hat q = 5/6."""
    assert T.q_fest(2.0) == pytest.approx(0.2032, abs=5e-5)
    assert (1.0 / 1.2) == pytest.approx(5 / 6)
    _drin("0,2032", "5/6")


def test_simulation_trifft_exakt_bei_n1000():
    """Simulation und exakte Zeilenrekursion bei N = 1000 (R0 = 2, I0 = 1, exponentielle Dauer): 30 000 Läufe, vier Standardfehler; ebenso fest gegen das eingefrorene Dreieckssystem."""
    exakt = _exakt_n1000(2.0, 1)
    z = S.endgroesse(B.zell_seed(C.SEED_MESSEN, 21), 1000, 2.0, 1, 30000, "exp")
    p = float(np.mean(z < 100))
    assert abs(p - exakt) < 4 * math.sqrt(exakt * (1 - exakt) / 30000)
    fest = TAB.zelle_fest_n1000(2.0, 1)["kein"]["10"]
    z = S.endgroesse(B.zell_seed(C.SEED_MESSEN, 22), 1000, 2.0, 1, 30000, "fest")
    p = float(np.mean(z < 100))
    assert abs(p - fest) < 4 * math.sqrt(fest * (1 - fest) / 30000)


# ------------------------------------------------------------------ Gegenproben der Absolutaussagen aus den Verdikten und Experimenten
def test_gegenprobe_definition_unkritisch_gilt_nicht_bei_r0_1_1_und_nicht_bei_n1000_r0_1_5():
    d = ev.definition(ev.Settings(n=1000, r0=1.1))
    live = [z["live"] for z in d["zeilen"]]
    assert max(live) - min(live) > 0.06
    d15 = ev.definition(ev.Settings(n=1000, r0=1.5))
    spanne = [z["live"] for z in d15["zeilen"] if z["theta"] >= 1.0]
    assert max(spanne) - min(spanne) == pytest.approx(0.047, abs=0.0005)


def test_gegenprobe_endgroesse_haengt_bei_n1000_an_k_aber_nicht_bei_n10000():
    k01 = next(z for z in TAB.endgroesse_k_zeilen() if (z["N"], z["R0"], z["dauer"], z["k"]) == (1000, 2.0, "exp", 0.1))
    kinf = next(z for z in TAB.endgroesse_k_zeilen() if (z["N"], z["R0"], z["dauer"], z["k"]) == (1000, 2.0, "exp", "inf"))
    assert k01["fehler_im_ausbruch"] < -0.05 and abs(kinf["fehler_im_ausbruch"]) < 0.002


def test_gegenprobe_negativ_binomial_trifft_nicht_bei_exponentieller_dauer():
    assert T.q_gemischt(3.0, 1.0, "exp") - T.q_gemischt(3.0, 1.0, "fest") == pytest.approx(0.196, abs=0.001)


def test_gegenprobe_bedingt_stimmt_nicht_bei_r0_1_1_und_n1000():
    d = ev.exakte_verteilung(ev.Settings(n=1000, r0=1.1))[0]
    assert X.bedingt_mittel_anteil(d, 1000, 100) - T.gleichung_z(1.1, 1 / 1000) == pytest.approx(0.0510, abs=0.0005)


def test_gegenprobe_mittel_ausnahme_bei_n1000_r0_1_5_i0_5():
    d = ev.exakte_verteilung(ev.Settings(n=1000, r0=1.5, i0=5))[0]
    z = T.gleichung_z(1.5, 5 / 1000)
    assert X.mittel_anteil(d, 1000) - (1 - T.q_exp(1.5, 5)) * z == pytest.approx(-0.0127, abs=0.0005)


def test_gegenprobe_3000_laeufe_trennen_nicht_sicher():
    z = TAB.zelle_guete(1.5, 1)
    assert z["guete_exakt"]["3000"] < 0.7 and z["guete_exakt"]["4000"] > 0.79
