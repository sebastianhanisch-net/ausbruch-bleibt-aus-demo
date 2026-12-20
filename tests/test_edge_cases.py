"""Randfälle, an denen Kernroutinen erfahrungsgemäß brechen (DEMO-PLAYBOOK §12): kleinste Populationen (N = 2, 3), I0 = N und I0 = N - 1, R0 unter und knapp über 1,
Schwellen auf und unter I0, sehr kleines und sehr großes k, Läufezahl 1, ungültige Eingaben."""

import math

import numpy as np
import pytest

import abb_evaluation as ev
import abb_exakt as X
import abb_sellke as S
import abb_theorie as T


def test_n_gleich_2_exakt_und_simuliert():
    """N = 2, I0 = 1: Anfälligen-Zahl 1, a = R0/2, p = a/(a+1); Genesung gibt Endgröße 1 mit 1/(1 + R0/2), sonst Endgröße 2."""
    d = X.verteilung_exp(2, 2.0, 1)
    assert d == pytest.approx([0.0, 0.5, 0.5], abs=1e-15)
    z = S.endgroesse(1, 2, 2.0, 1, 4000, "exp")
    assert set(np.unique(z)) <= {1, 2} and abs((z == 1).mean() - 0.5) < 0.05


def test_n_gleich_3_summe_eins():
    for R0 in (0.8, 1.0, 5.0):
        assert sum(X.verteilung_exp(3, R0, 1)) == pytest.approx(1.0, abs=1e-14)


def test_i0_gleich_n_alle_sind_von_anfang_an_infiziert():
    assert X.verteilung_exp(5, 2.0, 5) == [0.0, 0.0, 0.0, 0.0, 0.0, 1.0]
    assert list(S.endgroesse(1, 5, 2.0, 5, 7, "exp")) == [5] * 7
    assert list(S.endgroesse(1, 5, 2.0, 5, 7, "fest")) == [5] * 7


def test_i0_gleich_n_minus_1_hat_nur_zwei_endgroessen():
    d = X.verteilung_exp(6, 2.0, 5)
    assert set(i for i, x in enumerate(d) if x > 0) == {5, 6} and sum(d) == pytest.approx(1.0)
    assert set(np.unique(S.endgroesse(2, 6, 2.0, 5, 500, "exp"))) <= {5, 6}


def test_r0_unter_eins_stirbt_aus():
    assert T.q_exp(0.8, 3) == 1.0 and T.q_fest(0.8, 3) == 1.0 and T.q_gemischt(0.8, 1.0, "exp", 2) == 1.0 and T.q_gemischt(1.0, 1.0, "fest") == 1.0
    z = S.endgroesse(3, 1000, 0.8, 1, 2000, "exp")
    assert (z >= 100).mean() < 0.01     # R0 < 1: kaum ein Lauf erreicht 10 % von N
    assert ev.verdict_ausbruch(ev.ausbruch(ev.Settings(n=1000, r0=0.8, laeufe=500)))[1]


def test_r0_knapp_ueber_eins_grenzwert_nahe_eins():
    assert T.q_exp(1.05, 1) == pytest.approx(1 / 1.05) and 0.9 < T.q_fest(1.05) < 1.0 and T.q_fest(1.05) < 1 / 1.05


def test_ausbruchsschwelle_rundung_und_untergrenze():
    """ceil(θ N) mit Rundungsrest nach unten abgefangen (10 % von 1000 ist 100, nicht 101), mindestens 1."""
    assert S.schwelle(1000, 0.10) == 100 and S.schwelle(100, 0.005) == 1 and S.schwelle(30, 0.10) == 3 and S.schwelle(10000, 0.005) == 50 and S.schwelle(7, 0.3) == 3
    assert S.kein_ausbruch(np.array([1, 2, 3, 99, 100]), 1000, 0.10) == pytest.approx(4 / 5)       # 100 zählt schon als Ausbruch (inklusive Grenze)


def test_schwelle_unter_i0_jeder_lauf_ist_ausbruch():
    s = ev.Settings(n=100, theta=0.5, i0=5, laeufe=200)
    e = ev.ausbruch(s)
    assert e["schwelle"] == 1 and e["p"] == 0.0
    kind, text = ev.verdict_ausbruch(e)
    assert kind == "warning" and "jeder Lauf als Ausbruch" in text


def test_kleinstes_n_und_groesstes_i0():
    e = ev.ausbruch(ev.Settings(n=100, i0=20, r0=5.0, laeufe=300))
    assert 0.0 <= e["p"] <= 1.0 and e["exakt"] is not None
    for dauer in ("exp", "fest"):
        assert np.all(S.endgroesse(5, 100, 5.0, 20, 50, dauer) >= 20)


@pytest.mark.parametrize("k", [0.1, 0.2, 20.0, math.inf])
def test_extreme_formen_k(k):
    s = ev.Settings(n=100, r0=3.0, i0=1, k=k, laeufe=200)
    d = ev.ungleich(s)
    assert 0.0 <= d["p"] <= 1.0 and 0.0 < d["theorie_exp"] < 1.0 and 0.0 < d["theorie_fest"] < 1.0
    assert ev.verdict_ungleich(d)[1]
    assert d["theorie_exp"] >= d["theorie_fest"] - 1e-12


def test_ein_einziger_lauf():
    z = S.endgroesse(8, 100, 2.0, 1, 1, "exp")
    assert z.shape == (1,) and 1 <= z[0] <= 100


def test_ungueltige_eingaben_werden_abgelehnt():
    with pytest.raises(ValueError):
        S.endgroesse(1, 10, 2.0, 0, 5)
    with pytest.raises(ValueError):
        S.endgroesse(1, 10, 2.0, 11, 5)
    with pytest.raises(ValueError):
        S.endgroesse(1, 10, 2.0, 1, 5, dauer="gamma")
    with pytest.raises(ValueError):
        S.endgroesse(1, 10, -1.0, 1, 5)
    with pytest.raises(ValueError):
        S.endgroesse(1, 10, 2.0, 1, 5, k=0.0)
    with pytest.raises(ValueError):
        X.verteilung_exp(10, 2.0, 11)
    with pytest.raises(ValueError):
        T.gleichung_z(2.0, 1.5)
    with pytest.raises(ValueError):
        T.guete_exakt(0.0, 0.5, 100)
    with pytest.raises(ValueError):
        ev.exakt_exp(3000, 2.0, 1)


def test_laeufezahl_entartete_faelle():
    d = ev.laeufe_zahl(ev.Settings(r0=0.8))        # beide Grenzwerte 1: kein Zufall
    assert d["brauchbar"] is False and "keine Läufezahl" in ev.verdict_laeufe(d)[1]
    gleich = ev.laeufe_zahl(ev.Settings(r0=2.0, ka=5.0, kb=5.0))
    assert gleich["unterschied"] == 0.0 and "denselben Grenzwert" in ev.verdict_laeufe(gleich)[1]


def test_rechenbudget_deckelt_die_laeufe():
    assert ev.max_laeufe(3000) == 1000 and ev.max_laeufe(100) == 30000 and ev.max_laeufe(3000, gamma=True) == 142
    assert ev.laeufe_effektiv(ev.Settings(n=3000, laeufe=20000)) == 1000 and ev.laeufe_effektiv(ev.Settings(n=100, laeufe=200)) == 200
    assert ev.laeufe_effektiv(ev.Settings(n=3000, laeufe=20000), gamma=True) == 142
