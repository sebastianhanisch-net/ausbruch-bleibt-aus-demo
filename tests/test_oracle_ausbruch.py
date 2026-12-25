"""Orakel-Tests (DEMO-PLAYBOOK §12): jeder Kernbestandteil gegen einen anderen Rechenweg.

* Zeilenrekursion (`abb_exakt`) gegen Pfadaufzählung in Brüchen und gegen das Dreieckssystem (Britton/Pardoux Satz 3.1.2, Dezimalzahlen, `tools/abb_make_tables.py`).
* Dreieckssystem für feste Dauer gegen die Reed-Frost-Kette; Reed-Frost-Kette gegen die Aufzählung aller gerichteten Graphen (N = 3, 4).
* Sellke-Simulation (`abb_sellke`, zählerbasierter Zufall) gegen die exakte Verteilung: Chi-Quadrat mit Bins ab I0; eine Statistik `nan` (0/0-Bin) zählt als Fehler.
* Uhren-Simulation mit skalarem Zufall (zweite Umsetzung, ohne Sellke) gegen die exakte Verteilung.
* Grenzwerte: Irrfahrt mit Randabsorption in Brüchen (q = 1/R0), Quadratur gegen Simpson und scipy, Verzweigungsprozess direkt simuliert.
* Läufezahl: exakte Binomialgüte gegen Doppelschleife; Zerlegung des Mittels gegen die exakte Verteilung."""

import math
import sys
from fractions import Fraction
from pathlib import Path

import numpy as np
import pytest

import abb_exakt as X
import abb_sellke as S
import abb_theorie as T
import referenzen as REF

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "tools"))
import abb_make_tables as M  # noqa: E402


def _nahe(a, b, tol, text=""):
    assert max(abs(x - y) for x, y in zip(a, b)) <= tol, text


# ------------------------------------------------------------------ exakte Verteilungen untereinander
@pytest.mark.parametrize("N, R0, I0", [(3, Fraction(2), 1), (8, Fraction(2), 1), (8, Fraction(3), 2), (12, Fraction(2), 1), (12, Fraction(3, 2), 3)])
def test_zeilenrekursion_gegen_pfadaufzaehlung_in_bruechen(N, R0, I0):
    exakt = REF.exp_pfade(N, R0, I0)
    assert sum(exakt) == 1
    _nahe([float(x) for x in exakt], X.verteilung_exp(N, float(R0), I0), 1e-12, (N, R0, I0))


@pytest.mark.parametrize("N, R0, I0", [(12, 2.0, 1), (12, 3.0, 2), (60, 1.5, 3), (60, 2.0, 1), (40, 1.1, 5), (25, 5.0, 1)])
def test_zeilenrekursion_gegen_dreieckssystem(N, R0, I0):
    ball = M.ball_dreieck(N, R0, I0, "exp", 300)
    _nahe(ball, X.verteilung_exp(N, R0, I0), 1e-11, (N, R0, I0))
    assert sum(ball) == pytest.approx(1.0, abs=1e-11)


@pytest.mark.parametrize("N", [3, 4])
@pytest.mark.parametrize("R0", [1.5, 2.0])
def test_reed_frost_gegen_aufzaehlung_aller_graphen(N, R0):
    _nahe(REF.reed_frost(N, R0, 1), REF.graph_aufzaehlung(N, R0), 1e-12, (N, R0))


@pytest.mark.parametrize("N, R0, I0", [(12, 3.0, 2), (30, 2.0, 1), (30, 1.5, 3), (30, 3.0, 5)])
def test_dreieckssystem_fest_gegen_reed_frost(N, R0, I0):
    ball = M.ball_dreieck(N, R0, I0, "fest", 300)
    _nahe(ball, REF.reed_frost(N, R0, I0), 1e-11, (N, R0, I0))


def test_endgroesse_eins_hat_geschlossene_form():
    """P(Endgröße 1) = 1/(1 + R0 (N-1)/N) bei exponentieller, exp(-R0 (N-1)/N) bei fester Dauer (I0 = 1)."""
    for N, R0 in ((3, 2.0), (10, 2.0), (30, 3.0)):
        assert X.verteilung_exp(N, R0, 1)[1] == pytest.approx(1 / (1 + R0 * (N - 1) / N), abs=1e-13)
        assert REF.reed_frost(N, R0, 1)[1] == pytest.approx(math.exp(-R0 * (N - 1) / N), abs=1e-12)


# ------------------------------------------------------------------ Chi-Quadrat-Hilfsfunktion selbst prüfen
def test_chi2_hilfsfunktion_gegen_geschlossene_formeln():
    for x in (0.5, 3.0, 9.0, 20.0):
        assert REF.chi2_sf(x, 2) == pytest.approx(math.exp(-x / 2), abs=1e-12)
        assert REF.chi2_sf(x, 4) == pytest.approx(math.exp(-x / 2) * (1 + x / 2), abs=1e-12)


def test_nan_zaehlt_als_fehler_nicht_als_fehler_null():
    """Negativprobe: ein Bin mit Erwartung 0 und Beobachtung 0 (0/0) macht die Statistik nan; das muss als Fehler gelten (frühere Werkzeugfassung ließ es als „Fehler 0“ durch)."""
    stat, _df, _p, fehler = REF.chi2_gruppiert([2, 2, 3, 3, 3], [0.0, 0.0, 0.5, 0.5, 0.0, 0.0], 0, 5, 5, mind=0.0)
    assert not math.isfinite(stat) and fehler is True
    # Gegenprobe: dieselben Daten mit zusammengelegten leeren Bins sind kein Fehler
    assert REF.chi2_gruppiert([2, 2, 3, 3, 3, 3], [0.0, 0.0, 0.5, 0.5, 0.0, 0.0], 0, 5, 6, mind=1.0)[3] is False


# ------------------------------------------------------------------ Sellke gegen die exakte Verteilung
SELLKE_ZELLEN = [("exp", 2.0, 1, 3101), ("exp", 2.0, 2, 3102), ("exp", 1.5, 5, 3103), ("fest", 2.0, 1, 3104), ("fest", 3.0, 2, 3105), ("fest", 2.0, 5, 3106), ("fest", 1.5, 3, 3107)]


@pytest.mark.parametrize("dauer, R0, I0, seed", SELLKE_ZELLEN)
def test_sellke_gegen_exakte_verteilung_chi_quadrat(dauer, R0, I0, seed):
    N, R = 30, 20000
    exakt = X.verteilung_exp(N, R0, I0) if dauer == "exp" else REF.reed_frost(N, R0, I0)
    z = S.endgroesse(seed, N, R0, I0, R, dauer)
    stat, df, p, fehler = REF.chi2_gruppiert(z, exakt, I0, N, R)
    assert not fehler and df >= 3, (dauer, R0, I0, stat, df, p)


def test_sellke_exp_n60_mit_zweitem_zufalls_seed():
    """Eine Zelle, die in der Vormessung bei p = 0,03 lag: mit zwei Zufalls-Seeds geprüft, beide über der Grenze 0,001."""
    N, R0, I0, R = 60, 2.0, 1, 20000
    exakt = X.verteilung_exp(N, R0, I0)
    for seed in (3201, 3202):
        stat, df, p, fehler = REF.chi2_gruppiert(S.endgroesse(seed, N, R0, I0, R, "exp"), exakt, I0, N, R)
        assert not fehler, (seed, stat, df, p)


def test_sellke_prueft_mit_trennschaerfe_die_falsche_wahrheit_faellt_durch():
    """Zweig-Test: Läufe mit fester Dauer gegen die exakte Verteilung der exponentiellen Dauer müssen als Fehler gezählt werden (sonst prüft der Test nichts)."""
    N, R0, I0, R = 30, 2.0, 1, 20000
    z = S.endgroesse(3301, N, R0, I0, R, "fest")
    assert REF.chi2_gruppiert(z, X.verteilung_exp(N, R0, I0), I0, N, R)[3] is True


def test_sellke_skalare_umsetzung_gegen_exakt():
    """Zweite Umsetzung der Konstruktion (Schleife, skalarer Zufall, eigene Zufalls-Seeds) gegen dieselbe exakte Verteilung: unabhängig vom Block des Kerns."""
    N, R = 30, 12000
    for dauer, R0, I0, seed in (("fest", 3.0, 2, 8101), ("exp", 2.0, 2, 8103)):
        g = REF.SplitMix64(seed)
        z = [REF.sellke_skalar(g, N, R0, I0, dauer) for _ in range(R)]
        exakt = X.verteilung_exp(N, R0, I0) if dauer == "exp" else REF.reed_frost(N, R0, I0)
        assert not REF.chi2_gruppiert(z, exakt, I0, N, R)[3], (dauer, R0, I0)


@pytest.mark.parametrize("dauer, seed", [("exp", 2024), ("fest", 2025)])
def test_uhren_simulation_gegen_exakt(dauer, seed):
    """Dritter Rechenweg: Ereignissimulation mit Uhren (Genesungszeiten), N = 30, R0 = 2, I0 = 1: Anteil Endgröße 1, kein Ausbruch (unter 3) und Endgröße ab 20 gegen exakt, 4 Standardfehler."""
    N, R0, I0, R = 30, 2.0, 1, 10000
    exakt = np.array(X.verteilung_exp(N, R0, I0) if dauer == "exp" else REF.reed_frost(N, R0, I0))
    g = REF.SplitMix64(seed)
    z = np.array([REF.uhr_simulation(g, N, R0, I0, dauer) for _ in range(R)])
    for name, sim, ex in (("P(1)", (z == 1).mean(), exakt[1]), ("P(<3)", (z < 3).mean(), exakt[:3].sum()), ("P(>=20)", (z >= 20).mean(), exakt[20:].sum())):
        assert abs(sim - ex) < 4 * math.sqrt(ex * (1 - ex) / R), (dauer, name, sim, ex)


# ------------------------------------------------------------------ Grenzwerte
@pytest.mark.parametrize("R0", [Fraction(3, 2), Fraction(2), Fraction(3)])
def test_irrfahrt_mit_randabsorption_gegen_geschlossene_formel(R0):
    """Nachkommenzahl geometrisch: die Zahl der Infizierten ist eine Irrfahrt mit Schritt +1 (p = R0/(R0+1)) und -1; Ruin-Wahrscheinlichkeit von i bei Rand M gleich (rho^i - rho^M)/(1 - rho^M), rho = 1/R0."""
    M_ = 25
    P = REF.ruin(R0, M_)
    rho = 1 / R0
    for i in range(M_ + 1):
        assert P[i] == (rho ** i - rho ** M_) / (1 - rho ** M_), i
    for i in range(1, 6):
        assert 0 < rho ** i - P[i] <= rho ** M_       # I0 unabhängige Äste geben q^I0, der Rand M drückt die Zahl nur um höchstens rho^M


def test_quadratur_gegen_simpson_und_exponentialintegral():
    def simpson(a, k, h=1.25e-4, T_=50.0):
        n = int(round(T_ / h))
        t = np.linspace(0.0, T_, n + 1)
        f = np.exp(-t) * (1.0 + t * a / k) ** (-k)
        return float(h / 3.0 * (f[0] + f[-1] + 4 * f[1:-1:2].sum() + 2 * f[2:-1:2].sum()))

    for k in (0.1, 0.5, 1.0, 2.0, 5.0):
        for a in (0.2, 0.9, 1.5, 3.0):
            assert T.g_gemischt(a, k) == pytest.approx(simpson(a, k), abs=1e-8), (k, a)
    sp = pytest.importorskip("scipy.special")
    for a in (0.2, 0.9, 1.41, 3.0):
        assert T.g_gemischt(a, 1.0) == pytest.approx((1.0 / a) * math.exp(1.0 / a) * sp.exp1(1.0 / a), abs=1e-10)
    assert T.g_gemischt(0.0, 0.5) == pytest.approx(1.0, abs=1e-12)
    assert T.g_gemischt(2.2, 1e6) == pytest.approx(1 / (1 + 2.2), abs=2e-5)       # k gegen unendlich: geometrisch


def test_quadratur_gegen_scipy_quad():
    integrate = pytest.importorskip("scipy.integrate")
    for k, a in ((0.1, 2.0), (1.0, 2.0), (5.0, 0.6), (0.5, 3.0)):
        ref, _ = integrate.quad(lambda t: math.exp(-t) * (1.0 + t * a / k) ** (-k), 0, math.inf, epsabs=1e-13, epsrel=1e-13, limit=400)
        assert T.g_gemischt(a, k) == pytest.approx(ref, abs=1e-9), (k, a)


def test_verzweigungsprozess_direkt_simuliert_gegen_die_grenzwerte():
    """R0 = 3, k = 1: gemischt-geometrisch 0,529 bei exponentieller, negativ binomial 1/3 bei fester Dauer; 6000 Prozesse je Dauer, 4 Standardfehler; die beiden Modelle sind unterscheidbar."""
    g = REF.SplitMix64(31337)
    R = 6000
    pa = REF.verzweigung_direkt(g, 3.0, "exp", R)
    pb = REF.verzweigung_direkt(g, 3.0, "fest", R)
    qa, qb = T.q_gemischt(3.0, 1.0, "exp"), T.q_gemischt(3.0, 1.0, "fest")
    assert abs(pa - qa) < 4 * math.sqrt(qa * (1 - qa) / R) and abs(pb - qb) < 4 * math.sqrt(qb * (1 - qb) / R)
    assert pa - pb > 0.1 and qa - qb > 0.19


# ------------------------------------------------------------------ Läufezahl
@pytest.mark.parametrize("n, p1, p2", [(6, 0.7, 0.2), (9, 0.5, 0.45), (12, 0.8, 0.3)])
def test_exakte_guete_gegen_doppelschleife(n, p1, p2):
    assert T.guete_exakt(p1, p2, n) == pytest.approx(REF.binom_guete_brute(n, p1, p2), abs=1e-12)


def test_guete_exakt_gegen_normalnaeherung_und_laeufezahl():
    """R0 = 1,5, I0 = 1, k = 5 gegen ∞: Normalnäherung und exakte Güte liegen bei n = 4000 beieinander, die Läufezahl für Güte 0,8 ist die der Normalnäherung."""
    pa, pb = T.q_gemischt(1.5, 5.0, "exp"), 2 / 3
    n8 = T.laeufe_gueter(pa, pb, 0.8)
    assert T.guete_normal(pa, pb, round(n8)) == pytest.approx(0.8, abs=3e-3)
    assert T.guete_exakt(pa, pb, round(n8)) == pytest.approx(0.8, abs=0.05)
    assert T.guete_exakt(pa, pb, 1000) < T.guete_exakt(pa, pb, 3000) < T.guete_exakt(pa, pb, 4000)


# ------------------------------------------------------------------ Zerlegung des Mittels
@pytest.mark.parametrize("R0, I0, tol", [(2.0, 1, 0.003), (3.0, 1, 0.003), (1.5, 1, 0.005)])
def test_mittel_ueber_alle_laeufe_gleich_eins_minus_q_hoch_i0_mal_z(R0, I0, tol):
    N = 1000
    d = X.verteilung_exp(N, R0, I0)
    z = T.gleichung_z(R0, I0 / N)
    vorhersage = T.zerlegung_vorhersage(R0, I0, N)
    assert X.mittel_anteil(d, N) == pytest.approx(vorhersage["mittel"], abs=tol)
    assert z - X.mittel_anteil(d, N) == pytest.approx(vorhersage["fehler"], abs=tol)
