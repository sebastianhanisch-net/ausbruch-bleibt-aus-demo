"""Kern gegen Handrechnung: exakte Kette bei N = 3, geometrische Nachkommenzahl und q = 1/R0, Poisson-Fixpunkt, Gleichung, Läufezahl (DEMO-PLAYBOOK §1b und §12).

Handrechnung N = 3, R0 = 2, I0 = 1 (Dauer Exp(1)); Zustand (S, I), a = R0 S/N, Ansteckung mit p = a/(a + 1), sonst Genesung:
(2, 1): a = 4/3, p = 4/7; Genesung (3/7) beendet mit Endgröße 1. Ansteckung führt nach (1, 2): a = 2/3, p = 2/5; Genesung (3/5) führt nach (1, 1): a = 2/3, p = 2/5,
Genesung (3/5) beendet mit Endgröße 2. Also P(2) = 4/7 · 3/5 · 3/5 = 36/175; alles andere endet bei 3: P(3) = 1 - 3/7 - 36/175 = 64/175."""

import math
from fractions import Fraction

import pytest

import abb_exakt as X
import abb_theorie as T


def test_handwerte_endgroesse_bei_n_gleich_3():
    """P(1) = 3/7, P(2) = 36/175, P(3) = 64/175: die Rechnung steht in der Modul-Beschreibung."""
    d = X.verteilung_exp(3, 2.0, 1)
    assert d[1] == pytest.approx(3 / 7, abs=1e-14)
    assert d[2] == pytest.approx(36 / 175, abs=1e-14)
    assert d[3] == pytest.approx(64 / 175, abs=1e-14)
    assert d[0] == 0.0 and sum(d) == pytest.approx(1.0, abs=1e-14)
    # die erste Wahrscheinlichkeit ist 1 / (1 + R0 (N - 1)/N): von Hand 1 / (1 + 2 · 2/3) = 3/7
    assert d[1] == pytest.approx(1 / (1 + 2.0 * 2 / 3), abs=1e-14)
    p1 = Fraction(4, 7)
    p2 = Fraction(2, 5)
    zwei = p1 * (1 - p2) * (1 - p2)
    assert float(zwei) == pytest.approx(36 / 175, abs=1e-14) and zwei == Fraction(36, 175)
    assert float(1 - Fraction(3, 7) - zwei) == pytest.approx(d[3], abs=1e-14)


def test_grenzwert_exponentiell_ist_eins_durch_r0_hoch_i0():
    for R0 in (1.1, 1.5, 2.0, 3.0, 5.0):
        for I0 in (1, 5):
            assert T.q_exp(R0, I0) == pytest.approx((1.0 / R0) ** I0, rel=1e-15)
    assert T.q_exp(1.0, 3) == 1.0 and T.q_exp(0.8, 1) == 1.0       # R0 <= 1: sicheres Aussterben


def test_grenzwert_feste_dauer_ist_der_poisson_fixpunkt():
    """q = exp(R0 (q - 1)); Handwerte (Rechnung, nicht Abschrift): q_fest(2) ist die kleinste Lösung von q = e^(2q-2), also 0,2031878699799; für R0 = 3: 0,0595202."""
    assert T.q_fest(2.0) == pytest.approx(0.2031878699799, abs=1e-10)
    assert T.q_fest(3.0) == pytest.approx(0.0595202092926, abs=1e-10)
    for R0 in (1.1, 1.5, 2.0, 3.0, 5.0):
        q = T.q_fest(R0)
        assert q == pytest.approx(math.exp(R0 * (q - 1.0)), abs=1e-12) and q < 1.0 / R0


def test_gamma_mischung_handwerte():
    """R0 = 3, k = 1: negativ binomial (feste Dauer) G(s) = 1/(1 + 3 (1 - s)) hat q = 1/3 wie die geometrische Verteilung; gemischt-geometrisch (exponentielle Dauer) 0,5290."""
    assert T.q_gemischt(3.0, 1.0, "fest") == pytest.approx(1 / 3, abs=1e-9)
    assert T.q_gemischt(3.0, 1.0, "exp") == pytest.approx(0.5290, abs=1e-4)
    assert T.q_gemischt(2.0, 0.1, "exp") == pytest.approx(0.9287, abs=1e-4)
    assert T.q_gemischt(3.0, None, "exp") == pytest.approx(1 / 3) and T.q_gemischt(3.0, None, "fest") == pytest.approx(T.q_fest(3.0))
    assert T.q_gemischt(3.0, 1.0, "exp", I0=5) == pytest.approx(T.q_gemischt(3.0, 1.0, "exp") ** 5, rel=1e-12)


def test_gleichung_handwerte():
    """z = 1 - exp(-R0 z): für R0 = 2 gilt z = 0,7968121300200 (positiver Fixpunkt); mit I0/N > 0 liegt z darüber (der Anfangsanteil kommt hinzu); R0 <= 1 gibt 0."""
    z = T.gleichung_z(2.0, 0.0)
    assert z == pytest.approx(0.7968121300200, abs=1e-10) and z == pytest.approx(1.0 - math.exp(-2.0 * z), abs=1e-12)
    assert z < T.gleichung_z(2.0, 1e-4) < z + 1e-4
    assert T.gleichung_z(0.8, 0.0) == pytest.approx(0.0, abs=1e-9)
    assert T.gleichung_z(3.0, 0.0) == pytest.approx(0.9404796 , abs=1e-6)


def test_zerlegung_vorhersage_handwerte():
    """Mittel über alle Läufe (1 - q^I0) z und Fehler der Gleichung q^I0 z; R0 = 2, I0 = 1, N = 10 000: q = 1/2."""
    d = T.zerlegung_vorhersage(2.0, 1, 10000)
    assert d["q_i0"] == 0.5 and d["fehler"] == pytest.approx(0.5 * d["z"]) and d["mittel"] == pytest.approx(0.5 * d["z"])
    assert d["fehler"] + d["mittel"] == pytest.approx(d["z"])


def test_laeufezahl_handwerte():
    """Erwartetes z = |p1 - p2| / sqrt((p1 (1-p1) + p2 (1-p2)) / n). Handrechnung p1 = 0,7, p2 = 0,6, n = 100: 0,1 / sqrt((0,21 + 0,24) / 100) = 0,1 / 0,067082 = 1,4907."""
    assert T.erwartetes_z(0.7, 0.6, 100) == pytest.approx(0.1 / math.sqrt(0.45 / 100), rel=1e-12)
    assert T.erwartetes_z(0.7, 0.6, 100) == pytest.approx(1.4907, abs=1e-4)
    # n für Güte 0,8: ((3 sqrt(2 pb (1-pb)) + 0,8416212 sqrt(v)) / d)^2 mit pb = 0,65, v = 0,45
    n = ((3 * math.sqrt(2 * 0.65 * 0.35) + 0.8416212335729143 * math.sqrt(0.45)) / 0.1) ** 2
    assert T.laeufe_gueter(0.7, 0.6, 0.8) == pytest.approx(n, rel=1e-6)
    # Güte (Normalnäherung) bei genau diesem n ist 0,8 (bis auf den zweiten Rand)
    assert T.guete_normal(0.7, 0.6, round(n)) == pytest.approx(0.8, abs=2e-3)
