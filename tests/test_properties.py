"""Eigenschaften (gelten für jede Einstellung) und Zweig-Test (jede Spalte ändert die Zahl in mindestens einer Zelle)."""

import itertools
import math

import numpy as np
import pytest

import abb_constants as C
import abb_evaluation as ev
import abb_exakt as X
import abb_sellke as S
import abb_theorie as T


def test_verteilung_summiert_zu_eins_und_hat_keine_masse_unter_i0():
    for N, R0, I0 in itertools.product((5, 40, 200), (0.8, 1.0, 1.5, 4.0), (1, 3)):
        d = X.verteilung_exp(N, R0, I0)
        assert sum(d) == pytest.approx(1.0, abs=1e-12) and min(d) >= 0.0 and sum(d[:I0]) == 0.0, (N, R0, I0)


def test_endgroesse_liegt_zwischen_i0_und_n_und_ist_ganzzahlig():
    for dauer in ("exp", "fest"):
        for k in (None, 0.3):
            z = S.endgroesse(11, 80, 1.7, 3, 400, dauer, k)
            assert z.min() >= 3 and z.max() <= 80 and np.all(z == np.round(z)), (dauer, k)


def test_anteil_ohne_ausbruch_waechst_mit_der_schwelle():
    for R0, I0 in ((1.1, 1), (1.5, 1), (2.0, 5), (3.0, 1)):
        d = X.verteilung_exp(200, R0, I0)
        werte = [X.anteil_unter(d, c) for c in range(0, 201)]
        assert all(a <= b + 1e-15 for a, b in zip(werte, werte[1:])) and werte[0] == 0.0 and werte[-1] == pytest.approx(1.0 - d[200], abs=1e-12)


def test_grenzwert_faellt_mit_k_und_feste_dauer_liegt_unter_exponentieller():
    """Mehr Streuung der Ansteckungskraft (kleineres k) heißt mehr Aussterben; die feste Dauer streut weniger als die exponentielle (gleiches R0, I0 = 1)."""
    for R0 in (1.3, 2.0, 3.0, 5.0):
        for dauer in ("exp", "fest"):
            qs = [T.q_gemischt(R0, k, dauer) for k in (0.1, 0.2, 0.5, 1.0, 2.0, 5.0, 10.0, 20.0)] + [T.q_gemischt(R0, None, dauer)]
            assert all(a > b for a, b in zip(qs, qs[1:])), (R0, dauer, qs)
        for k in (0.1, 1.0, 5.0, None):
            assert T.q_gemischt(R0, k, "fest") < T.q_gemischt(R0, k, "exp"), (R0, k)
    assert T.q_fest(2.0) < T.q_exp(2.0)


def test_grenzwert_ist_ein_fixpunkt_der_erzeugenden_funktion():
    for R0, k in ((1.5, 0.5), (3.0, 1.0), (2.0, 5.0)):
        q = T.q_gemischt(R0, k, "exp")
        assert T.g_gemischt(R0 * (1.0 - q), k) == pytest.approx(q, abs=1e-9)
        qf = T.q_gemischt(R0, k, "fest")
        assert (1.0 + R0 * (1.0 - qf) / k) ** (-k) == pytest.approx(qf, abs=1e-9)


def test_mittel_ueber_alle_laeufe_ist_eins_minus_q_hoch_i0_mal_z():
    for R0, I0 in ((1.5, 1), (2.0, 1), (2.0, 5), (3.0, 1)):
        N = 600
        d = X.verteilung_exp(N, R0, I0)
        z = T.gleichung_z(R0, I0 / N)
        assert X.mittel_anteil(d, N) == pytest.approx((1.0 - T.q_exp(R0, I0)) * z, abs=0.006), (R0, I0)


def test_mehr_anfangsinfizierte_heisst_seltener_kein_ausbruch():
    for dauer in ("exp", "fest"):
        qs = [T.q_grenzwert(2.0, I0, dauer) for I0 in (1, 2, 5, 10, 20)]
        assert all(a > b for a, b in zip(qs, qs[1:]))


# ------------------------------------------------------------------ Zweig-Test: jede Spalte ändert die Zahl in mindestens einer Zelle
def test_jede_spalte_aendert_die_zahl_in_mindestens_einer_zelle():
    """Dauer (exp gegen fest), Form k und Anfangsinfizierte I0 verändern den Grenzwert in mindestens einer Zelle des Gitters; eine Spalte ohne Wirkung wäre ein totes Stellrad.
    Nullspalten sind als Befund benannt (nächster Test): bei R0 = 3, I0 = 5 und fester Dauer ist der Anteil so klein, dass die Simulation nur Nullen zeigt."""
    zellen = [(R0, I0) for R0 in C.R0_GITTER_EINGEFROREN for I0 in C.I0_GITTER_EINGEFROREN]
    assert any(abs(T.q_grenzwert(R0, I0, "exp") - T.q_grenzwert(R0, I0, "fest")) > 0.01 for R0, I0 in zellen)
    assert any(abs(T.q_gemischt(R0, 0.5, "exp", I0) - T.q_gemischt(R0, None, "exp", I0)) > 0.01 for R0, I0 in zellen)
    assert any(abs(T.q_gemischt(R0, 0.5, "fest", I0) - T.q_gemischt(R0, None, "fest", I0)) > 0.01 for R0, I0 in zellen)
    assert any(abs(T.q_exp(R0, 1) - T.q_exp(R0, 5)) > 0.01 for R0, _ in zellen)
    # dieselben Spalten in den Experimenten der App: jede Einstellung verändert das Ergebnis des Experiments
    basis = ev.Settings(n=200, r0=2.0, laeufe=300)
    assert ev.ausbruch(basis)["p"] != ev.ausbruch(ev.Settings(n=200, r0=2.0, laeufe=300, dauer="fest"))["p"]
    assert ev.ausbruch(basis)["grenzwert"] != ev.ausbruch(ev.Settings(n=200, r0=2.0, laeufe=300, i0=5))["grenzwert"]
    assert ev.ungleich(basis)["p"] != ev.ungleich(ev.Settings(n=200, r0=2.0, laeufe=300, k=0.2))["p"]
    assert ev.definition(basis)["zeilen"][4]["live"] != ev.definition(ev.Settings(n=200, r0=1.2))["zeilen"][4]["live"]
    assert ev.laeufe_zahl(ev.Settings())["laeufe_fuer_gueter_0_8"] != ev.laeufe_zahl(ev.Settings(ka=2.0))["laeufe_fuer_gueter_0_8"]


def test_nullspalte_feste_dauer_i0_5_r0_3_ist_ein_befund_kein_widerspruch():
    """R0 = 3, I0 = 5, feste Dauer, N = 1000: der exakte Anteil ohne Ausbruch ist nicht null, aber so klein (unter 0,01 %), dass 20 000 Läufe ihn meist nicht treffen."""
    q = T.q_fest(3.0, 5)
    assert 0.0 < q < 1e-6
    erwartet_in_20000 = 20000 * q
    assert erwartet_in_20000 < 0.05


def test_gleichung_ist_monoton_in_r0_und_i0_anteil():
    zs = [T.gleichung_z(R0, 0.001) for R0 in (1.1, 1.5, 2.0, 3.0, 5.0)]
    assert all(a < b for a, b in zip(zs, zs[1:])) and all(0.0 < z < 1.0 for z in zs)
    assert math.isclose(T.gleichung_z(1.0, 0.0), 0.0, abs_tol=1e-6)
