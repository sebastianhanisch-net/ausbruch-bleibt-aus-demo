"""Zufallsquelle: die Kopie `abb_rng.py` (Anker und Kopier-Test) und der zählerbasierte Block `abb_block.py` (gleiche Zahlen wie die skalare Folge, plattformfeste Funktionen).

Der Block rechnet mit Reihen aus Grundrechenarten statt mit `np.log`: Er muss die plattformfeste, aber langsame `exact_log` (Dezimalarithmetik) auf wenige Einheiten der letzten Stelle treffen."""

import math
from pathlib import Path

import numpy as np
import pytest

import abb_block as B
import abb_rng as R
import abb_sellke as S

ROOT = Path(__file__).resolve().parent.parent
VORLAGE = ROOT.parent / "sebastianhanisch-website" / "tools" / "templates" / "rng_splitmix64_exact.py"


# ------------------------------------------------------------------ Kopie der Vorlage
def test_splitmix64_bekannte_folge_zum_zufalls_seed_null():
    r = R.SplitMix64(0)
    assert [r.next_u64() for _ in range(3)] == [0xE220A8397B1DCDAF, 0x6E789E6AA1B965F4, 0x06C45D188009454F]


def test_random_anker_bitgleich():
    r = R.SplitMix64(42)
    assert [r.random().hex() for _ in range(2)] == ["0x1.7bae644c5fd6dp-1", "0x1.477f199d93378p-3"]


def test_exact_log_und_exact_cos_an_bekannten_werten():
    assert R.exact_log(1.0) == 0.0 and R.exact_log(2.0) == 0.6931471805599453 and R.exact_log(10.0) == 2.302585092994046
    assert R.exact_cos(0.0) == 1.0 and R.exact_cos(1.0) == 0.5403023058681398


def test_kopie_gleicht_der_vorlage_wenn_sie_erreichbar_ist():
    if not VORLAGE.exists():
        pytest.skip("Vorlage nicht erreichbar (eigenständiges Repository)")
    assert (ROOT / "abb_rng.py").read_bytes() == VORLAGE.read_bytes()


# ------------------------------------------------------------------ Block gegen die skalare Folge
def test_uniform_ist_der_zaehler_te_aufruf_der_skalaren_folge():
    for seed in (0, 1, 123456789, 0x5BE0CD19137E2179):
        g = R.SplitMix64(seed)
        skalar = np.array([g.random() for _ in range(500)])
        assert np.array_equal(skalar, B.uniform(seed, np.arange(1, 501)))


def test_uniform_liegt_in_null_bis_eins_und_ist_gleichverteilt_im_groben():
    u = B.uniform(7, np.arange(1, 200001))
    assert u.min() >= 0.0 and u.max() < 1.0
    assert abs(u.mean() - 0.5) < 0.005 and abs(u.var() - 1 / 12) < 0.002


def test_zell_seed_ist_deterministisch_und_trennt_die_marken():
    assert B.zell_seed(5, 1, 2) == B.zell_seed(5, 1, 2)
    assert len({B.zell_seed(5, m) for m in range(50)}) == 50 and B.zell_seed(5, 1) != B.zell_seed(6, 1)


# ------------------------------------------------------------------ Funktionen gegen exact_log (Dezimalarithmetik)
def _ulp_abstand(a: float, b: float) -> float:
    return abs(a - b) / math.ulp(b) if b != 0 else abs(a)


def test_log_exakt_trifft_exact_log_auf_vier_einheiten_der_letzten_stelle():
    xs = np.concatenate([np.linspace(1e-6, 1.0, 600), 1.0 - np.logspace(-15, -1, 120), np.linspace(1.0, 50.0, 100), [2.0 ** -53, 0.5, 1.0, 2.0, 1e-300, 1e10]])
    xs = xs[xs > 0]
    mein = B.log_exakt(xs)
    for x, y in zip(xs, mein):
        assert _ulp_abstand(float(y), R.exact_log(float(x))) <= 4.0, x
    assert B.log_exakt(np.array([1.0]))[0] == 0.0


def test_exp_exakt_gegen_math_exp():
    for y in np.concatenate([-np.linspace(0, 40, 200), [-1e-9, -700.0]]):
        assert B.exp_exakt(np.array([y]))[0] == pytest.approx(math.exp(y), rel=1e-14, abs=0.0), y


def test_cos_2pi_gegen_exact_cos():
    u = np.concatenate([np.linspace(0.0, 0.999, 300), [0.25, 0.5, 0.75, 1e-12]])
    mein = B.cos_2pi(u)
    for a, v in zip(u, mein):
        assert abs(float(v) - R.exact_cos(2.0 * math.pi * float(a))) < 2e-15, a


def test_exp1_hat_mittel_eins_und_varianz_eins():
    e = B.exp1(11, np.arange(1, 400001))
    assert abs(e.mean() - 1.0) < 0.01 and abs(e.var() - 1.0) < 0.03 and e.min() >= 0.0


@pytest.mark.parametrize("k", [0.1, 0.5, 1.0, 5.0])
def test_gamma_hat_mittel_eins_und_varianz_eins_durch_k(k):
    g = B.gamma_mittel1(13, np.arange(1, 100001, dtype=np.uint64), k)
    n = 100000
    assert abs(g.mean() - 1.0) < 6 * math.sqrt(1.0 / k / n)                               # Standardfehler des Mittels: sqrt(Varianz / n), Varianz 1/k
    assert abs(g.var() - 1.0 / k) < 6 * math.sqrt((6.0 / k + 2.0) / n) / k and g.min() > 0  # relativer Standardfehler der Varianz: sqrt((Kurtosis - 1) / n), Kurtosis 3 + 6/k


# ------------------------------------------------------------------ gleiche Läufe, gleich in welchem Block
def test_endgroessen_haengen_nicht_von_der_blockgroesse_ab(monkeypatch):
    a = S.endgroesse(99, 60, 2.0, 1, 40, "exp", None)
    b = S.endgroesse(99, 60, 2.0, 2, 40, "fest", 1.0)
    monkeypatch.setattr(S, "BLOCK_ELEMENTE", 100)
    assert np.array_equal(a, S.endgroesse(99, 60, 2.0, 1, 40, "exp", None))
    assert np.array_equal(b, S.endgroesse(99, 60, 2.0, 2, 40, "fest", 1.0))


def test_lauf_start_verschiebt_die_laeufe():
    ganz = S.endgroesse(5, 50, 2.0, 1, 30, "exp")
    assert np.array_equal(ganz[10:20], S.endgroesse(5, 50, 2.0, 1, 10, "exp", lauf_start=10))
