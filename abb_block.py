"""Zählerbasierter, vektorisierter SplitMix64 mit plattformfesten Funktionen (nur +, -, *, /, sqrt, frexp, ldexp: IEEE-exakt, auf Windows und Linux bitgleich).

`uniform(seed, zaehler)` ist der `zaehler`-te Aufruf von `abb_rng.SplitMix64(seed).random()` (zählt ab 1), nur für ein ganzes Feld von Zählern auf einmal
(Gleichheitstest in `tests/test_block.py`). Jeder Lauf einer Simulation bekommt einen eigenen Zählerbereich: gleiche Eingabe, gleiche Zahlen, gleich in
welchen Blöcken gerechnet wird.

Warum nicht `np.log`: die C-Bibliothek rundet Logarithmus und Kosinus je nach System in der letzten Stelle verschieden (`abb_rng.py` erklärt das für die
skalare Fassung, die mit `decimal` rechnet und für Millionen Werte viel zu langsam wäre). `log_exakt`, `exp_exakt` und `cos_2pi` rechnen deshalb mit
Reihen aus Grundrechenarten; sie sind auf wenige Einheiten der letzten Stelle genau (Test gegen `abb_rng.exact_log`), aber vor allem auf jedem System bitgleich."""

import math

import numpy as np

GOLDEN = np.uint64(0x9E3779B97F4A7C15)
M1 = np.uint64(0xBF58476D1CE4E5B9)
M2 = np.uint64(0x94D049BB133111EB)
MASK = (1 << 64) - 1

# Zählerbereiche: je Strom 2^18 Zähler (N bis 2^18 - 1), je Lauf 2^27 (genug für alle Ströme der Gamma-Ziehung)
REG = 1 << 18
STRIDE = 1 << 27

LN2_HI = 0.693147180369123816490       # 32 gültige Bits: e * LN2_HI ist für |e| < 2^20 exakt
LN2_LO = 1.90821492927058770002e-10    # Rest: ln 2 = LN2_HI + LN2_LO
SQRT_HALF = 0.7071067811865476
_ATANH = [1.0 / (2 * n + 1) for n in range(12)]   # Koeffizienten 1, 1/3, 1/5, ... der Reihe 2 s (1 + s^2/3 + s^4/5 + ...)
_EXP_TERME = [1.0 / math.factorial(n) for n in range(18)]
INV_LN2 = 1.4426950408889634


def mix64(z):
    z = np.asarray(z, dtype=np.uint64)
    with np.errstate(over="ignore"):
        z = (z ^ (z >> np.uint64(30))) * M1
        z = (z ^ (z >> np.uint64(27))) * M2
        return z ^ (z >> np.uint64(31))


def uniform(seed, zaehler):
    """Gleichverteilt in [0, 1) mit 53 Bit: der `zaehler`-te (ab 1) Aufruf von SplitMix64(seed).random(); `zaehler` darf ein Feld sein."""
    c = np.asarray(zaehler, dtype=np.uint64)
    with np.errstate(over="ignore"):
        z = np.uint64(int(seed) & MASK) + c * GOLDEN
    return (mix64(z) >> np.uint64(11)).astype(np.float64) / float(1 << 53)


def zell_seed(basis, *marken):
    """Aus einem Zufalls-Seed und ganzzahligen Marken einen neuen Zufalls-Seed ableiten (je Zelle einer Messreihe ein eigener Strom)."""
    z = int(basis) & MASK
    for marke in marken:
        z = int(mix64(np.uint64((z + (int(marke) + 1) * 0x9E3779B97F4A7C15) & MASK)))
    return z


def log_exakt(x):
    """Natürlicher Logarithmus für x > 0 (normale Zahlen) aus Grundrechenarten: x = m 2^e mit m in [sqrt(1/2), sqrt(2)), ln m = 2 atanh((m-1)/(m+1))."""
    x = np.asarray(x, dtype=np.float64)
    m, e = np.frexp(x)
    klein = m < SQRT_HALF
    m = np.where(klein, m * 2.0, m)
    e = e - klein.astype(e.dtype)
    s = (m - 1.0) / (m + 1.0)
    s2 = s * s
    p = _ATANH[-1]
    for c in _ATANH[-2::-1]:
        p = p * s2 + c
    r = 2.0 * s * p
    ef = e.astype(np.float64)
    return (ef * LN2_HI + r) + ef * LN2_LO


def exp_exakt(y):
    """e^y für y <= 0 (|y| < 700) aus Grundrechenarten: y = n ln 2 + r, |r| <= ln 2 / 2, Taylorreihe, dann ldexp (exakt)."""
    y = np.asarray(y, dtype=np.float64)
    n = np.floor(y * INV_LN2 + 0.5)
    r = (y - n * LN2_HI) - n * LN2_LO
    p = _EXP_TERME[-1]
    for c in _EXP_TERME[-2::-1]:
        p = p * r + c
    return np.ldexp(p, n.astype(np.int64))


def cos_2pi(u):
    """cos(2 pi u) für u in [0, 1): Spiegelung auf [0, 1/4], dann Taylorreihe in Grundrechenarten (Winkel höchstens pi/2)."""
    u = np.asarray(u, dtype=np.float64)
    w = np.minimum(u, 1.0 - u)               # cos(2 pi u) = cos(2 pi (1 - u))
    viertel = w > 0.25
    w = np.where(viertel, 0.5 - w, w)        # cos(2 pi w) = -cos(2 pi (1/2 - w))
    t = 2.0 * math.pi * w
    t2 = t * t
    p = np.ones_like(t2)   # cos t als Horner-Schachtelung 1 - t^2/2 (1 - t^2/12 (1 - t^2/30 (...)))
    for n in range(13, -1, -1):
        p = 1.0 - p * t2 / ((2 * n + 1) * (2 * n + 2))
    return np.where(viertel, -p, p)


def exp1(seed, zaehler):
    """Exponentialverteilt mit Mittel 1 (Inversion: -ln(1 - u), 1 - u liegt in (0, 1])."""
    return -log_exakt(1.0 - uniform(seed, zaehler))


def gamma_mittel1(seed, basis, k):
    """Gamma-verteilt mit Form k und Mittel 1 (Maßstab 1/k), Marsaglia und Tsang (2000) mit Zählern; `basis` ist ein Feld von Basiszählern (uint64).
    Für k < 1 wird Form k + 1 gezogen und mit u^(1/k) multipliziert."""
    flach = np.asarray(basis, dtype=np.uint64).reshape(-1)
    n = flach.size
    aus = np.empty(n)
    alpha = k + 1.0 if k < 1.0 else float(k)
    d = alpha - 1.0 / 3.0
    c = 1.0 / math.sqrt(9.0 * d)
    offen = np.arange(n)
    for versuch in range(24):
        b = flach[offen]
        o = 2 + 3 * versuch
        u1 = uniform(seed, b + np.uint64(REG * o))
        u2 = uniform(seed, b + np.uint64(REG * (o + 1)))
        u3 = uniform(seed, b + np.uint64(REG * (o + 2)))
        xx = np.sqrt(-2.0 * log_exakt(1.0 - u1)) * cos_2pi(u2)
        t = 1.0 + c * xx
        v = t * t * t
        positiv = v > 0
        vs = np.where(positiv, v, 1.0)
        ok = positiv & (log_exakt(1.0 - u3) < 0.5 * xx * xx + d - d * v + d * log_exakt(vs))
        aus[offen[ok]] = d * v[ok]
        offen = offen[~ok]
        if offen.size == 0:
            break
    if offen.size:
        raise RuntimeError("Gamma-Ziehung: nicht alle Versuche angenommen")
    if k < 1.0:
        ub = 1.0 - uniform(seed, flach + np.uint64(REG * 80))
        aus = aus * exp_exakt(log_exakt(ub) / k)
    return (aus / k).reshape(np.asarray(basis).shape)
