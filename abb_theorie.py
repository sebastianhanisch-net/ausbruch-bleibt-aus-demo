"""Theorie: die Gleichung für den Mittelwert, die Grenzwerte für N gegen unendlich (Verzweigungsprozess) und die Läufezahl.

**Die Gleichung („Mittelfeld“)** liefert für den Anteil z der je Infizierten die Endgrößengleichung z = 1 - (1 - I0/N) exp(-R0 z): eine Kurve, kein Zufall,
und bei R0 > 1 eine positive Endgröße (z > 0); ob sie die Ausbruchsschwelle θ · N erreicht, hängt bei R0 nahe 1 an θ.

**Grenzwerte N gegen unendlich.** Die ersten Infizierten bilden einen Verzweigungsprozess; mit I0 Anfangsinfizierten stirbt er mit q^I0 aus, q die kleinste Lösung von G(q) = q.
* Dauer exponentiell, alle gleich ansteckend: Nachkommenzahl geometrisch, G(s) = 1 / (1 + R0 (1 - s)), q = 1/R0.
* Dauer fest, alle gleich: Poisson(R0), G(s) = exp(R0 (s - 1)), q_fest < 1/R0.
* Ansteckungskraft gamma-verteilt (Mittel 1, Form k; kleines k = sehr ungleich), feste Dauer: negativ binomial, G(s) = (1 + R0 (1 - s) / k)^(-k).
* Ansteckungskraft gamma-verteilt, Dauer exponentiell: gemischt-geometrisch, G(s) = Integral von e^-t (1 + t R0 (1 - s) / k)^(-k) über t von 0 bis unendlich
  (Quadratur Gauß-Legendre; für k gegen unendlich 1/(1 + R0 (1 - s)))."""

import math

import numpy as np

_GLX, _GLW = np.polynomial.legendre.leggauss(16)
_LO = np.array([2.0 ** -(j + 1) for j in range(60)])
_HI = np.array([2.0 ** -j for j in range(60)])
_U = 0.5 * (_HI - _LO)[:, None] * _GLX[None, :] + 0.5 * (_HI + _LO)[:, None]   # Knoten auf [2^-(j+1), 2^-j], j = 0 bis 59
_W = 0.5 * (_HI - _LO)[:, None] * _GLW[None, :]
_LNU = np.log(_U)


def gleichung_z(R0: float, anteil_i0: float = 0.0) -> float:
    """Endgröße der Gleichung als Anteil: kleinste nichtnegative Lösung von z = 1 - (1 - a) exp(-R0 z), a = I0/N (Bisektion; f ist konvex, f(0) = -a, f(1) > 0)."""
    if not 0 <= anteil_i0 <= 1:
        raise ValueError("I0/N muss zwischen 0 und 1 liegen")
    lo, hi = 0.0, 1.0
    for _ in range(200):
        mid = 0.5 * (lo + hi)
        if mid - 1.0 + (1.0 - anteil_i0) * math.exp(-R0 * mid) < 0.0:
            lo = mid
        else:
            hi = mid
    return 0.5 * (lo + hi)


def q_exp(R0: float, I0: int = 1) -> float:
    """Grenzwert für exponentielle Dauer, alle gleich ansteckend: (1/R0)^I0, bei R0 <= 1 gleich 1."""
    return 1.0 if R0 <= 1.0 else (1.0 / R0) ** I0


def q_fest(R0: float, I0: int = 1) -> float:
    """Grenzwert für feste Dauer, alle gleich: kleinste Lösung von q = exp(R0 (q - 1)), hoch I0 (Bisektion von G(s) - s auf [0, 1))."""
    if R0 <= 1.0:
        return 1.0
    lo, hi = 0.0, 1.0 - 1e-12
    for _ in range(200):
        mid = 0.5 * (lo + hi)
        if math.exp(R0 * (mid - 1.0)) - mid > 0:
            lo = mid
        else:
            hi = mid
    return (0.5 * (lo + hi)) ** I0


def g_gemischt(a: float, k: float) -> float:
    """G(s) für exponentielle Dauer und gamma-verteilte Kraft, a = R0 (1 - s): Integral von e^-t (1 + t a/k)^-k dt = Integral über u in (0, 1) von (1 - (a/k) ln u)^-k."""
    return float((_W * (1.0 - (a / k) * _LNU) ** (-k)).sum())


def q_gemischt(R0: float, k, dauer: str = "exp", I0: int = 1) -> float:
    """Grenzwert mit ungleicher Ansteckungskraft (Gamma, Mittel 1, Form k; k = None heißt alle gleich): „exp“ gemischt-geometrisch, „fest“ negativ binomial."""
    if R0 <= 1.0:
        return 1.0
    if k is None:
        return q_exp(R0, I0) if dauer == "exp" else q_fest(R0, I0)
    if dauer == "exp":
        def G(s):
            return g_gemischt(R0 * (1.0 - s), k)
    elif dauer == "fest":
        def G(s):
            return (1.0 + R0 * (1.0 - s) / k) ** (-k)
    else:
        raise ValueError(f"Dauer {dauer!r} unbekannt")
    lo, hi = 0.0, 1.0 - 1e-9
    for _ in range(200):
        mid = 0.5 * (lo + hi)
        if G(mid) - mid > 0:
            lo = mid
        else:
            hi = mid
    return (0.5 * (lo + hi)) ** I0


def q_grenzwert(R0: float, I0: int, dauer: str, k=None) -> float:
    """Grenzwert N gegen unendlich der Wahrscheinlichkeit, dass der Ausbruch ausbleibt, für die gewählte Dauer und Ansteckungskraft."""
    return q_gemischt(R0, k, dauer, I0)


def zerlegung_vorhersage(R0: float, I0: int, N: int, dauer: str = "exp") -> dict:
    """Zerlegung des Mittels über alle Läufe nach der Theorie: ein Anteil q^I0 der Läufe bleibt klein (Grenzwert N gegen unendlich), der Rest erreicht ungefähr die Gleichung z.
    Daraus folgt für das Mittel aller Läufe (1 - q^I0) z und für den Fehler der Gleichung q^I0 z (nicht (1 - q^I0) z)."""
    z = gleichung_z(R0, I0 / N)
    qi = q_grenzwert(R0, I0, dauer)
    return {"z": z, "q_i0": qi, "mittel": (1.0 - qi) * z, "fehler": qi * z}


# ------------------------------------------------------------------ Läufezahl (Zwei-Stichproben-z-Test)
def _phi(x: float) -> float:
    return 0.5 * (1.0 + math.erf(x / math.sqrt(2.0)))


def erwartetes_z(p1: float, p2: float, n: int) -> float:
    """Erwarteter Betrag des z-Werts beim Vergleich zweier Anteile mit je n Läufen: |p1 - p2| / sqrt((p1 (1 - p1) + p2 (1 - p2)) / n)."""
    v = p1 * (1 - p1) + p2 * (1 - p2)
    return abs(p1 - p2) / math.sqrt(v / n) if v > 0 else float("inf")


def laeufe_gueter(p1: float, p2: float, gueter: float = 0.8, z_alpha: float = 3.0) -> float:
    """Läufe je Spalte, damit |z| > z_alpha mit der Wahrscheinlichkeit `gueter` eintritt (Normalnäherung): n = ((z_a sqrt(2 pb (1-pb)) + z_b sqrt(v)) / d)^2."""
    d = abs(p1 - p2)
    pb = 0.5 * (p1 + p2)
    v = p1 * (1 - p1) + p2 * (1 - p2)
    z_beta = _normal_quantil(gueter)
    return ((z_alpha * math.sqrt(2 * pb * (1 - pb)) + z_beta * math.sqrt(v)) / d) ** 2


def _normal_quantil(p: float) -> float:
    lo, hi = -10.0, 10.0
    for _ in range(100):
        mid = 0.5 * (lo + hi)
        if _phi(mid) < p:
            lo = mid
        else:
            hi = mid
    return 0.5 * (lo + hi)


def guete_normal(p1: float, p2: float, n: int, z_alpha: float = 3.0) -> float:
    """Güte des Tests |z| > z_alpha in der Normalnäherung (beide Seiten): Phi((d sqrt n - z_a sqrt(2 pb (1-pb))) / sqrt v) + Phi((-d sqrt n - z_a sqrt(2 pb (1-pb))) / sqrt v)."""
    d = abs(p1 - p2)
    pb = 0.5 * (p1 + p2)
    v = p1 * (1 - p1) + p2 * (1 - p2)
    s = math.sqrt(v)
    a = z_alpha * math.sqrt(2 * pb * (1 - pb))
    return _phi((d * math.sqrt(n) - a) / s) + _phi((-d * math.sqrt(n) - a) / s)


def _binom_pmf(n: int, p: float) -> np.ndarray:
    lp = np.zeros(n + 1)
    c = math.log(p / (1 - p))
    for x in range(1, n + 1):
        lp[x] = lp[x - 1] + math.log((n - x + 1) / x) + c
    lp += n * math.log1p(-p)
    return np.exp(lp)


def guete_exakt(p1: float, p2: float, n: int, z_alpha: float = 3.0) -> float:
    """Güte des Tests |z| > z_alpha für zwei unabhängige Binomialzahlen mit je n Läufen (gepoolte Varianz), durch Aufzählung aller Paare (x1, x2): n^2 Zellen."""
    if not 0 < p1 < 1 or not 0 < p2 < 1:
        raise ValueError("Beide Wahrscheinlichkeiten müssen echt zwischen 0 und 1 liegen")
    f1, f2 = _binom_pmf(n, p1), _binom_pmf(n, p2)
    x = np.arange(n + 1) / n
    gesamt = 0.0
    for lo in range(0, n + 1, 500):
        x1 = x[lo:lo + 500, None]
        pb = 0.5 * (x1 + x[None, :])
        with np.errstate(divide="ignore", invalid="ignore"):
            z = (x1 - x[None, :]) / np.sqrt(2 * pb * (1 - pb) / n)
        treffer = np.where(np.isfinite(z), np.abs(z) > z_alpha, False)
        gesamt += float((f1[lo:lo + 500, None] * f2[None, :] * treffer).sum())
    return gesamt
