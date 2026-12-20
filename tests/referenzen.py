"""Unabhängige Referenzen für die Orakel-Tests: andere Rechenwege als der Kern (Brüche, Aufzählung aller Graphen, Reed-Frost-Kette, Uhren-Simulation mit skalarem
Zufall, Chi-Quadrat nur aus der Standardbibliothek). Nichts davon importiert `abb_exakt`, `abb_sellke` oder `abb_block`; die Zufallsquelle ist die skalare Kopie `abb_rng`."""

import math
from fractions import Fraction

from abb_rng import SplitMix64 as _SplitMix64  # skalare Zufallsquelle, nicht der zählerbasierte Block des Kerns


class SplitMix64(_SplitMix64):
    """Dieselbe Folge gleichverteilter Zahlen; die Exponentialzahl mit math.log statt der langsamen, plattformfesten exact_log (die Tests brauchen Statistik, keine gleichen Bits)."""

    def expovariate(self, mean: float) -> float:
        return -mean * math.log(1.0 - self.random())


def exp_pfade(N: int, R0: Fraction, I0: int) -> list[Fraction]:
    """Verteilung der Endgröße des Markov-SIR (Dauer Exp(1)) durch Rekursion über alle Ereignisfolgen in Brüchen (nur kleines N)."""
    memo: dict = {}

    def f(S, I):
        if (S, I) in memo:
            return memo[(S, I)]
        if I == 0:
            res = {N - S: Fraction(1)}
        else:
            a = R0 * Fraction(S, N)
            p = a / (a + 1)
            res = {}
            if S > 0:
                for k, v in f(S - 1, I + 1).items():
                    res[k] = res.get(k, 0) + p * v
            for k, v in f(S, I - 1).items():
                res[k] = res.get(k, 0) + (1 - p) * v
        memo[(S, I)] = res
        return res

    d = f(N - I0, I0)
    return [d.get(m, Fraction(0)) for m in range(N + 1)]


def reed_frost(N: int, R0: float, I0: int) -> list[float]:
    """Reed-Frost-Kettenbinomial (feste Dauer 1): p = 1 - exp(-R0/N) je geordnetes Paar, I_{t+1} ~ Bin(S_t, 1 - (1-p)^I_t); Endgrößenverteilung."""
    p = 1.0 - math.exp(-R0 / N)
    cur = {(N - I0, I0): 1.0}
    final = [0.0] * (N + 1)
    while cur:
        nxt: dict = {}
        for (S, I), pr in cur.items():
            if I == 0:
                final[N - S] += pr
                continue
            pi = 1.0 - (1.0 - p) ** I
            for x in range(S + 1):
                w = pr * math.comb(S, x) * pi ** x * (1.0 - pi) ** (S - x)
                if w > 1e-300:
                    key = (S - x, x)
                    nxt[key] = nxt.get(key, 0.0) + w
        cur = nxt
    return final


def graph_aufzaehlung(N: int, R0: float) -> list[float]:
    """Alle gerichteten Graphen ohne Schleifen auf N Knoten, jede Kante unabhängig mit p = 1 - exp(-R0/N); Endgröße = Zahl der von Knoten 0 erreichbaren Knoten (I0 = 1)."""
    p = 1.0 - math.exp(-R0 / N)
    kanten = [(i, j) for i in range(N) for j in range(N) if i != j]
    m = len(kanten)
    final = [0.0] * (N + 1)
    for mask in range(1 << m):
        adj = [[] for _ in range(N)]
        e = 0
        for b in range(m):
            if (mask >> b) & 1:
                i, j = kanten[b]
                adj[i].append(j)
                e += 1
        seen = {0}
        stack = [0]
        while stack:
            u = stack.pop()
            for v in adj[u]:
                if v not in seen:
                    seen.add(v)
                    stack.append(v)
        final[len(seen)] += p ** e * (1 - p) ** (m - e)
    return final


def uhr_simulation(g: SplitMix64, N: int, R0: float, I0: int, dauer: str) -> int:
    """Eine Epidemie mit Uhren: jeder Infizierte hat eine Genesungszeit (Exp(1) oder fest 1), Ansteckungen mit Rate R0 S/N je Infizierten; Rückgabe Endgröße."""
    S = N - I0
    t = 0.0
    rec = [(g.expovariate(1.0) if dauer == "exp" else 1.0) for _ in range(I0)]
    while rec:
        nxt = min(rec)
        tinf = t + g.expovariate(1.0) / (R0 * S / N * len(rec)) if S > 0 else math.inf
        if tinf < nxt:
            t = tinf
            S -= 1
            rec.append(t + (g.expovariate(1.0) if dauer == "exp" else 1.0))
        else:
            t = nxt
            rec.remove(nxt)
    return N - S


def sellke_skalar(g: SplitMix64, N: int, R0: float, I0: int, dauer: str) -> int:
    """Eigene, skalare Umsetzung der Sellke-Konstruktion: geordnete Exp(1)-Schwellen der Nt = N - I0 Anfälligen (Rényi), Last des Infizierten fest 1 oder Exp(1)."""
    Nt = N - I0
    loads = [(g.expovariate(1.0) if dauer == "exp" else 1.0) for _ in range(N)]
    cum = sum(loads[:I0 - 1])
    q = 0.0
    for j in range(Nt):
        q += g.expovariate(1.0) / (Nt - j)
        cum += loads[I0 - 1 + j]
        if q > R0 / N * cum:
            return I0 + j
    return N


def chi2_sf(x: float, df: int) -> float:
    """Überlebensfunktion der Chi-Quadrat-Verteilung (regularisierte obere Gammafunktion Q(df/2, x/2); Reihe bzw. Kettenbruch), nur Standardbibliothek."""
    a, xx = df / 2.0, x / 2.0
    if xx <= 0:
        return 1.0
    pref = math.exp(-xx + a * math.log(xx) - math.lgamma(a))
    if xx < a + 1.0:
        term = 1.0 / a
        s, n = term, a
        for _ in range(2000):
            n += 1.0
            term *= xx / n
            s += term
            if abs(term) < abs(s) * 1e-17:
                break
        return 1.0 - pref * s
    b = xx + 1.0 - a
    c, d = 1.0 / 1e-300, 1.0 / b
    h = d
    for i in range(1, 2000):
        an = -i * (i - a)
        b += 2.0
        d = an * d + b
        d = d if abs(d) > 1e-300 else 1e-300
        c = b + an / c
        c = c if abs(c) > 1e-300 else 1e-300
        d = 1.0 / d
        delta = d * c
        h *= delta
        if abs(delta - 1.0) < 1e-16:
            break
    return pref * h


def chi2_gruppiert(z, exakt, I0: int, N: int, R: int, mind: float = 5.0):
    """Chi-Quadrat der Endgrößen z gegen die exakte Verteilung: Bins ab I0, benachbarte Endgrößen zusammengelegt, bis die Erwartung >= mind ist.
    Rückgabe (Statistik, Freiheitsgrade, p, Fehler). Fehler ist wahr, wenn die Statistik nicht endlich ist (nan, 0/0-Bin) oder p < 0,001: nan darf nie als „Fehler 0“ durchgehen."""
    zaehlung = [0] * (N + 1)
    for v in z:
        zaehlung[int(v)] += 1
    obs, ex, co, ce = [], [], 0.0, 0.0
    for m in range(I0, N + 1):
        co += zaehlung[m]
        ce += exakt[m] * R
        if ce >= mind:
            obs.append(co)
            ex.append(ce)
            co, ce = 0.0, 0.0
    if co or ce:
        if ex:
            obs[-1] += co
            ex[-1] += ce
        else:
            obs.append(co)
            ex.append(ce)
    stat = 0.0
    for o, e in zip(obs, ex):
        stat += (o - e) ** 2 / e if e > 0 else float("nan")
    df = len(obs) - 1
    pv = chi2_sf(stat, df) if (math.isfinite(stat) and df > 0) else float("nan")
    return stat, df, pv, (not math.isfinite(pv)) or pv < 0.001


def ruin(R0: Fraction, M: int) -> list[Fraction]:
    """Irrfahrt auf 0..M, Schritt +1 mit p = R0/(R0+1), -1 sonst: Wahrscheinlichkeit, 0 vor M zu erreichen; lineares System P_i = p P_{i+1} + (1-p) P_{i-1} in Brüchen (Gauß)."""
    p = R0 / (R0 + 1)
    n = M - 1
    A = [[Fraction(0)] * (n + 1) for _ in range(n)]
    for i in range(1, M):
        r = i - 1
        A[r][r] = Fraction(1)
        if i + 1 < M:
            A[r][i] = -p
        if i - 1 >= 1:
            A[r][i - 2] = -(1 - p)
        A[r][n] = (1 - p) if i == 1 else Fraction(0)
    for c in range(n):
        piv = next(r for r in range(c, n) if A[r][c] != 0)
        A[c], A[piv] = A[piv], A[c]
        inv = 1 / A[c][c]
        A[c] = [x * inv for x in A[c]]
        for r in range(n):
            if r != c and A[r][c] != 0:
                f = A[r][c]
                A[r] = [x - f * y for x, y in zip(A[r], A[c])]
    return [Fraction(1)] + [A[r][n] for r in range(n)] + [Fraction(0)]


def poisson_knuth(g: SplitMix64, lam: float) -> int:
    L = math.exp(-lam)
    k = 0
    p = 1.0
    while True:
        p *= g.random()
        if p <= L:
            return k
        k += 1


def verzweigung_direkt(g: SplitMix64, R0: float, dauer: str, R: int, cap: int = 30) -> float:
    """Verzweigungsprozess mit Nachkommenzahl Poisson(R0 nu D), nu ~ Exp(1) (k = 1), D ~ Exp(1) („exp“) oder 1 („fest“); Anteil ausgestorben (Population ab cap gilt als überlebt)."""
    aus = 0
    for _ in range(R):
        pop = 1
        while 0 < pop < cap:
            neu = 0
            for _ in range(pop):
                nu = g.expovariate(1.0)
                D = g.expovariate(1.0) if dauer == "exp" else 1.0
                neu += poisson_knuth(g, R0 * nu * D)
            pop = neu
        aus += pop == 0
    return aus / R


def binom_guete_brute(n: int, p1: float, p2: float, z_alpha: float = 3.0) -> float:
    """Güte des Zwei-Stichproben-z-Tests (gepoolte Varianz, |z| > z_alpha) durch doppelte Schleife über alle (x1, x2), Binomialgewichte mit math.comb."""
    tot = 0.0
    for x1 in range(n + 1):
        w1 = math.comb(n, x1) * p1 ** x1 * (1 - p1) ** (n - x1)
        for x2 in range(n + 1):
            pb = (x1 + x2) / (2 * n)
            if pb in (0.0, 1.0):
                continue
            z = (x1 / n - x2 / n) / math.sqrt(2 * pb * (1 - pb) / n)
            if abs(z) > z_alpha:
                tot += w1 * math.comb(n, x2) * p2 ** x2 * (1 - p2) ** (n - x2)
    return tot
