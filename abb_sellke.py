"""Simulation der Endgröße nach Sellke (1983): ein Lauf braucht N + N Zufallszahlen, keine Ereignisliste.

Modell (gut durchmischt): N Agenten, Anfang I0 Infizierte; jeder Infizierte steckt jeden Anfälligen mit der Rate R0/N an, solange er ansteckend ist. Die Dauer der
Ansteckung ist Exp(1) („exp“) oder fest 1 („fest“); wahlweise ist die Ansteckungskraft eines Agenten gamma-verteilt (Mittel 1, Form k, **kleines k = ungleich**).

Sellke-Konstruktion: Jeder Anfällige trägt eine Exp(1)-Schwelle; er wird angesteckt, sobald die gesamte bisherige Ansteckungslast mal R0/N seine Schwelle übersteigt.
Geordnet sind die Schwellen Q_(i) = Summe E_l / (Nt - l + 1) (Rényi), Nt = N - I0 Anfällige; die Last des j-ten Infizierten ist L_j = Kraft mal Dauer.
Die Endgröße ist das kleinste m >= I0 mit Q_(m - I0 + 1) > (R0 / N) mal (L_1 + ... + L_m), sonst N. Das Ergebnis ist die Zahl aller je Infizierten einschließlich I0."""

import math

import numpy as np

import abb_block as B

DAUERN = ("exp", "fest")
BLOCK_ELEMENTE = 8192      # Elemente je Rechenblock: klein genug für den Zwischenspeicher des Prozessors (vier- bis fünfmal schneller als ein großer Block)


def endgroesse(seed: int, N: int, R0: float, I0: int, laeufe: int, dauer: str = "exp", k=None, lauf_start: int = 0):
    """Endgrößen (Zahl der je Infizierten, einschließlich I0) von `laeufe` Läufen als int64-Feld.

    `dauer`: "exp" oder "fest"; `k`: None (alle gleich ansteckend) oder die Form der Gamma-Verteilung der Ansteckungskraft (Mittel 1).
    Lauf r bekommt den Zählerbereich ab (lauf_start + r) mal STRIDE; dieselben Läufe ergeben dieselben Zahlen, in welchem Block auch immer gerechnet wird."""
    if dauer not in DAUERN:
        raise ValueError(f"Dauer {dauer!r} unbekannt")
    if not 1 <= I0 <= N:
        raise ValueError(f"I0 = {I0} muss zwischen 1 und N = {N} liegen")
    if not R0 > 0:
        raise ValueError("R0 muss positiv sein")
    if k is not None and not k > 0:
        raise ValueError("k muss positiv sein")
    z = np.empty(laeufe, dtype=np.int64)
    Nt = N - I0
    if Nt == 0:
        z[:] = N
        return z
    zeilen = max(1, BLOCK_ELEMENTE // N)
    gewicht = 1.0 / np.arange(Nt, 0, -1, dtype=np.float64)
    j_n = np.arange(N, dtype=np.uint64)[None, :] + np.uint64(1)
    j_t = np.arange(Nt, dtype=np.uint64)[None, :] + np.uint64(1)
    feste_last = (R0 / N) * np.arange(I0, I0 + Nt, dtype=np.float64)       # Last bei fester Dauer ohne Kraft: L_j = 1, also m mal 1
    for start in range(0, laeufe, zeilen):
        r = np.arange(start, min(laeufe, start + zeilen), dtype=np.uint64) + np.uint64(lauf_start)
        basis = r[:, None] * np.uint64(B.STRIDE)
        Q = np.cumsum(B.exp1(seed, basis + j_t) * gewicht, axis=1)
        if dauer == "exp":
            D = B.exp1(seed, basis + np.uint64(B.REG) + j_n)
        else:
            D = None
        if k is None:
            L = D
        else:
            kraft = B.gamma_mittel1(seed, basis + j_n, k)
            L = kraft if D is None else kraft * D
        if L is None:
            lam = feste_last[None, :]
        else:
            lam = (R0 / N) * np.cumsum(L, axis=1)[:, I0 - 1:I0 - 1 + Nt]
        bruch = Q > lam
        hat = bruch.any(axis=1)
        z[start:start + len(r)] = np.where(hat, I0 + np.argmax(bruch, axis=1), N)
    return z


def kein_ausbruch(z, N: int, theta: float):
    """Anteil der Läufe mit Endgröße unter der Ausbruchsschwelle ceil(theta * N): das Komplement von „Endgröße >= theta N“ (alle Läufe zählen mit)."""
    return float(np.mean(np.asarray(z) < schwelle(N, theta)))


def schwelle(N: int, theta: float) -> int:
    """Kleinste Endgröße, die als Ausbruch zählt: ceil(theta * N) (ein Rundungsrest nach unten wird abgefangen), mindestens 1."""
    return max(1, int(math.ceil(theta * N - 1e-9)))
