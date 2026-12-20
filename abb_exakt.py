"""Exakte Verteilung der Endgröße bei exponentieller Dauer (alle gleich ansteckend), reines Python, ohne Zufall.

Eingebettete Kette der Ereignisse (S Anfällige, I Infizierte): das nächste Ereignis ist eine Ansteckung mit der Wahrscheinlichkeit p = a / (a + 1), a = R0 S / N
(Rate R0 S I / N gegen Genesungsrate I), sonst eine Genesung. Die Kette endet bei I = 0 mit der Endgröße N - S.
Zeilenrekursion: Je Zahl S der Anfälligen wird der Strom nach I weitergegeben; je Zeile eine Rückwärts-Summe, O(N^2) Schritte (N = 1000: weniger als eine Sekunde)."""


def verteilung_exp(N: int, R0: float, I0: int) -> list[float]:
    """P(Endgröße = m) für m = 0 bis N (Liste der Länge N + 1; Endgrößen unter I0 haben die Wahrscheinlichkeit 0)."""
    if not 1 <= I0 <= N:
        raise ValueError(f"I0 = {I0} muss zwischen 1 und N = {N} liegen")
    if not R0 > 0:
        raise ValueError("R0 muss positiv sein")
    endgroesse = [0.0] * (N + 1)
    zufluss = [0.0] * (N + 2)
    zufluss[I0] = 1.0
    for S in range(N - I0, -1, -1):
        a = R0 * S / N
        p = a / (a + 1.0)
        c = 1.0 - p
        imax = N - S
        P = [0.0] * (imax + 2)       # P[i]: Wahrscheinlichkeit, mit i Infizierten bei S Anfälligen irgendwann i - 1, i - 2, ... zu erreichen (kumulierte Genesungen)
        acc = 0.0
        for i in range(imax, 0, -1):
            acc = zufluss[i] + c * acc
            P[i] = acc
        endgroesse[N - S] = c * P[1]
        neu = [0.0] * (N + 2)
        for i in range(1, imax + 1):
            neu[i + 1] = p * P[i]
        zufluss = neu
    return endgroesse


def anteil_unter(d, schwelle: int) -> float:
    """P(Endgröße < schwelle) aus einer Verteilung d: der Anteil „kein Ausbruch“ bei der Ausbruchsschwelle `schwelle`."""
    return float(sum(d[:max(0, schwelle)]))


def mittel_anteil(d, N: int) -> float:
    """Mittlere Endgröße als Anteil von N über alle Läufe."""
    return float(sum(m * x for m, x in enumerate(d)) / N)


def bedingt_mittel_anteil(d, N: int, schwelle: int):
    """Mittlere Endgröße als Anteil von N bedingt auf „Endgröße >= schwelle“; None, wenn kein Lauf die Schwelle erreicht."""
    gewicht = sum(d[schwelle:])
    if gewicht <= 0.0:
        return None
    return float(sum(m * x for m, x in enumerate(d) if m >= schwelle) / N / gewicht)


def gruppen(d, grenzen=(2, 11, 51, 201, 1001)) -> list[float]:
    """Wahrscheinlichkeiten in den Endgrößen-Gruppen [0, g1), [g1, g2), ..., [g_n, N]: Standard 1 | 2 bis 10 | 11 bis 50 | 51 bis 200 | 201 bis 1000 | über 1000 (die Gruppe unter 2 ist die Endgröße 1)."""
    ränder = [0, *grenzen, len(d)]
    return [float(sum(d[ränder[i]:ränder[i + 1]])) for i in range(len(ränder) - 1)]
