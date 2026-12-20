"""Kennzahlen, Experimente und Verdikte. Alle Verdikte sind reine Funktionen `verdict_*(...) -> (Art, Text)`: die App ruft `getattr(st, Art)(Text)`,
der Test prüft Schwellen und jede Zahl im Text an handgesetzten Werten."""

import math
from dataclasses import dataclass
from functools import lru_cache

import numpy as np

import abb_block as B
import abb_constants as C
import abb_exakt as X
import abb_sellke as S
import abb_tabellen as TAB
import abb_theorie as T

DAUER_TEXT = {"exp": "exponentiell", "fest": "fest"}
STROM = {("exp", False): 11, ("fest", False): 12, ("exp", True): 13, ("fest", True): 14}   # eine Zufallsfolge je (Dauer, Gamma): gleiche Läufe, gleiche Zahlen


@dataclass(frozen=True)
class Settings:
    n: int = C.DEFAULT_N
    r0: float = C.DEFAULT_R0
    i0: int = C.DEFAULT_I0
    dauer: str = C.DEFAULT_DAUER
    theta: float = C.DEFAULT_THETA          # Prozent von N
    laeufe: int = C.DEFAULT_LAEUFE
    k: float = C.DEFAULT_K
    ka: float = C.DEFAULT_KA
    kb: float = C.DEFAULT_KB
    n5: int = C.DEFAULT_N5
    seed: int = C.DEFAULT_SEED

    @property
    def anteil(self) -> float:
        return self.theta / 100.0

    @property
    def schwelle(self) -> int:
        return S.schwelle(self.n, self.anteil)


# ------------------------------------------------------------------ Formatierung (Dezimalkomma)
def de(x: float, nd: int = 1) -> str:
    return f"{x:.{nd}f}".replace(".", ",")


def pct(x: float, nd: int = 1) -> str:
    return de(100.0 * x, nd) + " %"


def agenten(n: int) -> str:
    return "1 Agent" if n == 1 else f"{n} Agenten"


def zahl(x: float) -> str:
    """R0, k, θ: so wenige Stellen wie nötig, Dezimalkomma."""
    return f"{x:g}".replace(".", ",") if math.isfinite(x) else "∞"


# ------------------------------------------------------------------ Rechenbudget
def max_laeufe(N: int, gamma: bool = False) -> int:
    """Höchste Läufezahl je Simulation: N mal Läufe höchstens BUDGET_AGENT_LAEUFE (bei Gamma-Ansteckungskraft durch GAMMA_FAKTOR geteilt)."""
    return max(1, C.BUDGET_AGENT_LAEUFE // (N * (C.GAMMA_FAKTOR if gamma else 1)))


def laeufe_effektiv(s: Settings, gamma: bool = False) -> int:
    return min(s.laeufe, max_laeufe(s.n, gamma))


# ------------------------------------------------------------------ gemeinsame Rechnungen (zwischengespeichert)
@lru_cache(maxsize=32)
def simuliere(seed: int, N: int, R0: float, I0: int, R: int, dauer: str, k):
    """Endgrößen von R Läufen (schreibgeschütztes Feld); k = None: alle gleich ansteckend. Gleiche Eingabe, gleiche Läufe."""
    z = S.endgroesse(B.zell_seed(seed, STROM[(dauer, k is not None)]), N, R0, I0, R, dauer, k)
    z.flags.writeable = False
    return z


@lru_cache(maxsize=8)
def exakt_exp(N: int, R0: float, I0: int) -> tuple:
    """Exakte Verteilung bei exponentieller Dauer (Zeilenrekursion in reinem Python; live nur bis EXAKT_LIVE_MAX)."""
    if N > C.EXAKT_LIVE_MAX:
        raise ValueError(f"exakt live nur bis N = {C.EXAKT_LIVE_MAX}")
    return tuple(X.verteilung_exp(N, R0, I0))


def exakte_verteilung(s: Settings):
    """(Verteilung, Quelle) der Endgröße für die Einstellung, wenn sie exakt vorliegt, sonst (None, None):
    exponentielle Dauer bis N = 1000 live, feste Dauer nur eingefroren (N = 1000 und die fünf Zellen von FEST_ZELLEN)."""
    if s.dauer == "exp" and s.n <= C.EXAKT_LIVE_MAX:
        return list(exakt_exp(s.n, s.r0, s.i0)), "Zeilenrekursion (live)"
    if s.dauer == "fest" and s.n == C.N_FEST_EINGEFROREN:
        zelle = TAB.zelle_fest_n1000(s.r0, s.i0)
        if zelle is not None:
            return zelle["verteilung"], "Dreieckssystem (eingefroren)"
    return None, None


def gruppen_anteile(z, N: int) -> list[float]:
    """Anteile der Läufe je Endgrößen-Gruppe (1 | 2 bis 10 | 11 bis 50 | 51 bis 200 | 201 bis 1000 | über 1000)."""
    ränder = [0, *C.GRUPPEN_GRENZEN, N + 1]
    z = np.asarray(z)
    return [float(np.mean((z >= ränder[i]) & (z < ränder[i + 1]))) for i in range(len(ränder) - 1)]


def gruppen_namen() -> list[str]:
    g = C.GRUPPEN_GRENZEN
    return ["1", f"{g[0]} bis {g[1] - 1}", f"{g[1]} bis {g[2] - 1}", f"{g[2]} bis {g[3] - 1}", f"{g[3]} bis {g[4] - 1}", f"über {g[4] - 1}"]


# ------------------------------------------------------------------ Experiment 1: Bleibt der Ausbruch aus?
def zerlegung(z0: float, mittel_alle: float, bedingt, qi: float) -> dict:
    """Zerlegung des Mittels: Gleichung z0, Mittel über alle Läufe, Mittel bedingt auf Ausbruch, Vorhersage (1 - q^I0) z0 und Fehler der Gleichung z0 - Mittel (Theorie: q^I0 z0)."""
    return {"gleichung": z0, "mittel_alle": mittel_alle, "bedingt": bedingt, "vorhersage": (1.0 - qi) * z0, "fehler": z0 - mittel_alle, "q_i0_z": qi * z0,
            "fehler_bedingt": None if bedingt is None else bedingt - z0}


def zerlegung_aus_verteilung(d, N: int, R0: float, I0: int, thr: int, qi: float) -> dict:
    return zerlegung(T.gleichung_z(R0, I0 / N), X.mittel_anteil(d, N), X.bedingt_mittel_anteil(d, N, thr), qi)


def ausbruch(s: Settings) -> dict:
    """Experiment 1: Anteil ohne Ausbruch in der Simulation gegen Grenzwert und exakt, Verteilung der Endgröße, Zerlegung des Mittels."""
    N, R0, I0 = s.n, s.r0, s.i0
    thr = s.schwelle
    R = laeufe_effektiv(s)
    z = simuliere(s.seed, N, R0, I0, R, s.dauer, None)
    p = float(np.mean(z < thr))
    d, quelle = exakte_verteilung(s)
    qi = T.q_grenzwert(R0, I0, s.dauer)
    z0 = T.gleichung_z(R0, I0 / N)
    aus = z >= thr
    mittel_sim = float(z.mean() / N)
    bedingt_sim = float(z[aus].mean() / N) if aus.any() else None
    res = {
        "N": N, "R0": R0, "I0": I0, "dauer": s.dauer, "theta": s.theta, "schwelle": thr, "R": R, "R_angefragt": s.laeufe,
        "p": p, "se": math.sqrt(p * (1 - p) / R), "grenzwert": qi, "gleichung": z0,
        "exakt": None if d is None else X.anteil_unter(d, thr), "exakt_quelle": quelle,
        "gruppen_sim": gruppen_anteile(z, N), "gruppen_exakt": None if d is None else X.gruppen(d, C.GRUPPEN_GRENZEN),
        "zerlegung_sim": zerlegung(z0, mittel_sim, bedingt_sim, qi),
        "zerlegung_exakt": None if d is None else zerlegung_aus_verteilung(d, N, R0, I0, thr, qi),
        "zerlegung_n10000": None,
    }
    if s.dauer == "exp":
        zelle = TAB.zelle_exp_n10000(R0, I0)
        if zelle is not None:
            res["zerlegung_n10000"] = zerlegung(zelle["z_gleichung"], zelle["mittel_alle"], zelle["bedingt_theta10"], zelle["grenzwert"]) | {"theta": 10.0}
    return res


def verdict_ausbruch(d: dict) -> tuple[str, str]:
    """Verdikt Experiment 1: nennt Einstellung, Anteil ohne Ausbruch mit Standardfehler, Grenzwert und exakten Wert und sagt, ob die Läufezahl den Unterschied auflöst."""
    kopf = (f"R0 = {zahl(d['R0'])}, I0 = {d['I0']}, N = {d['N']}, Dauer {DAUER_TEXT[d['dauer']]}, Ausbruch ab {agenten(d['schwelle'])} ({zahl(d['theta'])} % von N)")
    if d["schwelle"] <= d["I0"]:
        return "warning", (f"{kopf}: Die Schwelle liegt nicht über den {d['I0']} Anfangsinfizierten, also zählt jeder Lauf als Ausbruch (kein Ausbruch: {pct(d['p'])}). "
                           "Eine höhere Schwelle oder ein größeres N wählen.")
    laeufe = f"{d['R']} Läufen" if d["R"] == d["R_angefragt"] else f"{d['R']} Läufen (angefragt {d['R_angefragt']}; das Rechenbudget N × Läufe ≤ 3·10⁶ begrenzt)"
    text = f"{kopf}: kein Ausbruch in {pct(d['p'])} (± {pct(d['se'])} Standardfehler) von {laeufe}; Grenzwert N → ∞ {pct(d['grenzwert'])}"
    if d["exakt"] is None:
        text += ", exakter Wert für diese Einstellung nicht berechnet."
        art = "info"
    else:
        text += f", exakt {pct(d['exakt'])} ({d['exakt_quelle']})."
        abstand = d["exakt"] - d["grenzwert"]
        zz = abs(abstand) / d["se"] if d["se"] > 0 else math.inf
        if zz < 2.0:
            text += (f" Der exakte Wert liegt {de(abs(100 * abstand), 1)} Prozentpunkte {'über' if abstand > 0 else 'unter'} dem Grenzwert; "
                     f"die Simulation löst den Unterschied bei dieser Läufezahl nicht auf (Unterschied durch Standardfehler: {de(zz, 1)}).")
        else:
            text += (f" Der exakte Wert liegt {de(abs(100 * abstand), 1)} Prozentpunkte {'über' if abstand > 0 else 'unter'} dem Grenzwert, "
                     f"bei dieser Läufezahl zu erkennen (Unterschied durch Standardfehler: {de(zz, 1)}): der Grenzwert gilt für N groß gegen I0.")
        art = "info"
    if d["R0"] > 1.0:
        text += f" Die Gleichung dagegen sagt für jede Läufezahl Ausbruch mit Endgröße {pct(d['gleichung'])} von N."
    else:
        text += f" Bei R0 ≤ 1 sagt auch die Gleichung keinen Ausbruch voraus (Endgröße {pct(d['gleichung'], 2)} von N)."
    return art, text


# ------------------------------------------------------------------ Experiment 2: Die Dauer entscheidet
def dauer_vergleich(s: Settings) -> dict:
    """Experiment 2: beide Dauern nebeneinander (gleiche Einstellung), Anteil ohne Ausbruch, Grenzwerte, Endgröße im Ausbruch gegen die Gleichung."""
    N, R0, I0 = s.n, s.r0, s.i0
    thr = s.schwelle
    R = laeufe_effektiv(s)
    z0 = T.gleichung_z(R0, I0 / N)
    spalten = {}
    for dauer in C.DAUER_OPTIONEN:
        z = simuliere(s.seed, N, R0, I0, R, dauer, None)
        p = float(np.mean(z < thr))
        aus = z >= thr
        spalten[dauer] = {"p": p, "se": math.sqrt(p * (1 - p) / R), "grenzwert": T.q_grenzwert(R0, I0, dauer),
                          "n_ausbruch": int(aus.sum()), "endgroesse_im_ausbruch": float(z[aus].mean() / N) if aus.any() else None}
    return {"N": N, "R0": R0, "I0": I0, "theta": s.theta, "schwelle": thr, "R": R, "gleichung": z0, "exp": spalten["exp"], "fest": spalten["fest"]}


def verdict_dauer(d: dict) -> tuple[str, str]:
    """Verdikt Experiment 2: beide Anteile mit Standardfehler und Grenzwerten, ob sie sich trennen lassen, und die Endgröße im Ausbruch."""
    a, b = d["exp"], d["fest"]
    kopf = f"R0 = {zahl(d['R0'])}, I0 = {d['I0']}, N = {d['N']}, Ausbruch ab {agenten(d['schwelle'])} ({zahl(d['theta'])} % von N), {d['R']} Läufe je Dauer"
    if d["schwelle"] <= d["I0"]:
        return "warning", f"{kopf}: Die Schwelle liegt nicht über den {d['I0']} Anfangsinfizierten, also zählt jeder Lauf als Ausbruch; eine höhere Schwelle wählen."
    text = (f"{kopf}: kein Ausbruch bei exponentieller Dauer in {pct(a['p'])} (± {pct(a['se'])}), bei fester Dauer in {pct(b['p'])} (± {pct(b['se'])}); "
            f"Grenzwerte N → ∞ {pct(a['grenzwert'])} und {pct(b['grenzwert'])}.")
    se = math.hypot(a["se"], b["se"])
    zz = abs(a["p"] - b["p"]) / se if se > 0 else (math.inf if a["p"] != b["p"] else 0.0)
    if abs(a["grenzwert"] - b["grenzwert"]) < 0.01:
        text += " Die beiden Grenzwerte sind hier fast gleich (R0 ≤ 1 oder knapp darüber)."
    elif zz >= 3.0:
        text += f" Die beiden Dauern sind in dieser Simulation klar zu trennen (Unterschied durch Standardfehler: {de(zz, 1)}): die Faustregel (1/R0)^I0 gilt nur für die exponentielle Dauer."
    else:
        text += f" Bei dieser Läufezahl sind die beiden Dauern nicht klar zu trennen (Unterschied durch Standardfehler: {de(zz, 1)})."
    ea, eb = a["endgroesse_im_ausbruch"], b["endgroesse_im_ausbruch"]
    if ea is None or eb is None:
        text += " Für die Endgröße im Ausbruch fehlen Ausbrüche in mindestens einer Spalte."
    else:
        text += f" Die Endgröße im Ausbruch ist bei exponentieller Dauer {pct(ea)}, bei fester Dauer {pct(eb)} von N (Gleichung {pct(d['gleichung'])}): "
        g = d["gleichung"]
        rel_a, rel_b = (abs(ea - g) / g, abs(eb - g) / g) if g > 0 else (math.inf, math.inf)
        if max(rel_a, rel_b) < 0.02:
            text += "die Gleichung kennt die Dauer nicht und liegt hier bei beiden um weniger als 2 % ihres Wertes daneben."
        elif math.isfinite(rel_a) and math.isfinite(rel_b):
            text += f"die Gleichung kennt die Dauer nicht; hier liegt sie bei exponentieller Dauer um {pct(rel_a, 1)}, bei fester Dauer um {pct(rel_b, 1)} ihres Wertes daneben."
        else:
            text += "die Gleichung kennt die Dauer nicht und ist hier kein Maßstab (ihr Wert ist null)."
    return "info", text


# ------------------------------------------------------------------ Experiment 3: Ungleiche Einzelne
def ungleich(s: Settings) -> dict:
    """Experiment 3: Theorie für beide Dauern (gemischt-geometrisch, negativ binomial) und Simulation mit Gamma-Ansteckungskraft (Form k, Mittel 1)."""
    N, R0, I0 = s.n, s.r0, s.i0
    k = None if math.isinf(s.k) else s.k
    thr = s.schwelle
    R = laeufe_effektiv(s, gamma=k is not None)
    z = simuliere(s.seed, N, R0, I0, R, s.dauer, k)
    p = float(np.mean(z < thr))
    aus = z >= thr
    z0 = T.gleichung_z(R0, I0 / N)
    return {
        "N": N, "R0": R0, "I0": I0, "k": s.k, "dauer": s.dauer, "theta": s.theta, "schwelle": thr, "R": R, "R_angefragt": s.laeufe,
        "theorie_exp": T.q_gemischt(R0, k, "exp", I0), "theorie_fest": T.q_gemischt(R0, k, "fest", I0),
        "alle_gleich_exp": T.q_exp(R0, I0), "alle_gleich_fest": T.q_fest(R0, I0),
        "p": p, "se": math.sqrt(p * (1 - p) / R), "gleichung": z0,
        "n_ausbruch": int(aus.sum()), "fehler_im_ausbruch": float(z[aus].mean() / N - z0) if aus.any() else None,
    }


def verdict_ungleich(d: dict) -> tuple[str, str]:
    """Verdikt Experiment 3: beide Theorien (gemischt-geometrisch bei exponentieller, negativ binomial bei fester Dauer), Simulation mit der Theorie ihrer Dauer verglichen."""
    k_text = "k = ∞ (alle gleich ansteckend)" if math.isinf(d["k"]) else f"k = {zahl(d['k'])}"
    kopf = f"R0 = {zahl(d['R0'])}, I0 = {d['I0']}, {k_text}"
    if d["R0"] <= 1.0:
        return "info", f"{kopf}: Bei R0 ≤ 1 sterben beide Modelle aus (Grenzwert 100 %); es gibt keinen Unterschied zwischen den Dauern zu zeigen."
    text = (f"{kopf}: Theorie N → ∞: exponentielle Dauer {pct(d['theorie_exp'])} (gemischt-geometrisch), feste Dauer {pct(d['theorie_fest'])} (negativ binomial); "
            f"alle gleich: {pct(d['alle_gleich_exp'])} und {pct(d['alle_gleich_fest'])}.")
    if d["schwelle"] <= d["I0"]:
        return "warning", text + f" Die Ausbruchsschwelle ({agenten(d['schwelle'])}) liegt nicht über den Anfangsinfizierten: jeder Lauf zählt als Ausbruch."
    theorie = d["theorie_exp"] if d["dauer"] == "exp" else d["theorie_fest"]
    text += (f" Simulation (N = {d['N']}, Dauer {DAUER_TEXT[d['dauer']]}, {d['R']} Läufe, Ausbruch ab {agenten(d['schwelle'])}): kein Ausbruch in {pct(d['p'])} (± {pct(d['se'])}), "
             f"Theorie dieser Dauer {pct(theorie)}.")
    zz = abs(d["p"] - theorie) / d["se"] if d["se"] > 0 else math.inf
    if d["dauer"] == "exp" and d["theorie_exp"] - d["theorie_fest"] > 0.05:
        text += " Die negativ binomiale Zahl gilt nur für die feste Dauer: bei exponentieller Dauer wäre sie falsch."
    if zz > 3.0:
        text += f" Der Unterschied zur Theorie beträgt {de(zz, 1)} Standardfehler: bei diesem N und I0 kann der Grenzwert merklich danebenliegen."
    if d["fehler_im_ausbruch"] is not None:
        text += f" Endgröße im Ausbruch minus Gleichung: {de(d['fehler_im_ausbruch'], 4)} (N = {d['N']}, {d['n_ausbruch']} Ausbrüche)."
    return "info", text


# ------------------------------------------------------------------ Experiment 4: Was heißt „kein Ausbruch“?
def definition(s: Settings) -> dict:
    """Experiment 4: der Anteil ohne Ausbruch für alle θ des Gitters (und absolute Schwellen), exakt: live (exponentielle Dauer, N bis 1000 oder feste Dauer bei N = 1000),
    dazu die eingefrorene Tabelle für N = 10 000 (exponentielle Dauer)."""
    N, R0, I0 = s.n, s.r0, s.i0
    d, quelle = exakte_verteilung(s)
    z0 = T.gleichung_z(R0, I0 / N)
    grenz = T.q_grenzwert(R0, I0, s.dauer)
    zeilen = []
    zelle = TAB.zelle_exp_n10000(R0, I0) if s.dauer == "exp" else None
    for t in C.THETA_GITTER:
        thr = S.schwelle(N, t / 100.0)
        zeilen.append({"theta": t, "schwelle": thr,
                       "live": None if d is None else X.anteil_unter(d, thr),
                       "n10000": None if zelle is None else zelle["kein"][TAB.theta_key(t)]})
    absolut = [{"c": c, "live": None if d is None else X.anteil_unter(d, min(c, N + 1))} for c in C.ABSOLUT_GITTER]
    z0_10000 = None if zelle is None else zelle["z_gleichung"]
    return {"N": N, "R0": R0, "I0": I0, "dauer": s.dauer, "grenzwert": grenz, "gleichung": z0, "gleichung_n10000": z0_10000, "quelle": quelle,
            "zeilen": zeilen, "absolut": absolut, "n10000_vorhanden": zelle is not None, "theta_gewaehlt": s.theta,
            "absolut_n10000": None if zelle is None else [{"c": c, "n10000": zelle["kein_absolut"][str(c)]} for c in C.ABSOLUT_GITTER]}


def _spanne(zeilen, feld) -> float | None:
    werte = [z[feld] for z in zeilen if z[feld] is not None]
    return max(werte) - min(werte) if werte else None


def verdict_definition(d: dict) -> tuple[str, str]:
    """Verdikt Experiment 4: wie stark der Anteil ohne Ausbruch von der Schwelle θ abhängt (Spanne über das Gitter), und ab welchem θ die Schwelle über der Endgröße der Gleichung liegt."""
    kopf = f"R0 = {zahl(d['R0'])}, I0 = {d['I0']}, Dauer {DAUER_TEXT[d['dauer']]}"
    zeilen = d["zeilen"]
    live, alt = _spanne(zeilen, "live"), _spanne(zeilen, "n10000")
    if live is None and alt is None:
        return "info", (f"{kopf}: Für diese Einstellung gibt es hier keine exakte Verteilung (live nur exponentielle Dauer bis N = {C.EXAKT_LIVE_MAX}, "
                        f"feste Dauer nur bei N = {C.N_FEST_EINGEFROREN} und R0 aus {{1,5; 2; 3}} mit I0 = 1 oder {{1,5; 2}} mit I0 = 5; eingefroren N = {C.N_EINGEFROREN} nur für R0 in {{1,1; 1,2; 1,5; 2; 3; 5}} und I0 in {{1; 5}}).")
    teile = []
    if live is not None:
        lo, hi = zeilen[0]["live"], zeilen[-1]["live"]
        teile.append(f"N = {d['N']}: {pct(lo)} bei θ = {zahl(zeilen[0]['theta'])} % bis {pct(hi)} bei θ = {zahl(zeilen[-1]['theta'])} % (Spanne über das Gitter {de(live, 3)})")
    if alt is not None:
        lo, hi = zeilen[0]["n10000"], zeilen[-1]["n10000"]
        teile.append(f"N = {C.N_EINGEFROREN}: {pct(lo)} bis {pct(hi)} (Spanne {de(alt, 3)})")
    text = f"{kopf}: Anteil ohne Ausbruch " + "; ".join(teile) + f"; Grenzwert N → ∞ {pct(d['grenzwert'])}."
    z_ref = d["gleichung_n10000"] if (live is None and d["gleichung_n10000"] is not None) else d["gleichung"]
    darueber = [z["theta"] for z in zeilen if z["theta"] / 100.0 > z_ref]
    if d["R0"] > 1.0 and darueber:
        text += (f" Ab θ = {zahl(darueber[0])} % liegt die Schwelle über der Endgröße der Gleichung ({de(z_ref, 3)} von N): "
                 "ein Ausbruch, der so groß wie die Gleichung sagt, würde dort nicht mehr als Ausbruch gezählt.")
    text += " Die Ausbruchsschwelle ist eine Festlegung des Betrachters, nicht des Modells: die Tabelle zeigt, wie viel von ihr abhängt."
    return "info", text


# ------------------------------------------------------------------ Experiment 5: Wie viele Läufe?
def laeufe_zahl(s: Settings) -> dict:
    """Experiment 5: Wie viele Läufe je Spalte trennen zwei Formen k (N → ∞, exponentielle Dauer)? Erwartetes z, Güte (Normalnäherung live, exakt live bis 2000 Läufe oder eingefroren)."""
    R0, I0, n = s.r0, s.i0, s.n5
    ka = None if math.isinf(s.ka) else s.ka
    kb = None if math.isinf(s.kb) else s.kb
    pa, pb = T.q_gemischt(R0, ka, "exp", I0), T.q_gemischt(R0, kb, "exp", I0)
    res = {"R0": R0, "I0": I0, "ka": s.ka, "kb": s.kb, "n": n, "p_a": pa, "p_b": pb, "unterschied": abs(pa - pb)}
    brauchbar = 0.0 < pa < 1.0 and 0.0 < pb < 1.0
    res["brauchbar"] = brauchbar
    if brauchbar and pa != pb:
        res["erwartetes_z"] = T.erwartetes_z(pa, pb, n)
        res["laeufe_fuer_gueter_0_8"] = T.laeufe_gueter(pa, pb, 0.8)
        res["guete_normal"] = T.guete_normal(pa, pb, n)
        res["guete_exakt"], res["guete_quelle"] = None, None
        zelle = TAB.zelle_guete(R0, I0) if (s.ka, s.kb) == (5.0, math.inf) else None
        if zelle is not None and str(n) in zelle["guete_exakt"]:
            res["guete_exakt"], res["guete_quelle"] = zelle["guete_exakt"][str(n)], "eingefroren"
        elif n <= 2000:
            res["guete_exakt"], res["guete_quelle"] = T.guete_exakt(pa, pb, n), "live"
    return res


def block_z_passend(s: Settings):
    """Eingefrorene Block-z-Werte, wenn die Einstellung die der Messreihe ist (R0 = 1,5, I0 = 1, k = 5 gegen ∞), sonst None."""
    b = TAB.block_z()
    if (s.r0, s.i0, s.ka, s.kb) == (b["R0"], b["I0"], 5.0, math.inf):
        return b
    return None


def verdict_laeufe(d: dict) -> tuple[str, str]:
    """Verdikt Experiment 5: erwartetes z und Güte bei n Läufen je Spalte, Läufe für Güte 0,8 und der Hinweis, dass die Theorie sofort trennt."""
    ka = "∞" if math.isinf(d["ka"]) else zahl(d["ka"])
    kb = "∞" if math.isinf(d["kb"]) else zahl(d["kb"])
    kopf = f"k = {ka} gegen {kb} (R0 = {zahl(d['R0'])}, I0 = {d['I0']}, N → ∞, exponentielle Dauer)"
    if not d["brauchbar"]:
        return "info", f"{kopf}: Mindestens ein Grenzwert ist 0 oder 1 ({pct(d['p_a'], 2)} und {pct(d['p_b'], 2)}): kein Zufall in der Spalte, also gibt es keine Läufezahl zu bestimmen."
    if d["unterschied"] == 0.0:
        return "info", f"{kopf}: Beide Formen geben denselben Grenzwert ({pct(d['p_a'])}); keine Läufezahl trennt sie."
    guete = d["guete_exakt"] if d["guete_exakt"] is not None else d["guete_normal"]
    art = "exakt" if d["guete_exakt"] is not None else "Normalnäherung"
    text = (f"{kopf}: Die Theorie trennt sofort ({pct(d['p_a'], 2)} gegen {pct(d['p_b'], 2)}, Unterschied {de(100 * d['unterschied'], 2)} Prozentpunkte). "
            f"Mit {d['n']} Läufen je Spalte ist das erwartete z {de(d['erwartetes_z'], 1)} und die Güte (|z| > 3) {de(guete, 2)} ({art}); "
            f"Güte 0,8 braucht etwa {round(d['laeufe_fuer_gueter_0_8'])} Läufe je Spalte (Normalnäherung).")
    return "info", text
