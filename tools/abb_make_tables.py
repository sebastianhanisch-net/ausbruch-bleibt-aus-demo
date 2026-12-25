"""Erzeuger der eingefrorenen Tabellen `abb_tabellen.json` (was die App live nicht rechnen darf, weil es länger als wenige Sekunden dauert).

    python tools/abb_make_tables.py --erzeugen [teil ...]   rechnet die genannten Teile (ohne Angabe alle) und schreibt abb_tabellen.json
    python tools/abb_make_tables.py --check                 rechnet den billigen Teil (exp_n10000) neu und vergleicht, dazu Aufbau und Summen; etwa eine Viertelminute
    python tools/abb_make_tables.py --check --voll          rechnet alle Teile neu und vergleicht (dauert etwa zwanzig Minuten)

Teile:
  exp_n10000    exakte Verteilung der Endgröße, exponentielle Dauer, N = 10 000 (Zeilenrekursion mit scipy.signal.lfilter): R0 in {1,1; 1,2; 1,5; 2; 3; 5}, I0 in {1, 5}
  fest_n1000    exakte Verteilung bei fester Dauer, N = 1000, fünf Zellen (Dreieckssystem aus der Laplace-Transformierten der Dauer, Britton/Pardoux Satz 3.1.2 mit Verweis auf Ball 1986, mit 900 Dezimalstellen)
  guete         exakte Binomialgüte für k = 5 gegen k = unendlich (Grenzwerte N gegen unendlich), fünf (R0, I0)-Zellen, Läufe je Spalte nach N5_OPTIONEN
  endgroesse_k  Simulation: Endgröße im Ausbruch gegen die Gleichung je Form k (N = 1000 und N = 10 000)
  block_z       Simulation: z-Werte in Blöcken von n Läufen je Spalte, k = 5 gegen k = unendlich, N = 10 000, R0 = 1,5, I0 = 1

scipy braucht nur dieser Erzeuger (requirements-dev.txt), nicht die App. Die Simulationen sind zählerbasiert und daher auf jeder Plattform reproduzierbar."""

import argparse
import json
import math
import sys
import time
from decimal import Decimal, getcontext
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import abb_block as B  # noqa: E402
import abb_constants as C  # noqa: E402
import abb_exakt as X  # noqa: E402
import abb_sellke as S  # noqa: E402
import abb_theorie as T  # noqa: E402

JSON_PFAD = ROOT / "abb_tabellen.json"
TEILE = ("exp_n10000", "fest_n1000", "guete", "endgroesse_k", "block_z")
SCHNELL = ("exp_n10000",)
TOL = 1e-9


def schluessel(R0, I0) -> str:
    return f"R0={R0:g},I0={I0}"


# ------------------------------------------------------------------ Kennzahlen aus einer Verteilung
def zellen_kennzahlen(d, N: int, R0: float, I0: int, dauer: str, mit_verteilung: bool = False) -> dict:
    """Kennzahlen einer exakten Endgrößenverteilung d (Liste der Länge N + 1): Anteil unter den Schwellen des Gitters, Mittel, bedingtes Mittel, Gruppen, Gleichung, Grenzwert."""
    kein = {f"{t:g}": X.anteil_unter(d, S.schwelle(N, t / 100.0)) for t in C.THETA_GITTER}
    thr = S.schwelle(N, C.DEFAULT_THETA / 100.0)
    bed = X.bedingt_mittel_anteil(d, N, thr)
    kein_abs = {str(c): X.anteil_unter(d, c) for c in C.ABSOLUT_GITTER}
    erg = {
        "summe": float(sum(d)),
        "z_gleichung": T.gleichung_z(R0, I0 / N),
        "grenzwert": T.q_exp(R0, I0) if dauer == "exp" else T.q_fest(R0, I0),
        "kein": kein,
        "kein_absolut": kein_abs,
        "mittel_alle": X.mittel_anteil(d, N),
        "bedingt_theta10": bed,
        "gruppen": X.gruppen(d, C.GRUPPEN_GRENZEN),
    }
    if mit_verteilung:
        erg["verteilung"] = [float(x) for x in d]
    return erg


# ------------------------------------------------------------------ exp_n10000
def verteilung_exp_scipy(N: int, R0: float, I0: int) -> np.ndarray:
    """Dieselbe Zeilenrekursion wie abb_exakt.verteilung_exp, die Rückwärtssumme mit scipy.signal.lfilter (nur für N = 10 000, wo reines Python zu langsam wäre)."""
    from scipy.signal import lfilter

    endgroesse = np.zeros(N + 1)
    zufluss = np.zeros(N + 2)
    zufluss[I0] = 1.0
    for S_ in range(N - I0, -1, -1):
        a = R0 * S_ / N
        p = a / (a + 1.0)
        c = 1.0 - p
        imax = N - S_
        x = zufluss[1:imax + 1][::-1]
        P = lfilter([1.0], [1.0, -c], x)[::-1]
        endgroesse[N - S_] = c * P[0]
        neu = np.zeros(N + 2)
        neu[2:imax + 2] = p * P
        zufluss = neu
    return endgroesse


def teil_exp_n10000() -> dict:
    N = C.N_EINGEFROREN
    zellen = {}
    for R0 in C.R0_GITTER_EINGEFROREN:
        for I0 in C.I0_GITTER_EINGEFROREN:
            d = verteilung_exp_scipy(N, R0, I0)
            zellen[schluessel(R0, I0)] = zellen_kennzahlen(d.tolist(), N, R0, I0, "exp")
    return {"N": N, "dauer": "exp", "verfahren": "Zeilenrekursion, scipy.signal.lfilter", "zellen": zellen}


# ------------------------------------------------------------------ fest_n1000
def ball_dreieck(N: int, R0: float, I0: int, dauer: str, stellen: int) -> list[float]:
    """Exakte Verteilung der Endgröße über das Dreieckssystem (Britton/Pardoux Satz 3.1.2, dort mit Verweis auf Ball 1986): Summe über k <= j von C(n - k, j - k) pi_k / psi(n - j)^(m + k) = C(n, j),
    n = N - I0, m = I0, psi(x) = 1/(1 + R0 x/N) (exp) bzw. exp(-R0 x/N) (fest); Dezimalzahlen mit `stellen` Stellen (die Differenzen löschen viele Stellen aus)."""
    getcontext().prec = stellen
    n, m = N - I0, I0
    Rd = Decimal(R0)
    pi = []
    for j in range(n + 1):
        x = n - j
        a = (1 + Rd * x / N) if dauer == "exp" else (Rd * x / N).exp()
        pw = a ** m
        s = Decimal(0)
        for k in range(j):
            s += Decimal(math.comb(n - k, j - k)) * pi[k] * pw
            pw *= a
        pi.append((Decimal(math.comb(n, j)) - s) / pw)
    d = [0.0] * (N + 1)
    for k, v in enumerate(pi):
        d[I0 + k] = float(v)
    return d


def teil_fest_n1000(stellen: int = 900) -> dict:
    N = C.N_FEST_EINGEFROREN
    zellen = {}
    for R0, I0 in C.FEST_ZELLEN:
        t0 = time.time()
        d = ball_dreieck(N, R0, I0, "fest", stellen)
        zellen[schluessel(R0, I0)] = zellen_kennzahlen(d, N, R0, I0, "fest", mit_verteilung=True)
        print(f"  fest_n1000 {schluessel(R0, I0)}: {time.time() - t0:.0f} s, Summe {sum(d):.15f}", flush=True)
    return {"N": N, "dauer": "fest", "verfahren": f"Dreieckssystem, {stellen} Dezimalstellen", "zellen": zellen}


# ------------------------------------------------------------------ guete
def teil_guete() -> dict:
    zellen = {}
    for R0, I0 in ((1.5, 1), (2.0, 1), (3.0, 1), (2.0, 5), (3.0, 5)):
        pa = T.q_gemischt(R0, 5.0, "exp", I0)
        pb = T.q_exp(R0, I0)
        zellen[schluessel(R0, I0)] = {
            "p_k5": pa, "p_unendlich": pb,
            "laeufe_gueter_0_8": T.laeufe_gueter(pa, pb, 0.8),
            "guete_exakt": {str(n): T.guete_exakt(pa, pb, n) for n in C.N5_OPTIONEN},
        }
    return {"paar": "k = 5 gegen k = unendlich, exponentielle Dauer, N gegen unendlich", "zellen": zellen}


# ------------------------------------------------------------------ endgroesse_k
def endgroesse_im_ausbruch(N, R0, I0, dauer, k, laeufe, seed_marke) -> dict:
    seed = B.zell_seed(C.SEED_MESSEN, *seed_marke)
    z = S.endgroesse(seed, N, R0, I0, laeufe, dauer, None if math.isinf(k) else k)
    thr = S.schwelle(N, C.DEFAULT_THETA / 100.0)
    aus = z >= thr
    zg = T.gleichung_z(R0, I0 / N)
    return {
        "N": N, "R0": R0, "I0": I0, "dauer": dauer, "k": "inf" if math.isinf(k) else k, "laeufe": laeufe,
        "n_ausbruch": int(aus.sum()),
        "fehler_im_ausbruch": float(z[aus].mean() / N - zg) if aus.any() else None,
        "se_im_ausbruch": float(z[aus].std(ddof=1) / N / math.sqrt(aus.sum())) if aus.sum() > 1 else None,
        "z_gleichung": zg,
        "kein_ausbruch": float(1.0 - aus.mean()),
    }


def teil_endgroesse_k() -> dict:
    zeilen = []
    zellen_1000 = [(2.0, "exp", k) for k in (0.1, 0.5, 1.0, 5.0, math.inf)] + [(1.5, "exp", k) for k in (0.1, 1.0, math.inf)] + [(2.0, "fest", k) for k in (0.1, math.inf)]
    for i, (R0, dauer, k) in enumerate(zellen_1000):
        t0 = time.time()
        zeilen.append(endgroesse_im_ausbruch(1000, R0, 1, dauer, k, 10000, (1, i)))
        print(f"  endgroesse_k N=1000 R0={R0} {dauer} k={k}: {time.time() - t0:.0f} s", flush=True)
    zellen_10000 = [(R0, "exp", k) for R0 in (2.0, 3.0) for k in (0.1, 1.0, math.inf)] + [(2.0, "fest", 0.1)]
    for i, (R0, dauer, k) in enumerate(zellen_10000):
        t0 = time.time()
        zeilen.append(endgroesse_im_ausbruch(10000, R0, 1, dauer, k, 6000, (2, i)))
        print(f"  endgroesse_k N=10000 R0={R0} {dauer} k={k}: {time.time() - t0:.0f} s", flush=True)
    return {"schwelle": "Ausbruch ab 10 % von N", "zeilen": zeilen}


# ------------------------------------------------------------------ block_z
def teil_block_z(laeufe: int = 12000) -> dict:
    N, R0, I0 = C.N_EINGEFROREN, 1.5, 1
    thr = S.schwelle(N, C.DEFAULT_THETA / 100.0)
    spalten = {}
    for name, k, marke in (("k5", 5.0, 3), ("inf", None, 4)):
        t0 = time.time()
        z = S.endgroesse(B.zell_seed(C.SEED_MESSEN, marke), N, R0, I0, laeufe, "exp", k)
        spalten[name] = z < thr
        print(f"  block_z {name}: {time.time() - t0:.0f} s", flush=True)
    pa, pb = float(spalten["k5"].mean()), float(spalten["inf"].mean())
    blocks = {}
    for n in (1000, 2000, 3000, 4000, 6000, 12000):  # Blockgrößen
        zs = []
        for b in range(laeufe // n):
            xa, xb = int(spalten["k5"][b * n:(b + 1) * n].sum()), int(spalten["inf"][b * n:(b + 1) * n].sum())
            ma, mb = xa / n, xb / n
            pm = 0.5 * (ma + mb)
            zs.append((ma - mb) / math.sqrt(2 * pm * (1 - pm) / n) if 0 < pm < 1 else None)
        blocks[str(n)] = zs
    se = lambda p: math.sqrt(p * (1 - p) / laeufe)  # noqa: E731
    return {"N": N, "R0": R0, "I0": I0, "laeufe_je_spalte": laeufe, "schwelle": "Ausbruch ab 10 % von N", "p_k5": pa, "p_unendlich": pb,
            "se_k5": se(pa), "se_unendlich": se(pb), "unterschied": pa - pb, "bloecke": blocks}


FUNKTIONEN = {"exp_n10000": teil_exp_n10000, "fest_n1000": teil_fest_n1000, "guete": teil_guete, "endgroesse_k": teil_endgroesse_k, "block_z": teil_block_z}


# ------------------------------------------------------------------ Schreiben, Prüfen
def lade() -> dict:
    return json.loads(JSON_PFAD.read_text(encoding="utf-8")) if JSON_PFAD.exists() else {}


def speichere(daten: dict) -> None:
    JSON_PFAD.write_text(json.dumps(daten, ensure_ascii=False, indent=1, sort_keys=True) + "\n", encoding="utf-8")


def vergleiche(a, b, pfad="") -> list[str]:
    """Rekursiver Vergleich zweier JSON-Bäume; Zahlen auf TOL; gibt die Abweichungen zurück."""
    fehler = []
    if isinstance(a, dict) and isinstance(b, dict):
        if set(a) != set(b):
            fehler.append(f"{pfad}: Schlüssel {sorted(set(a) ^ set(b))}")
        for key in set(a) & set(b):
            fehler += vergleiche(a[key], b[key], f"{pfad}/{key}")
    elif isinstance(a, list) and isinstance(b, list):
        if len(a) != len(b):
            fehler.append(f"{pfad}: Länge {len(a)} gegen {len(b)}")
        for i, (x, y) in enumerate(zip(a, b)):
            fehler += vergleiche(x, y, f"{pfad}[{i}]")
    elif isinstance(a, (int, float)) and isinstance(b, (int, float)) and not isinstance(a, bool):
        if not abs(a - b) <= TOL * max(1.0, abs(a)):
            fehler.append(f"{pfad}: {a} gegen {b}")
    elif a != b:
        fehler.append(f"{pfad}: {a!r} gegen {b!r}")
    return fehler


def pruefe(voll: bool) -> int:
    daten = lade()
    fehler = []
    for teil in TEILE:
        if teil not in daten:
            fehler.append(f"Teil {teil} fehlt in {JSON_PFAD.name}")
    for teil in ("exp_n10000", "fest_n1000"):
        for name, z in daten.get(teil, {}).get("zellen", {}).items():
            if abs(z["summe"] - 1.0) > 1e-9:
                fehler.append(f"{teil} {name}: Summe {z['summe']}")
            if len(z["gruppen"]) != len(C.GRUPPEN_GRENZEN) + 1 or abs(sum(z["gruppen"]) - 1.0) > 1e-9:
                fehler.append(f"{teil} {name}: Gruppen")
    if not fehler:
        zu_rechnen = TEILE if voll else SCHNELL
        for teil in zu_rechnen:
            t0 = time.time()
            neu = json.loads(json.dumps(FUNKTIONEN[teil](), ensure_ascii=False))
            fehler += vergleiche(daten[teil], neu, teil)
            print(f"{teil}: neu gerechnet und verglichen ({time.time() - t0:.0f} s)", flush=True)
    for f in fehler:
        print("FEHLER:", f)
    print(f"GESAMT: {len(fehler)} Fehler")
    return 1 if fehler else 0


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--check", action="store_true")
    ap.add_argument("--voll", action="store_true")
    ap.add_argument("--erzeugen", nargs="*", metavar="TEIL")
    args = ap.parse_args()
    if args.check:
        return pruefe(args.voll)
    if args.erzeugen is None:
        ap.print_help()
        return 2
    teile = args.erzeugen or list(TEILE)
    for teil in teile:
        if teil not in FUNKTIONEN:
            raise SystemExit(f"unbekannter Teil {teil}; erlaubt: {', '.join(TEILE)}")
    for teil in teile:
        t0 = time.time()
        daten = lade()
        daten[teil] = FUNKTIONEN[teil]()
        daten["meta"] = {"seed_messen": hex(C.SEED_MESSEN), "erzeuger": "tools/abb_make_tables.py", "teile": list(TEILE)}
        speichere(daten)
        print(f"{teil}: fertig in {time.time() - t0:.0f} s", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
