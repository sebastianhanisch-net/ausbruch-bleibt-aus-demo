"""Zugriff auf die eingefrorenen Tabellen `abb_tabellen.json` (Erzeuger: `tools/abb_make_tables.py`, Prüfung mit `--check`).

Eingefroren ist, was die App live nicht rechnen darf: die exakte Verteilung bei N = 10 000 (exponentielle Dauer), die exakte Verteilung bei fester Dauer und N = 1000
(Dreieckssystem mit 900 Dezimalstellen), die exakte Güte der Läufezahl, zwei Simulationsreihen mit Gamma-Ansteckungskraft und die Block-z-Werte bei N = 10 000."""

import json
from functools import lru_cache
from pathlib import Path

PFAD = Path(__file__).with_name("abb_tabellen.json")


@lru_cache(maxsize=1)
def laden() -> dict:
    return json.loads(PFAD.read_text(encoding="utf-8"))


def _key(R0: float, I0: int) -> str:
    return f"R0={R0:g},I0={I0}"


def zelle_exp_n10000(R0: float, I0: int):
    """Kennzahlen der exakten Verteilung (exponentielle Dauer, N = 10 000) oder None, wenn (R0, I0) nicht im eingefrorenen Gitter liegt."""
    return laden()["exp_n10000"]["zellen"].get(_key(R0, I0))


def zelle_fest_n1000(R0: float, I0: int):
    """Kennzahlen und Verteilung (feste Dauer, N = 1000) oder None."""
    return laden()["fest_n1000"]["zellen"].get(_key(R0, I0))


def zelle_guete(R0: float, I0: int):
    """Exakte Güte (k = 5 gegen k = unendlich, N gegen unendlich) oder None."""
    return laden()["guete"]["zellen"].get(_key(R0, I0))


def endgroesse_k_zeilen() -> list[dict]:
    return laden()["endgroesse_k"]["zeilen"]


def block_z() -> dict:
    return laden()["block_z"]


def theta_key(theta_prozent: float) -> str:
    """Schlüssel eines Gitterwerts von θ in Prozent (f'{t:g}'), z. B. 10.0 -> '10'."""
    return f"{theta_prozent:g}"
