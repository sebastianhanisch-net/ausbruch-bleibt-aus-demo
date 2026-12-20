"""Konstanten: Regler-Grenzen, feste Annahmen, Rechenbudget, Farben und Presets."""

import math

# --- Regler und ihre Grenzen --------------------------------------------------------------------------------------------------------------
# Rechenaufwand am Regler-Maximum (Agent-Läufe = N mal Läufe): Simulation O(N) je Lauf, Zeilenrekursion O(N^2) (nur bis N = EXAKT_LIVE_MAX).
N_MIN, N_MAX, DEFAULT_N = 100, 3000, 1000
R0_MIN, R0_MAX, DEFAULT_R0 = 0.8, 5.0, 2.0
I0_MIN, I0_MAX, DEFAULT_I0 = 1, 20, 1
DAUER_OPTIONEN = ("exp", "fest")
DEFAULT_DAUER = "exp"
THETA_MIN, THETA_MAX, DEFAULT_THETA = 0.5, 30.0, 10.0           # Ausbruchsschwelle in Prozent von N
LAEUFE_OPTIONEN = (100, 200, 500, 1000, 2000, 5000, 10000, 20000)
DEFAULT_LAEUFE = 1000
K_OPTIONEN = (0.1, 0.2, 0.5, 1.0, 2.0, 5.0, 10.0, 20.0, math.inf)   # Form der Gamma-Verteilung der Ansteckungskraft; inf: alle gleich
DEFAULT_K, DEFAULT_KA, DEFAULT_KB = 1.0, 5.0, math.inf
N5_OPTIONEN = (500, 1000, 2000, 3000, 4000, 6000, 8000)  # Läufe je Spalte im Experiment „Wie viele Läufe?“
DEFAULT_N5 = 3000
SEED_MAX, DEFAULT_SEED = 999999, 2024

# --- Rechenbudget (Live-Regel: höchstens 10 s je Klick auf Streamlit Cloud; lokale Wanduhr mal 3 bis 5 ist eine Annahme, nicht gemessen) ----------------
BUDGET_AGENT_LAEUFE = 3_000_000       # N mal Läufe je Simulation; bei Gamma-Ansteckungskraft durch GAMMA_FAKTOR geteilt
GAMMA_FAKTOR = 7
EXAKT_LIVE_MAX = 1000                 # Zeilenrekursion live nur bis hierher (N = 1000: unter einer Sekunde lokal)

# --- Messbasis und Gitter ----------------------------------------------------------------------------------------------------------------
THETA_GITTER = (0.5, 1.0, 2.0, 5.0, 10.0, 20.0, 30.0)            # Prozent; Gitter der eingefrorenen Tabellen und des Verdikts „Was heißt kein Ausbruch?“
ABSOLUT_GITTER = (5, 10, 25, 50, 100)                            # absolute Ausbruchsschwellen c (Agenten)
R0_GITTER_EINGEFROREN = (1.1, 1.2, 1.5, 2.0, 3.0, 5.0)           # R0-Werte der eingefrorenen Zellen
I0_GITTER_EINGEFROREN = (1, 5)
N_EINGEFROREN = 10000
N_FEST_EINGEFROREN = 1000
FEST_ZELLEN = ((1.5, 1), (2.0, 1), (3.0, 1), (1.5, 5), (2.0, 5))  # (R0, I0) der exakten Rechnung für feste Dauer, N = 1000
GRUPPEN_GRENZEN = (2, 11, 51, 201, 1001)                         # Endgrößen-Gruppen: 1 | 2-10 | 11-50 | 51-200 | 201-1000 | über 1000
SEED_ABSTIMMEN = 0x428A2F98D728AE22      # nur zum Abstimmen der Werkzeuge
SEED_MESSEN = 0x5BE0CD19137E2179         # nur für die Messreihen der README und die eingefrorenen Tabellen

COLOR_EXP = "#2F6B65"
COLOR_FEST = "#C0602B"
COLOR_GRENZ = "#4c78a8"
COLOR_EXAKT = "#6b4c9a"
COLOR_GRAU = "rgba(150,150,150,0.55)"

# --- Presets (jedes setzt jeden Regler) ---------------------------------------------------------------------------------------------------
_BASIS = {"n": DEFAULT_N, "r0": DEFAULT_R0, "i0": DEFAULT_I0, "dauer": DEFAULT_DAUER, "theta": DEFAULT_THETA, "laeufe": DEFAULT_LAEUFE,
          "k": DEFAULT_K, "ka": DEFAULT_KA, "kb": DEFAULT_KB, "n5": DEFAULT_N5, "seed": DEFAULT_SEED}
PRESETS = {
    "Der Ausbruch bleibt aus (R0 = 2)": dict(_BASIS),
    "Feste statt exponentielle Dauer": dict(_BASIS, dauer="fest"),
    "Fünf Anfangsinfizierte (R0 = 1,5)": dict(_BASIS, r0=1.5, i0=5, n=500, laeufe=5000),
    "Knapp über 1: R0 = 1,1": dict(_BASIS, r0=1.1),
    "Ungleiche Einzelne (R0 = 3, k = 1)": dict(_BASIS, r0=3.0, k=1.0),
    "Wie viele Läufe? (k = 5 gegen ∞)": dict(_BASIS, r0=1.5, n5=3000),
}
PRESET_HELP = {
    "Der Ausbruch bleibt aus (R0 = 2)": "N = 1000, R0 = 2, ein Anfangsinfizierter, exponentielle Dauer, Ausbruch ab 10 % von N, 1000 Läufe: die Gleichung sagt immer Ausbruch, in den Läufen bleibt er teils aus.",
    "Feste statt exponentielle Dauer": "Dieselbe Einstellung, aber jeder Infizierte steckt genau eine Zeiteinheit lang an: der Anteil ohne Ausbruch ist dann ein anderer.",
    "Fünf Anfangsinfizierte (R0 = 1,5)": "I0 = 5 bei N = 500, R0 = 1,5, 5000 Läufe: der Grenzwert für N gegen unendlich und der exakte Wert bei diesem N liegen hier auseinander; ändern Sie N und sehen Sie, wie sich der Abstand verändert.",
    "Knapp über 1: R0 = 1,1": "R0 = 1,1: ob ein Lauf als Ausbruch zählt, hängt an der Schwelle (Regler „Ausbruch ab“); die Gleichung selbst sagt nur eine kleine Endgröße.",
    "Ungleiche Einzelne (R0 = 3, k = 1)": "Die Ansteckungskraft der Einzelnen ist gamma-verteilt mit Form k = 1 (Mittel 1): für exponentielle und für feste Dauer gelten verschiedene Grenzwerte.",
    "Wie viele Läufe? (k = 5 gegen ∞)": "R0 = 1,5, ein Anfangsinfizierter: wie viele Läufe je Spalte nötig sind, um k = 5 von k = ∞ (alle gleich) zu trennen; hier 3000 Läufe je Spalte.",
}
