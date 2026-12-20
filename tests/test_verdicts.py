"""Verdikte an von Hand gesetzten Werten (DEMO-PLAYBOOK §12): jede Zahl im Text und jede Schwelle der Art steht hier.

Ein Verdikt ist eine reine Funktion (Art, Text) und bekommt Zahlen, nicht Zufalls-Seeds; die Tests setzen die Zahlen von Hand und prüfen Grenzen und Wortlaut."""

import math

import abb_evaluation as ev


def _e1(**kw):
    d = {"N": 1000, "R0": 2.0, "I0": 1, "dauer": "exp", "theta": 10.0, "schwelle": 100, "R": 1000, "R_angefragt": 1000, "p": 0.503, "se": 0.0158, "grenzwert": 0.5,
         "gleichung": 0.7968, "exakt": 0.5021, "exakt_quelle": "Zeilenrekursion (live)"}
    d.update(kw)
    return d


# ------------------------------------------------------------------ Hilfen
def test_formatierung_mit_dezimalkomma():
    assert ev.de(0.5, 1) == "0,5" and ev.pct(0.5021) == "50,2 %" and ev.pct(0.5021, 2) == "50,21 %" and ev.zahl(1.5) == "1,5" and ev.zahl(2.0) == "2" and ev.zahl(math.inf) == "∞"


# ------------------------------------------------------------------ Experiment 1
def test_verdikt_1_nennt_einstellung_anteil_grenzwert_und_exakt():
    kind, text = ev.verdict_ausbruch(_e1())
    assert kind == "info"
    for teil in ("R0 = 2, I0 = 1, N = 1000, Dauer exponentiell", "Ausbruch ab 100 Agenten (10 % von N)", "kein Ausbruch in 50,3 % (± 1,6 % Standardfehler) von 1000 Läufen",
                 "Grenzwert N → ∞ 50,0 %", "exakt 50,2 % (Zeilenrekursion (live))", "Endgröße 79,7 % von N"):
        assert teil in text, teil


def test_verdikt_1_loest_den_unterschied_nicht_auf_wenn_unter_zwei_standardfehlern():
    """Abstand 0,0021 bei Standardfehler 0,0158: 0,13 Standardfehler, nicht aufgelöst."""
    text = ev.verdict_ausbruch(_e1())[1]
    assert "0,2 Prozentpunkte über dem Grenzwert" in text and "löst den Unterschied bei dieser Läufezahl nicht auf (Unterschied durch Standardfehler: 0,1)" in text


def test_verdikt_1_erkennt_den_unterschied_ab_zwei_standardfehlern():
    """R0 = 1,5, I0 = 5, N = 1000: exakt 14,4 % gegen Grenzwert 13,2 % bei 20 000 Läufen (Standardfehler 0,25 Prozentpunkte): 4,9 Standardfehler."""
    d = _e1(R0=1.5, I0=5, grenzwert=0.1317, exakt=0.1441, p=0.1445, se=0.00252, R=20000, R_angefragt=20000)
    text = ev.verdict_ausbruch(d)[1]
    assert "1,2 Prozentpunkte über dem Grenzwert" in text and "zu erkennen (Unterschied durch Standardfehler: 4,9)" in text and "N groß gegen I0" in text


def test_verdikt_1_genau_zwei_standardfehler_gelten_als_erkannt():
    d = _e1(grenzwert=0.5, exakt=0.5 + 2 * 0.01, se=0.01)
    assert "zu erkennen" in ev.verdict_ausbruch(d)[1]
    d = _e1(grenzwert=0.5, exakt=0.5 + 1.99 * 0.01, se=0.01)
    assert "nicht auf" in ev.verdict_ausbruch(d)[1]


def test_verdikt_1_ohne_exakten_wert():
    text = ev.verdict_ausbruch(_e1(exakt=None, exakt_quelle=None))[1]
    assert "exakter Wert für diese Einstellung nicht berechnet" in text and "löst" not in text


def test_verdikt_1_nennt_das_rechenbudget_wenn_es_die_laeufe_begrenzt():
    text = ev.verdict_ausbruch(_e1(N=3000, R=1000, R_angefragt=20000))[1]
    assert "von 1000 Läufen (angefragt 20000; das Rechenbudget N × Läufe ≤ 3·10⁶ begrenzt)" in text


def test_verdikt_1_r0_nicht_ueber_eins_und_schwelle_nicht_ueber_i0():
    text = ev.verdict_ausbruch(_e1(R0=0.8, grenzwert=1.0, p=1.0, se=0.0, exakt=1.0, gleichung=0.0001))[1]
    assert "Bei R0 ≤ 1 sagt auch die Gleichung keinen Ausbruch voraus (Endgröße 0,01 % von N)" in text
    kind, text = ev.verdict_ausbruch(_e1(schwelle=5, I0=5, p=0.0))
    assert kind == "warning" and "nicht über den 5 Anfangsinfizierten" in text and "kein Ausbruch: 0,0 %" in text
    assert ev.verdict_ausbruch(_e1(schwelle=6, I0=5))[0] == "info"           # Schwelle genau eins über I0 ist gültig (Grenze inklusive für I0 selbst)


# ------------------------------------------------------------------ Experiment 2
def _e2(**kw):
    d = {"N": 1000, "R0": 2.0, "I0": 1, "theta": 10.0, "schwelle": 100, "R": 1000, "gleichung": 0.7968,
         "exp": {"p": 0.503, "se": 0.0158, "grenzwert": 0.5, "n_ausbruch": 497, "endgroesse_im_ausbruch": 0.795},
         "fest": {"p": 0.2, "se": 0.0126, "grenzwert": 0.2032, "n_ausbruch": 800, "endgroesse_im_ausbruch": 0.797}}
    d.update(kw)
    return d


def test_verdikt_2_trennt_die_dauern_und_nennt_beide_endgroessen():
    kind, text = ev.verdict_dauer(_e2())
    assert kind == "info"
    for teil in ("bei exponentieller Dauer in 50,3 % (± 1,6 %)", "bei fester Dauer in 20,0 % (± 1,3 %)", "Grenzwerte N → ∞ 50,0 % und 20,3 %", "klar zu trennen (Unterschied durch Standardfehler: 15,0)",
                 "gilt nur für die exponentielle Dauer", "exponentieller Dauer 79,5 %, bei fester Dauer 79,7 % von N (Gleichung 79,7 %)"):
        assert teil in text, teil


def test_verdikt_2_sagt_nur_bei_kleiner_abweichung_dass_die_gleichung_beide_trifft():
    """Aussagenprüfung: der Satz „trifft beide ungefähr“ stand bei jeder Einstellung, auch bei R0 = 1,1 (Gleichung 18 bis 28 % daneben)."""
    nah = ev.verdict_dauer(_e2())[1]
    assert "um weniger als 2 % ihres Wertes daneben" in nah and "trifft beide ungefähr" not in nah
    fern = _e2(gleichung=0.184, R0=1.1)
    fern["exp"] = dict(fern["exp"], endgroesse_im_ausbruch=0.236)
    fern["fest"] = dict(fern["fest"], endgroesse_im_ausbruch=0.218)
    text = ev.verdict_dauer(fern)[1]
    assert "bei exponentieller Dauer um 28,3 %, bei fester Dauer um 18,5 % ihres Wertes daneben" in text and "weniger als 2 %" not in text
    kein_wert = ev.verdict_dauer(_e2(gleichung=0.0))[1]
    assert "kein Maßstab" in kein_wert


def test_verdikt_2_nicht_trennbar_bei_kleinem_unterschied_der_anteile():
    d = _e2()
    d["fest"] = dict(d["fest"], p=0.49)
    assert "nicht klar zu trennen (Unterschied durch Standardfehler: 0,6)" in ev.verdict_dauer(d)[1]


def test_verdikt_2_grenzwerte_fast_gleich_und_fehlende_ausbrueche():
    d = _e2()
    d["exp"] = dict(d["exp"], grenzwert=1.0, p=1.0, se=0.0, endgroesse_im_ausbruch=None, n_ausbruch=0)
    d["fest"] = dict(d["fest"], grenzwert=1.0, p=1.0, se=0.0, endgroesse_im_ausbruch=None, n_ausbruch=0)
    text = ev.verdict_dauer(d)[1]
    assert "fast gleich" in text and "fehlen Ausbrüche" in text
    assert ev.verdict_dauer(_e2(schwelle=1, I0=1))[0] == "warning"


# ------------------------------------------------------------------ Experiment 3
def _e3(**kw):
    d = {"N": 1000, "R0": 3.0, "I0": 1, "k": 1.0, "dauer": "exp", "theta": 10.0, "schwelle": 100, "R": 142, "R_angefragt": 1000,
         "theorie_exp": 0.5290, "theorie_fest": 0.3333, "alle_gleich_exp": 1 / 3, "alle_gleich_fest": 0.0596, "p": 0.5, "se": 0.04, "gleichung": 0.9405, "n_ausbruch": 71, "fehler_im_ausbruch": -0.0123}
    d.update(kw)
    return d


def test_verdikt_3_nennt_beide_theorien_und_die_simulation_der_gewaehlten_dauer():
    kind, text = ev.verdict_ungleich(_e3())
    assert kind == "info"
    for teil in ("R0 = 3, I0 = 1, k = 1", "exponentielle Dauer 52,9 % (gemischt-geometrisch), feste Dauer 33,3 % (negativ binomial)", "alle gleich: 33,3 % und 6,0 %",
                 "Simulation (N = 1000, Dauer exponentiell, 142 Läufe, Ausbruch ab 100 Agenten): kein Ausbruch in 50,0 % (± 4,0 %), Theorie dieser Dauer 52,9 %",
                 "negativ binomiale Zahl gilt nur für die feste Dauer", "Endgröße im Ausbruch minus Gleichung: -0,0123 (N = 1000, 71 Ausbrüche)"):
        assert teil in text, teil


def test_verdikt_3_feste_dauer_vergleicht_mit_der_negativ_binomialen_zahl():
    text = ev.verdict_ungleich(_e3(dauer="fest", p=0.33, se=0.03))[1]
    assert "Theorie dieser Dauer 33,3 %" in text and "wäre sie falsch" not in text


def test_verdikt_3_weicht_die_simulation_um_mehr_als_drei_standardfehler_ab():
    assert "4,0 Standardfehler" in ev.verdict_ungleich(_e3(p=0.529 - 4 * 0.04))[1]
    assert "Standardfehler: bei diesem N" not in ev.verdict_ungleich(_e3(p=0.529 - 2.9 * 0.04))[1]    # unter drei Standardfehlern: nicht gemeldet


def test_verdikt_3_k_unendlich_und_r0_nicht_ueber_eins():
    assert "k = ∞ (alle gleich ansteckend)" in ev.verdict_ungleich(_e3(k=math.inf))[1]
    assert "sterben beide Modelle aus" in ev.verdict_ungleich(_e3(R0=1.0))[1]
    kind, text = ev.verdict_ungleich(_e3(schwelle=1))
    assert kind == "warning" and "jeder Lauf zählt als Ausbruch" in text


# ------------------------------------------------------------------ Experiment 4
def _zeilen(live, alt, thetas=(0.5, 1.0, 2.0, 5.0, 10.0, 20.0, 30.0)):
    return [{"theta": t, "schwelle": int(t * 10), "live": a, "n10000": b} for t, a, b in zip(thetas, live, alt)]


def _e4(**kw):
    d = {"N": 1000, "R0": 1.1, "I0": 1, "dauer": "exp", "grenzwert": 1 / 1.1, "gleichung": 0.1769, "gleichung_n10000": 0.1770, "quelle": "Zeilenrekursion (live)",
         "zeilen": _zeilen([0.85, 0.87, 0.89, 0.91, 0.93, 0.96, 0.999], [0.870, 0.890, 0.904, 0.915, 0.925, 0.968, 0.9998]), "absolut": [], "n10000_vorhanden": True,
         "theta_gewaehlt": 10.0, "absolut_n10000": None}
    d.update(kw)
    return d


def test_verdikt_4_nennt_spannen_und_den_ort_ueber_der_gleichung():
    kind, text = ev.verdict_definition(_e4())
    assert kind == "info"
    for teil in ("R0 = 1,1, I0 = 1, Dauer exponentiell", "N = 1000: 85,0 % bei θ = 0,5 % bis 99,9 % bei θ = 30 % (Spanne über das Gitter 0,149)", "N = 10000: 87,0 % bis 100,0 % (Spanne 0,130)",
                 "Grenzwert N → ∞ 90,9 %", "Ab θ = 20 % liegt die Schwelle über der Endgröße der Gleichung (0,177 von N)", "Festlegung des Betrachters"):
        assert teil in text, teil


def test_verdikt_4_r0_ueber_eins_ohne_schwelle_ueber_der_gleichung_und_r0_gleich_eins():
    text = ev.verdict_definition(_e4(R0=2.0, grenzwert=0.5, gleichung=0.797, gleichung_n10000=0.797))[1]
    assert "liegt die Schwelle über der Endgröße" not in text            # 30 % < 79,7 %
    text = ev.verdict_definition(_e4(R0=1.0))[1]
    assert "liegt die Schwelle über der Endgröße" not in text            # R0 = 1: keine Gleichungs-Endgröße zum Vergleichen


def test_verdikt_4_ohne_exakte_verteilung():
    d = _e4(zeilen=_zeilen([None] * 7, [None] * 7), n10000_vorhanden=False)
    kind, text = ev.verdict_definition(d)
    assert kind == "info" and "keine exakte Verteilung" in text and "N = 1000" in text


def test_verdikt_4_nur_eingefrorene_spalte_nimmt_die_gleichung_von_n_10000():
    d = _e4(zeilen=_zeilen([None] * 7, [0.870, 0.890, 0.904, 0.915, 0.925, 0.968, 0.9998]), gleichung=0.5)
    text = ev.verdict_definition(d)[1]
    assert "N = 10000: 87,0 % bis 100,0 %" in text and "N = 1000:" not in text and "(0,177 von N)" in text


# ------------------------------------------------------------------ Experiment 5
def _e5(**kw):
    d = {"R0": 1.5, "I0": 1, "ka": 5.0, "kb": math.inf, "n": 3000, "p_a": 0.7066, "p_b": 2 / 3, "unterschied": 0.0398, "brauchbar": True, "erwartetes_z": 3.3, "laeufe_fuer_gueter_0_8": 4002.0,
         "guete_normal": 0.62, "guete_exakt": 0.6279, "guete_quelle": "live"}
    d.update(kw)
    return d


def test_verdikt_5_nennt_z_guete_und_laeufe_fuer_0_8():
    kind, text = ev.verdict_laeufe(_e5())
    assert kind == "info"
    for teil in ("k = 5 gegen ∞ (R0 = 1,5, I0 = 1, N → ∞, exponentielle Dauer)", "Die Theorie trennt sofort (70,66 % gegen 66,67 %, Unterschied 3,98 Prozentpunkte)",
                 "Mit 3000 Läufen je Spalte ist das erwartete z 3,3 und die Güte (|z| > 3) 0,63 (exakt)", "Güte 0,8 braucht etwa 4002 Läufe je Spalte (Normalnäherung)"):
        assert teil in text, teil


def test_verdikt_5_ohne_exakte_guete_steht_die_normalnaeherung():
    text = ev.verdict_laeufe(_e5(guete_exakt=None))[1]
    assert "Güte (|z| > 3) 0,62 (Normalnäherung)" in text


def test_verdikt_5_entartete_faelle():
    assert "keine Läufezahl zu bestimmen" in ev.verdict_laeufe(_e5(brauchbar=False, p_a=1.0, p_b=1.0))[1]
    assert "denselben Grenzwert (70,7 %)" in ev.verdict_laeufe(_e5(unterschied=0.0))[1]
