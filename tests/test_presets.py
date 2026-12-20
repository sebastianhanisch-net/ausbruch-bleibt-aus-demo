"""Presets: Vollständigkeit, gültige Werte, Standard-Preset = Standardeinstellungen, Permalink (Begrenzen und Einrasten) und je Preset die erwartete Verdikt-Zeile.

Ein Preset ohne Effekt meldet keinen Effekt: „Wie viele Läufe?“ ändert nur R0 und lässt die Läufe-Experimente 1 bis 4 auf dem Standard (DEMO-PLAYBOOK 11a Nr. 7)."""

import math

import pytest

import abb_constants as C
import abb_evaluation as ev
import abb_presets as P

STANDARD = next(iter(C.PRESETS))


def _settings(name: str) -> ev.Settings:
    return ev.Settings(**C.PRESETS[name])


def test_every_preset_has_help_and_all_keys():
    assert set(C.PRESETS) == set(C.PRESET_HELP)
    for name, preset in C.PRESETS.items():
        assert set(preset) == set(P.PRESET_KEYS), name
        assert C.PRESET_HELP[name]


def test_preset_help_nennt_keine_ergebniszahl():
    """Die Hilfe beschreibt die Einstellung, nicht das Ergebnis: darin steht keine Prozentzahl und kein Anteil."""
    for name, text in C.PRESET_HELP.items():
        assert "%" not in text.replace("% von N", "").replace("10 %", ""), name


def test_preset_values_are_inside_the_regler_bounds():
    for name, preset in C.PRESETS.items():
        for key, state_key in P.PRESET_KEYS.items():
            spec = P.SETTING_SPECS[state_key]
            if spec.options is not None:
                assert preset[key] in spec.options, (name, key)
            else:
                assert spec.lo <= preset[key] <= spec.hi, (name, key)
                if spec.step:
                    assert abs(round(preset[key] / spec.step) * spec.step - preset[key]) < 1e-9, (name, key)


def test_default_preset_equals_the_default_settings():
    assert ev.Settings(**C.PRESETS[STANDARD]) == ev.Settings()
    for key, state_key in P.PRESET_KEYS.items():
        assert C.PRESETS[STANDARD][key] == P.SETTING_SPECS[state_key].default


def test_setting_specs_cover_every_preset_key():
    assert set(P.PRESET_KEYS.values()) == set(P.SETTING_SPECS)


def test_jedes_preset_unterscheidet_sich_vom_standard_oder_ist_er():
    unterschiede = {name: {k for k, v in p.items() if v != C.PRESETS[STANDARD][k]} for name, p in C.PRESETS.items()}
    assert unterschiede[STANDARD] == set()
    assert all(u for name, u in unterschiede.items() if name != STANDARD)
    assert unterschiede["Feste statt exponentielle Dauer"] == {"dauer"}
    assert unterschiede["Wie viele Läufe? (k = 5 gegen ∞)"] == {"r0"}


# ------------------------------------------------------------------ Permalink: Begrenzen und Einrasten
@pytest.mark.parametrize("key, wert, erwartet", [
    ("n_slider", 999999, 3000), ("n_slider", 10, 100), ("n_slider", 1049, 1000), ("r0_slider", 1.53, 1.55), ("r0_slider", 9.0, 5.0), ("r0_slider", 0.1, 0.8),
    ("i0_slider", 0, 1), ("i0_slider", 99, 20), ("theta_slider", 7.3, 7.5), ("theta_slider", 0.0, 0.5), ("theta_slider", 99.0, 30.0),
    ("laeufe_select", 777, 1000), ("laeufe_select", 10 ** 9, 20000), ("k_select", 0.9, 1.0), ("k_select", 0.0, 0.1), ("k_select", 12.0, 10.0),
    ("ka_select", math.inf, math.inf), ("kb_select", 1e9, 20.0), ("n5_select", 100000, 8000), ("n5_select", 3400, 3000), ("seed_input", -5, 0), ("seed_input", 10 ** 9, C.SEED_MAX),
])
def test_begrenzen_klemmt_rundet_und_rastet_ein(key, wert, erwartet):
    spec = P.SETTING_SPECS[key]
    assert P.begrenzen(spec, spec.caster(wert)) == erwartet


def test_begrenzen_nan_und_unbekannte_dauer_geben_den_standard():
    assert P.begrenzen(P.SETTING_SPECS["kb_select"], float("nan")) == C.DEFAULT_KB
    assert P.begrenzen(P.SETTING_SPECS["dauer_select"], "unsinn") == C.DEFAULT_DAUER
    assert P.begrenzen(P.SETTING_SPECS["dauer_select"], "fest") == "fest"


def test_begrenzen_ist_idempotent_auf_allen_optionen():
    for key, spec in P.SETTING_SPECS.items():
        if spec.options is not None:
            for o in spec.options:
                assert P.begrenzen(spec, o) == o, (key, o)


# ------------------------------------------------------------------ Verdikt-Zeile je Preset (aus den Kernfunktionen, nicht aus der Oberfläche)
def test_preset_standard_zeigt_den_ausbruch_der_ausbleibt():
    d = ev.ausbruch(_settings(STANDARD))
    kind, text = ev.verdict_ausbruch(d)
    assert kind == "info" and "R0 = 2, I0 = 1, N = 1000, Dauer exponentiell, Ausbruch ab 100 Agenten (10 % von N)" in text
    assert "Grenzwert N → ∞ 50,0 %" in text and "exakt 50,2 % (Zeilenrekursion (live))" in text
    assert "löst den Unterschied bei dieser Läufezahl nicht auf" in text and "Endgröße 79,7 % von N" in text


def test_preset_feste_dauer_zeigt_den_anderen_grenzwert_und_exakt_eingefroren():
    d = ev.ausbruch(_settings("Feste statt exponentielle Dauer"))
    text = ev.verdict_ausbruch(d)[1]
    assert "Dauer fest" in text and "Grenzwert N → ∞ 20,3 %" in text and "exakt 20,4 % (Dreieckssystem (eingefroren))" in text


def test_preset_fuenf_anfangsinfizierte_zeigt_den_grenzwert_der_danebenliegt():
    s = _settings("Fünf Anfangsinfizierte (R0 = 1,5)")
    text = ev.verdict_ausbruch(ev.ausbruch(s))[1]
    assert "R0 = 1,5, I0 = 5, N = 500" in text and "von 5000 Läufen" in text and "Grenzwert N → ∞ 13,2 %" in text and "exakt 14,9 %" in text
    assert "1,7 Prozentpunkte über dem Grenzwert" in text and "bei dieser Läufezahl zu erkennen" in text


def test_preset_knapp_ueber_eins_zeigt_die_abhaengigkeit_von_theta():
    s = _settings("Knapp über 1: R0 = 1,1")
    text = ev.verdict_definition(ev.definition(s))[1]
    assert "R0 = 1,1, I0 = 1, Dauer exponentiell" in text and "Grenzwert N → ∞ 90,9 %" in text and "Ab θ = 20 % liegt die Schwelle über der Endgröße der Gleichung (0,184 von N)" in text
    assert "N = 1000: 69,2 % bei θ = 0,5 % bis 97,7 % bei θ = 30 % (Spanne über das Gitter 0,285)" in text and "N = 10000: 87,0 % bis 100,0 % (Spanne 0,130)" in text


def test_preset_ungleiche_einzelne_zeigt_beide_theorien():
    s = _settings("Ungleiche Einzelne (R0 = 3, k = 1)")
    text = ev.verdict_ungleich(ev.ungleich(s))[1]
    assert "R0 = 3, I0 = 1, k = 1" in text and "exponentielle Dauer 52,9 % (gemischt-geometrisch), feste Dauer 33,3 % (negativ binomial)" in text
    assert "alle gleich: 33,3 % und 6,0 %" in text and "Die negativ binomiale Zahl gilt nur für die feste Dauer" in text


def test_preset_wie_viele_laeufe_zeigt_die_laeufezahl():
    s = _settings("Wie viele Läufe? (k = 5 gegen ∞)")
    text = ev.verdict_laeufe(ev.laeufe_zahl(s))[1]
    assert "k = 5 gegen ∞ (R0 = 1,5, I0 = 1, N → ∞, exponentielle Dauer)" in text and "Güte (|z| > 3) 0,63 (exakt)" in text and "etwa 4002 Läufe" in text


def test_presets_ohne_effekt_in_einem_experiment_aendern_dessen_zahlen_nicht():
    """„Wie viele Läufe?“ ändert nur R0: die Läufe-Einstellung (ka, kb, n5) ist die des Standards, ein Effekt dort kommt allein von R0; die Lauf-Zahl-Regler bleiben stehen."""
    standard, lauf = _settings(STANDARD), _settings("Wie viele Läufe? (k = 5 gegen ∞)")
    assert (standard.ka, standard.kb, standard.n5) == (lauf.ka, lauf.kb, lauf.n5)
    assert ev.laeufe_zahl(standard)["laeufe_fuer_gueter_0_8"] != ev.laeufe_zahl(lauf)["laeufe_fuer_gueter_0_8"]
