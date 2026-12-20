"""End-to-end Rauchtest mit Streamlits AppTest: Standard, jeder Preset-Knopf, jeder Regler an seinen Grenzen, Adresszeile (Permalink) mit Begrenzen und Einrasten, PDF-Knopf.

Geprüft wird nur, dass kein Python-Fehler auftritt (insbesondere keine doppelte Element-Kennung bei Diagrammen, keine ungültigen Reglergrenzen) und dass die Adresszeile die Einstellung spiegelt;
Zeiten werden nicht geprüft (die Laufzeit am Reglermaximum ist eine Messung des Bauprotokolls, kein Test)."""

import math
import os

import pytest
from streamlit.testing.v1 import AppTest

import abb_constants as C
import abb_presets as P

APP_PATH = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "app.py")
TIMEOUT = int(os.environ.get("APPTEST_TIMEOUT", "300"))  # unter Last (parallele Läufe) reichen 180 s nicht immer; Umgebungsvariable zum Anpassen
AUTOPLAY_MARKER = "\u25b6"  # Auto-Play-Knöpfe (Animation mit sleep) im Rauchtest auslassen


def _fresh_app(query: dict | None = None) -> AppTest:
    at = AppTest.from_file(APP_PATH)
    for key, value in (query or {}).items():
        at.query_params[key] = value
    at.run(timeout=TIMEOUT)
    assert not at.exception, [str(e) for e in at.exception]
    return at


def test_app_loads_without_exception():
    at = _fresh_app()
    assert at.title[0].value and len(at.subheader) >= 6


def test_jedes_preset_laeuft_ohne_fehler_und_zeigt_seine_einstellung():
    for name, preset in C.PRESETS.items():
        at = _fresh_app()
        at.sidebar.button(key=f"preset_{name}").click().run(timeout=TIMEOUT)
        assert not at.exception, (name, [str(e) for e in at.exception])
        for key, state_key in P.PRESET_KEYS.items():
            assert at.session_state[state_key] == preset[key], (name, key)


def test_every_other_button_click_does_not_raise():
    labels = [b.label for b in _fresh_app().button]
    assert labels, "keine Knöpfe gefunden"
    for index, label in enumerate(labels):
        if AUTOPLAY_MARKER in label or label in C.PRESETS:
            continue
        at = _fresh_app()
        at.button[index].click().run(timeout=TIMEOUT)
        assert not at.exception, (label, [str(e) for e in at.exception])


def test_every_slider_at_its_min_and_max_does_not_raise():
    labels = [s.label for s in _fresh_app().slider]
    assert labels, "keine Schieberegler gefunden"
    for index, label in enumerate(labels):
        for edge in ("min", "max"):
            at = _fresh_app()
            slider = at.slider[index]
            value = slider.min if edge == "min" else slider.max
            if isinstance(slider.value, int):
                value = int(value)
            slider.set_value(value).run(timeout=TIMEOUT)
            assert not at.exception, (label, edge, [str(e) for e in at.exception])


def test_jede_auswahl_an_ihren_beiden_enden_laeuft_ohne_fehler():
    at0 = _fresh_app()
    schluessel = [w.key for w in list(at0.select_slider) + list(at0.radio)]
    assert len(schluessel) >= 6
    for key in schluessel:
        optionen = P.SETTING_SPECS[key].options
        for wert in (optionen[0], optionen[-1]):
            at = _fresh_app()
            widget = at.select_slider(key=key) if key in [w.key for w in at.select_slider] else at.radio(key=key)
            widget.set_value(wert).run(timeout=TIMEOUT)
            assert not at.exception, (key, wert, [str(e) for e in at.exception])


def test_zufalls_seed_an_den_grenzen_und_wuerfeln():
    for wert in (0, C.SEED_MAX):
        at = _fresh_app()
        at.number_input(key="seed_input").set_value(wert).run(timeout=TIMEOUT)
        assert not at.exception, (wert, [str(e) for e in at.exception])
    at = _fresh_app()
    at.sidebar.button[[b.label for b in at.sidebar.button].index("🎲 Neuen Zufalls-Seed würfeln")].click().run(timeout=TIMEOUT)
    assert not at.exception and 0 <= at.session_state["seed_input"] <= C.SEED_MAX


def test_pdf_wird_erst_auf_klick_erzeugt():
    at = _fresh_app()
    assert not at.get("download_button")
    at.button[[b.label for b in at.button].index("📄 PDF erstellen")].click().run(timeout=TIMEOUT)
    assert not at.exception, [str(e) for e in at.exception]
    assert len(at.get("download_button")) == 1


def test_adresszeile_wird_gelesen_begrenzt_und_eingerastet():
    at = _fresh_app({"n": "999999", "r0": "1.53", "i0": "0", "dauer": "unsinn", "theta": "7.3", "laeufe": "777", "k": "0.9", "ka": "inf", "kb": "nan", "n5": "100000", "seed": "-5"})
    s = at.session_state
    assert s["n_slider"] == 3000 and s["r0_slider"] == 1.55 and s["i0_slider"] == 1 and s["dauer_select"] == "exp" and s["theta_slider"] == 7.5
    assert s["laeufe_select"] == 1000 and s["k_select"] == 1.0 and math.isinf(s["ka_select"]) and s["kb_select"] == math.inf and s["n5_select"] == 8000 and s["seed_input"] == 0


def test_adresszeile_spiegelt_die_einstellung_inklusive_unendlich():
    at = _fresh_app({"kb": "inf", "ka": "5", "dauer": "fest"})
    assert at.query_params["kb"] == "inf" and at.query_params["ka"] == "5.0" and at.query_params["dauer"] == "fest"
    assert set(at.query_params) >= {spec.url_param for spec in P.SETTING_SPECS.values()}


@pytest.mark.parametrize("query", [{"n": "3000", "laeufe": "20000", "k": "0.1"}, {"n": "3000", "laeufe": "20000", "dauer": "fest", "i0": "20", "r0": "5.0"}])
def test_reglermaximum_der_rechenlast_laeuft_ohne_fehler(query):
    """Der teuerste Klick (N und Läufe am Maximum, Gamma-Kraft) wird vom Rechenbudget gedeckelt; hier nur: kein Fehler (die Zeit steht im Bauprotokoll, nicht im Test)."""
    _fresh_app(query)
