"""Permalink (Begrenzen und Einrasten), Presets und Zufalls-Seed-Button (Standardmuster aus dem Demo-Portfolio)."""

import math
import random
from dataclasses import dataclass

import streamlit as st

import abb_constants as C


@dataclass(frozen=True)
class SettingSpec:
    url_param: str
    caster: type
    default: object
    lo: float | None = None
    hi: float | None = None
    options: tuple | None = None     # bei Auswahlreglern: erlaubte Werte (der Permalink rastet darauf ein)
    step: float | None = None        # bei Schiebereglern: Rastermaß (der Permalink rundet darauf)


SETTING_SPECS = {
    "n_slider": SettingSpec("n", int, C.DEFAULT_N, C.N_MIN, C.N_MAX, step=100),
    "r0_slider": SettingSpec("r0", float, C.DEFAULT_R0, C.R0_MIN, C.R0_MAX, step=0.05),
    "i0_slider": SettingSpec("i0", int, C.DEFAULT_I0, C.I0_MIN, C.I0_MAX, step=1),
    "dauer_select": SettingSpec("dauer", str, C.DEFAULT_DAUER, options=C.DAUER_OPTIONEN),
    "theta_slider": SettingSpec("theta", float, C.DEFAULT_THETA, C.THETA_MIN, C.THETA_MAX, step=0.5),
    "laeufe_select": SettingSpec("laeufe", int, C.DEFAULT_LAEUFE, options=C.LAEUFE_OPTIONEN),
    "k_select": SettingSpec("k", float, C.DEFAULT_K, options=C.K_OPTIONEN),
    "ka_select": SettingSpec("ka", float, C.DEFAULT_KA, options=C.K_OPTIONEN),
    "kb_select": SettingSpec("kb", float, C.DEFAULT_KB, options=C.K_OPTIONEN),
    "n5_select": SettingSpec("n5", int, C.DEFAULT_N5, options=C.N5_OPTIONEN),
    "seed_input": SettingSpec("seed", int, C.DEFAULT_SEED, 0, C.SEED_MAX),
}
PRESET_KEYS = {"n": "n_slider", "r0": "r0_slider", "i0": "i0_slider", "dauer": "dauer_select", "theta": "theta_slider", "laeufe": "laeufe_select",
               "k": "k_select", "ka": "ka_select", "kb": "kb_select", "n5": "n5_select", "seed": "seed_input"}


def init_session_state_defaults():
    for state_key, spec in SETTING_SPECS.items():
        if state_key not in st.session_state:
            st.session_state[state_key] = spec.default


def bounds(state_key):
    """(Minimum, Maximum) eines Schiebereglers; der Schritt steht in SETTING_SPECS."""
    spec = SETTING_SPECS[state_key]
    return spec.lo, spec.hi


def options(state_key):
    return list(SETTING_SPECS[state_key].options)


def begrenzen(spec: SettingSpec, value):
    """Ein Wert aus der Adresszeile wird auf die Reglergrenzen begrenzt, auf das Rastermaß gerundet bzw. auf die nächste erlaubte Option gesetzt."""
    if spec.options is not None:
        if spec.caster is str:
            return value if value in spec.options else spec.default
        if isinstance(value, float) and math.isnan(value):
            return spec.default
        return min(spec.options, key=lambda o: (abs(o - value) if math.isfinite(o) and math.isfinite(value) else (0.0 if o == value else math.inf), o))
    if spec.lo is not None:
        value = max(spec.lo, value)
    if spec.hi is not None:
        value = min(spec.hi, value)
    if spec.step is not None:     # Raster des Schiebereglers: Schritte vom Minimum aus
        lo = spec.lo or 0.0
        value = round(round((value - lo) / spec.step) * spec.step + lo, 10)
    return spec.caster(value)


def load_permalink_settings():
    """Einmal je Sitzung: Werte aus der Adresszeile übernehmen (begrenzt, gerundet, eingerastet)."""
    if "permalink_loaded" in st.session_state:
        return
    qp = st.query_params
    for state_key, spec in SETTING_SPECS.items():
        if spec.url_param in qp:
            try:
                value = spec.caster(qp[spec.url_param])
            except (ValueError, TypeError):
                continue
            st.session_state[state_key] = begrenzen(spec, value)
    st.session_state["permalink_loaded"] = True


def sync_query_params(values):
    """`values`: {state_key: aktueller Wert}; die Adresszeile spiegelt die Konfiguration."""
    try:
        for state_key, value in values.items():
            st.query_params[SETTING_SPECS[state_key].url_param] = str(value)
    except Exception:
        pass


def apply_preset(name):
    """Setzt JEDEN Regler: ein Preset ohne Eintrag für einen Regler meint dessen Standardwert (wie `aktives_preset`)."""
    for key, state_key in PRESET_KEYS.items():
        st.session_state[state_key] = C.PRESETS[name].get(key, SETTING_SPECS[state_key].default)


def aktives_preset():
    """Name des Presets, dessen Werte GENAU den aktuellen Einstellungen entsprechen, sonst None (zustandslos; jeder Regler aus SETTING_SPECS zählt)."""
    preset_key_of = {state_key: key for key, state_key in PRESET_KEYS.items()}
    for name, preset in C.PRESETS.items():
        if all(
            st.session_state.get(state_key, spec.default) == preset.get(preset_key_of.get(state_key), spec.default)
            for state_key, spec in SETTING_SPECS.items()
        ):
            return name
    return None


def sidebar_presets():
    """Schnellstart oben in der Seitenleiste; das aktive Preset ist hervorgehoben (`type="primary"`)."""
    if not C.PRESETS:
        return
    st.header("🎯 Schnellstart")
    st.caption("Ein Beispielszenario laden:")
    aktiv = aktives_preset()
    for name in C.PRESETS:
        st.button(
            name, width="stretch", on_click=apply_preset, args=(name,), help=C.PRESET_HELP.get(name, ""), key=f"preset_{name}",
            type="primary" if aktiv == name else "secondary",
        )


def randomize_seed():
    st.session_state["seed_input"] = random.randint(0, C.SEED_MAX)
