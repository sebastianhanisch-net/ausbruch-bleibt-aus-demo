"""Plotly-Abbildungen. Alle Achsen sind gesperrt (fixedrange), damit Touch-Geräte beim Scrollen nicht am Diagramm hängen bleiben; die Achsenbereiche sind fest."""

import math

import plotly.graph_objects as go

import abb_constants as C
import abb_evaluation as ev
import abb_theorie as T


def lock_axes(fig):
    fig.update_xaxes(fixedrange=True)
    fig.update_yaxes(fixedrange=True)
    return fig


def _base(fig, height=340):
    fig.update_layout(height=height, margin=dict(l=10, r=10, t=10, b=10), legend=dict(orientation="h", y=-0.25), plot_bgcolor="rgba(0,0,0,0)")
    return lock_axes(fig)


def build_gruppen(d: dict):
    """Anteil der Läufe je Endgrößen-Gruppe: Simulation gegen exakt (falls vorhanden)."""
    namen = ev.gruppen_namen()
    fig = go.Figure()
    fig.add_trace(go.Bar(x=namen, y=[100 * v for v in d["gruppen_sim"]], name="Simulation", marker_color=C.COLOR_EXP, hovertemplate="%{x}: %{y:.1f} %<extra></extra>"))
    if d["gruppen_exakt"] is not None:
        fig.add_trace(go.Bar(x=namen, y=[100 * v for v in d["gruppen_exakt"]], name="exakt", marker_color=C.COLOR_EXAKT, hovertemplate="%{x}: %{y:.1f} %<extra></extra>"))
    fig.update_layout(barmode="group")
    fig.update_xaxes(title_text="Endgröße (Zahl der je Infizierten, einschließlich der Anfangsinfizierten)")
    fig.update_yaxes(title_text="Anteil der Läufe (%)", range=[0, 100])
    return _base(fig)


def build_dauer(d: dict):
    """Anteil ohne Ausbruch für beide Dauern mit Standardfehler; die Grenzwerte als Marken."""
    namen = ["exponentielle Dauer", "feste Dauer"]
    fig = go.Figure()
    fig.add_trace(go.Bar(x=namen, y=[100 * d["exp"]["p"], 100 * d["fest"]["p"]], marker_color=[C.COLOR_EXP, C.COLOR_FEST], name="Simulation",
                         error_y=dict(type="data", array=[100 * d["exp"]["se"], 100 * d["fest"]["se"]], visible=True), hovertemplate="%{x}: %{y:.1f} %<extra></extra>"))
    fig.add_trace(go.Scatter(x=namen, y=[100 * d["exp"]["grenzwert"], 100 * d["fest"]["grenzwert"]], mode="markers", name="Grenzwert N → ∞",
                             marker=dict(symbol="line-ew", size=40, line=dict(width=3, color="black")), hovertemplate="%{x}: %{y:.1f} %<extra></extra>"))
    fig.update_yaxes(title_text="Anteil ohne Ausbruch (%)", range=[0, 105])
    return _base(fig)


def build_k_kurve(d: dict):
    """Grenzwert über der Form k: gemischt-geometrisch (exponentielle Dauer) und negativ binomial (feste Dauer); der gewählte Wert und die Simulation als Punkte."""
    ks = [0.1 * (10 ** (i / 12)) for i in range(0, 30)]
    exp_ = [100 * T.q_gemischt(d["R0"], k, "exp", d["I0"]) for k in ks]
    fest = [100 * T.q_gemischt(d["R0"], k, "fest", d["I0"]) for k in ks]
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=ks, y=exp_, mode="lines", name="exponentielle Dauer (gemischt-geometrisch)", line=dict(color=C.COLOR_EXP, width=3)))
    fig.add_trace(go.Scatter(x=ks, y=fest, mode="lines", name="feste Dauer (negativ binomial)", line=dict(color=C.COLOR_FEST, width=3)))
    if math.isfinite(d["k"]):
        fig.add_trace(go.Scatter(x=[d["k"]], y=[100 * d["p"]], mode="markers", name=f"Simulation (Dauer {ev.DAUER_TEXT[d['dauer']]})",
                                 marker=dict(size=13, color="black", symbol="diamond")))
    fig.update_xaxes(title_text="Form k der Ansteckungskraft (klein = ungleich)", type="log", range=[-1, math.log10(ks[-1])])
    fig.update_yaxes(title_text="Anteil ohne Ausbruch, N → ∞ (%)", range=[0, 105])
    return _base(fig)


def build_theta(d: dict):
    """Anteil ohne Ausbruch über der Schwelle θ: exakt live, exakt eingefroren (N = 10 000), Grenzwert und die Endgröße der Gleichung als senkrechte Linie."""
    xs = [z["theta"] for z in d["zeilen"]]
    fig = go.Figure()
    if any(z["live"] is not None for z in d["zeilen"]):
        fig.add_trace(go.Scatter(x=xs, y=[100 * z["live"] for z in d["zeilen"]], mode="lines+markers", name=f"exakt, N = {d['N']}", line=dict(color=C.COLOR_EXAKT, width=3)))
    if d["n10000_vorhanden"]:
        fig.add_trace(go.Scatter(x=xs, y=[100 * z["n10000"] for z in d["zeilen"]], mode="lines+markers", name=f"exakt, N = {C.N_EINGEFROREN} (eingefroren)", line=dict(color=C.COLOR_EXP, width=3)))
    fig.add_hline(y=100 * d["grenzwert"], line_dash="dot", line_color=C.COLOR_GRENZ, annotation_text="Grenzwert N → ∞", annotation_position="top left")
    z_ref = d["gleichung_n10000"] if d["gleichung_n10000"] is not None else d["gleichung"]
    if d["R0"] > 1.0 and 100 * z_ref <= C.THETA_MAX:
        fig.add_vline(x=100 * z_ref, line_dash="dash", line_color="grey", annotation_text="Endgröße der Gleichung", annotation_position="top right")
    fig.update_xaxes(title_text="Ausbruch ab θ (% von N)", range=[0, C.THETA_MAX + 1])
    fig.update_yaxes(title_text="Anteil ohne Ausbruch (%)", range=[0, 105])
    return _base(fig)


def build_guete(d: dict):
    """Güte (Wahrscheinlichkeit |z| > 3) über den Läufen je Spalte, Normalnäherung; der gewählte Wert und die Linie 0,8."""
    ns = list(range(250, 12001, 250))
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=ns, y=[T.guete_normal(d["p_a"], d["p_b"], n) for n in ns], mode="lines", name="Güte (Normalnäherung)", line=dict(color=C.COLOR_GRENZ, width=3)))
    guete = d["guete_exakt"] if d["guete_exakt"] is not None else d["guete_normal"]
    fig.add_trace(go.Scatter(x=[d["n"]], y=[guete], mode="markers", name="gewählte Läufe", marker=dict(size=13, color="black", symbol="diamond")))
    fig.add_hline(y=0.8, line_dash="dot", line_color="grey", annotation_text="Güte 0,8", annotation_position="bottom right")
    fig.update_xaxes(title_text="Läufe je Spalte", range=[0, 12000])
    fig.update_yaxes(title_text="Wahrscheinlichkeit, dass |z| > 3", range=[0, 1.02])
    return _base(fig)


def build_block_z(b: dict):
    """z-Werte der Blöcke (je n Läufe je Spalte) aus der eingefrorenen Simulation; Linien bei ±3."""
    fig = go.Figure()
    for n, zs in b["bloecke"].items():
        werte = [z for z in zs if z is not None]
        fig.add_trace(go.Scatter(x=[int(n)] * len(werte), y=werte, mode="markers", name=f"{n} Läufe", marker=dict(size=9), showlegend=False,
                                 hovertemplate=f"{n} Läufe je Spalte: z = %{{y:.1f}}<extra></extra>"))
    fig.add_hline(y=3, line_dash="dot", line_color="grey")
    fig.add_hline(y=0, line_color="lightgrey")
    fig.update_xaxes(title_text="Läufe je Spalte", type="log", range=[math.log10(800), math.log10(15000)])
    fig.update_yaxes(title_text="z-Wert des Unterschieds (k = 5 gegen ∞)", range=[-2, 12])
    return _base(fig)
