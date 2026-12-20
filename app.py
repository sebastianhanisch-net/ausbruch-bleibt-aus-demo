"""Der Ausbruch, der nicht kommt - interaktive Konzept-Demo
Sebastian Hanisch - Operations Research und Machine Learning

Modell: zeitstetiges SIR auf N gut durchmischten Agenten. Die Gleichung für den Mittelwert („Mittelfeld“) sagt bei R0 > 1 eine positive Endgröße voraus, also einen Ausbruch; in den Läufen bleibt er teils aus.
Aufbau und Regeln stehen im DEMO-PLAYBOOK.md (§2). Lauffähig mit: streamlit run app.py
"""

import math

import streamlit as st

import abb_constants as C
import abb_evaluation as ev
import abb_tabellen as TAB
import abb_visualization as V
from abb_layout import dunkles_design, kopf_css
from abb_pdf_export import erzeuge_pdf
from abb_presets import (
    bounds,
    init_session_state_defaults,
    load_permalink_settings,
    options,
    randomize_seed,
    sidebar_presets,
    sync_query_params,
)

st.set_page_config(page_title="Der Ausbruch, der nicht kommt – Sebastian Hanisch", layout="wide")


def _k_text(k: float) -> str:
    return "∞ (alle gleich)" if math.isinf(k) else ev.zahl(k)


# Fester Kopf: nur der Titel bleibt beim Scrollen oben (Stylesheet in abb_layout.py).
st.html(kopf_css(dunkles_design()))
with st.container(key="kopf"):
    st.title("🦠 Der Ausbruch, der nicht kommt")
st.markdown(
    """
**Mittelfeld** heißt hier die **Gleichung für den Mittelwert**: eine einzige Kurve für den Anteil der Angesteckten, ohne Zufall (nicht das Stellplatzfeld aus der Hof-Disposition).
Bei einer Ansteckungszahl **R0 > 1** sagt sie eine **positive Endgröße** voraus, also einen Ausbruch (ob er die gewählte Schwelle θ erreicht, hängt bei R0 nahe 1 an θ, Experiment 4). Einzelne Läufe haben aber einen Zufall, und in einem Teil von ihnen **bleibt der Ausbruch aus**:
die ersten Angesteckten geben die Krankheit nicht weiter. Wie groß dieser Teil ist, hängt an Dingen, die die Gleichung nicht kennt: **der Dauer der Ansteckung**, **der Zahl der Anfangsinfizierten**,
**der Größe N** und **der Festlegung, was „Ausbruch“ heißt**. Die Experimente unten zeigen das an einem Modell (keine Aussage über reale Seuchen); das **🔬 Experiment 1** ist zugleich die Primäransicht.
Wer zuerst ohne Fachbegriffe lesen will, öffnet **💬 In einfachen Worten**. Weitere Abschnitte: **🚧 Wo die Annahmen enden**, **⚠️ Annahmen, Grenzen und bekannte Probleme** und der Expander **📐 Mathematische Formulierung**.
"""
)

# erklaerseite:einfach:start (erzeugt von tools/set_demo_explainer.py (Website-Repo) aus tools/content/explainers/ausbruch-bleibt-aus-erklaert.json, nicht von Hand ändern)
with st.expander("💬 In einfachen Worten"):
    st.markdown(
        """
Stellen Sie sich vor, ein einziger Betrieb in einem großen Verbund ist angesteckt. Im Mittel steckt jeder Angesteckte mehr als einen weiteren an. Eine Gleichung für den Mittelwert sagt dann einen großen Ausbruch voraus. Sie kennt aber keinen Zufall. Im einzelnen Durchlauf kann der erste Angesteckte wieder genesen sein, bevor er jemanden angesteckt hat, und der Ausbruch bleibt ganz aus. Die Demo rechnet aus, wie oft das geschieht, ohne zu würfeln, und prüft es mit Läufen nach. Sie zeigt auch, dass es von der Dauer der Ansteckung abhängt: Ist sie für alle gleich lang, bleibt der Ausbruch seltener aus als bei exponentiell verteilter Dauer, also vielen kurzen und wenigen langen Dauern. Es ist ein Modell mit erfundenen Zahlen, keine Aussage über reale Seuchen.

[Ausführlich und verständlich erklärt, mit Fachteil](https://sebastianhanisch.net/ausbruch-bleibt-aus-erklaert.html)
        """
    )
# erklaerseite:einfach:end

with st.expander("So funktioniert das Modell", expanded=True):
    st.markdown(
        """
1. **Population:** N Agenten, am Anfang sind I0 infiziert, die übrigen anfällig. Jeder Infizierte steckt jeden Anfälligen mit der Rate R0/N an (gut durchmischt: jeder trifft jeden).
2. **Dauer der Ansteckung:** **exponentiell** (Mittel 1; die Genesung kann jederzeit eintreten) oder **fest** (genau 1). Auf Wunsch ist die Ansteckungskraft je Agent gamma-verteilt
   (Mittel 1; **kleines k heißt sehr ungleich**).
3. **Endgröße:** Zahl der je Infizierten, einschließlich der Anfangsinfizierten. Ein **Ausbruch** ist eine Endgröße von mindestens θ · N (θ in Prozent, Regler „Ausbruch ab“); „**kein Ausbruch**“ ist das
   Komplement, alle übrigen Läufe zählen mit (auch Läufe, die nur klein bleiben).
4. **Zwei Wege zur Wahrheit:** Die **Simulation** (Sellke-Konstruktion, ein Lauf kostet O(N)) und die **exakte Rechnung** (Zeilenrekursion über die Kette der Ereignisse; bei fester Dauer ein Dreieckssystem,
   nur eingefroren). Daneben der **Grenzwert N → ∞** aus dem Verzweigungsprozess der ersten Angesteckten.
        """
    )

st.caption("🔗 Die Adresszeile oben spiegelt Ihre aktuelle Konfiguration wider – einfach kopieren, um ein Szenario zu teilen.")

load_permalink_settings()
init_session_state_defaults()

with st.sidebar:
    sidebar_presets()  # Schnellstart oben, das aktive Preset ist hervorgehoben
    st.header("⚙️ Einstellungen")
    st.markdown("**Ausbruch (Experimente 1, 2, 4)**")
    n = st.slider("Agenten N", *bounds("n_slider"), step=100, key="n_slider", help="Größe der Population. Live höchstens 3000 (Rechenbudget); exakt live nur bis N = 1000.")
    r0 = st.slider("Ansteckungszahl R0", *bounds("r0_slider"), step=0.05, key="r0_slider", format="%.2f", help="Mittlere Zahl der Ansteckungen eines Infizierten in einer ganz anfälligen Population.")
    i0 = st.slider("Anfangsinfizierte I0", *bounds("i0_slider"), step=1, key="i0_slider", help="Wie viele Agenten zu Beginn infiziert sind.")
    dauer = st.radio("Dauer der Ansteckung", options("dauer_select"), format_func=lambda d: {"exp": "exponentiell (Mittel 1)", "fest": "fest (genau 1)"}[d], key="dauer_select", horizontal=True,
                     help="Gilt für Experiment 1 (Primäransicht), 3 und 4; Experiment 2 zeigt beide Dauern.")
    theta = st.slider("Ausbruch ab θ (% von N)", *bounds("theta_slider"), step=0.5, key="theta_slider", format="%.1f",
                      help="Ein Lauf zählt als Ausbruch, wenn die Endgröße mindestens θ · N beträgt (aufgerundet, mindestens 1 Agent).")
    laeufe = st.select_slider("Läufe", options("laeufe_select"), key="laeufe_select",
                              help="Zahl der Simulationsläufe. Das Rechenbudget begrenzt N × Läufe auf 3·10⁶ (bei Gamma-Ansteckungskraft auf ein Siebtel); die Texte nennen die gerechnete Zahl.")
    st.number_input("Zufalls-Seed", *bounds("seed_input"), key="seed_input", step=1, help="Gleiche Einstellung und gleicher Zufalls-Seed geben gleiche Läufe.")
    st.button("🎲 Neuen Zufalls-Seed würfeln", width="stretch", on_click=randomize_seed)
    st.markdown("**Ungleiche Einzelne (Experiment 3)**")
    k = st.select_slider("Form k der Ansteckungskraft", options("k_select"), format_func=_k_text, key="k_select",
                         help="Gamma-Verteilung mit Mittel 1: kleines k heißt sehr ungleich (wenige stecken viele an), k = ∞ heißt alle gleich.")
    st.markdown("**Wie viele Läufe? (Experiment 5)**")
    ka = st.select_slider("Form k, Spalte A", options("ka_select"), format_func=_k_text, key="ka_select")
    kb = st.select_slider("Form k, Spalte B", options("kb_select"), format_func=_k_text, key="kb_select")
    n5 = st.select_slider("Läufe je Spalte", options("n5_select"), key="n5_select", help="Zahl der Läufe je Spalte beim Vergleich von A gegen B (N gegen unendlich, exponentielle Dauer).")

seed = st.session_state["seed_input"]
sync_query_params({"n_slider": int(n), "r0_slider": float(r0), "i0_slider": int(i0), "dauer_select": dauer, "theta_slider": float(theta), "laeufe_select": int(laeufe),
                   "k_select": float(k), "ka_select": float(ka), "kb_select": float(kb), "n5_select": int(n5), "seed_input": int(seed)})

settings = ev.Settings(int(n), float(r0), int(i0), dauer, float(theta), int(laeufe), float(k), float(ka), float(kb), int(n5), int(seed))

# --- Experiment 1 (Primäransicht) --------------------------------------------------------------------------------------------------------

st.subheader("🔬 Experiment 1: Bleibt der Ausbruch aus?")
e1 = ev.ausbruch(settings)
m1, m2, m3 = st.columns(3)
m1.metric("Kein Ausbruch (Simulation)", ev.pct(e1["p"]), delta=f"± {ev.pct(e1['se'])} Standardfehler", delta_color="off")
m2.metric("Grenzwert N → ∞", ev.pct(e1["grenzwert"]), delta="Verzweigungsprozess", delta_color="off")
m3.metric("Exakt bei diesem N", "–" if e1["exakt"] is None else ev.pct(e1["exakt"]), delta=e1["exakt_quelle"] or "für diese Einstellung nicht berechnet", delta_color="off")
st.plotly_chart(V.build_gruppen(e1), width="stretch", key="chart_gruppen")
st.caption("Anteil der Läufe je Endgröße (Zahl der je Infizierten einschließlich der Anfangsinfizierten): links die Läufe, die klein bleiben, rechts die im Bereich der Gleichung, soweit es sie gibt.")

st.markdown("#### ❓ Kernfrage: Wie oft bleibt der Ausbruch aus, und was sagt die Gleichung?")
kind, text = ev.verdict_ausbruch(e1)
getattr(st, kind)(text)

st.markdown("**Zerlegung des Mittels:** Die Gleichung ist ein Mittelwert über zwei Sorten Läufe. Ein Anteil q^I0 bleibt klein, der Rest erreicht ungefähr die Gleichung; also liegt das **Mittel über alle Läufe** bei (1 − q^I0) · z, und die Gleichung liegt um q^I0 · z darüber.")


def _zeile(label, z):
    if z is None:
        return {"Spalte": label, "Gleichung z": "–", "Mittel aller Läufe": "–", "bedingt auf Ausbruch": "–", "(1 − q^I0) · z": "–", "Gleichung minus Mittel": "–", "q^I0 · z": "–"}
    return {"Spalte": label, "Gleichung z": ev.de(z["gleichung"], 4), "Mittel aller Läufe": ev.de(z["mittel_alle"], 4), "bedingt auf Ausbruch": "–" if z["bedingt"] is None else ev.de(z["bedingt"], 4),
            "(1 − q^I0) · z": ev.de(z["vorhersage"], 4), "Gleichung minus Mittel": ev.de(z["fehler"], 4), "q^I0 · z": ev.de(z["q_i0_z"], 4)}


zeilen = [_zeile(f"Simulation, N = {e1['N']}, {e1['R']} Läufe", e1["zerlegung_sim"]),
          _zeile(f"exakt, N = {e1['N']}", e1["zerlegung_exakt"])]
if e1["zerlegung_n10000"] is not None:
    zeilen.append(_zeile(f"exakt, N = {C.N_EINGEFROREN} (eingefroren, Ausbruch ab 10 %)", e1["zerlegung_n10000"]))
st.dataframe(zeilen, hide_index=True, width="stretch")
st.caption("Anteile von N. „Bedingt auf Ausbruch“ nutzt die Schwelle der Zeile (Simulation und exakt: Ihr θ; eingefroren: 10 %). q^I0 ist der Grenzwert der Dauer, die Sie gewählt haben.")

if st.button("📄 PDF erstellen"):
    st.session_state["pdf_bytes"] = None   # wird unten nach allen Verdikten gebaut
    st.session_state["pdf_angefordert"] = True
st.markdown("---")

# --- Experiment 2 --------------------------------------------------------------------------------------------------------------------------

st.subheader("🔬 Experiment 2: Die Dauer entscheidet")
st.caption("Benannte Falle: „(1/R0)^I0 ist die Aussterbewahrscheinlichkeit des SIR“ gilt nur für eine der beiden Dauern (und nur im Grenzwert, alle gleich ansteckend).")
e2 = ev.dauer_vergleich(settings)
st.plotly_chart(V.build_dauer(e2), width="stretch", key="chart_dauer")
kind2, text2 = ev.verdict_dauer(e2)
getattr(st, kind2)(text2)
st.markdown("---")

# --- Experiment 3 --------------------------------------------------------------------------------------------------------------------------

st.subheader("🔬 Experiment 3: Ungleiche Einzelne")
st.caption("Gamma-verteilte Ansteckungskraft (Mittel 1, Form k): bei fester Dauer ist die Nachkommenzahl negativ binomial, bei exponentieller Dauer gemischt-geometrisch (eigene Herleitung). „Superspreader“ meint hier nur diese Streuung, keine Hubs im Netz.")
e3 = ev.ungleich(settings)
st.plotly_chart(V.build_k_kurve(e3), width="stretch", key="chart_k")
kind3, text3 = ev.verdict_ungleich(e3)
getattr(st, kind3)(text3)
st.markdown("**Endgröße im Ausbruch gegen die Gleichung (eingefroren, Simulation mit der App-Zufallsquelle):**")
zeilen_k = TAB.endgroesse_k_zeilen()
st.dataframe([{"N": z["N"], "R0": ev.zahl(z["R0"]), "Dauer": ev.DAUER_TEXT[z["dauer"]], "k": "∞" if z["k"] == "inf" else ev.zahl(z["k"]), "Läufe": z["laeufe"], "Ausbrüche": z["n_ausbruch"],
               "Mittel im Ausbruch minus Gleichung": "–" if z["fehler_im_ausbruch"] is None else ev.de(z["fehler_im_ausbruch"], 4),
               "Standardfehler des Mittels": "–" if z.get("se_im_ausbruch") is None else ev.de(z["se_im_ausbruch"], 4)} for z in zeilen_k], hide_index=True, width="stretch")
st.caption("Die Tabelle zeigt, bei welchen Einstellungen die Gleichung die Endgröße im Ausbruch trifft und wann nicht: bei N = 1000 hängt der Fehler an k (deutlich bei k = 0,1; k = 5 und k = ∞ sind mit diesen Läufen nicht zu trennen). Die Zahlen sind Messungen mit dem angegebenen Standardfehler; der größte Betrag einer Tabelle ist nach oben verzerrt, weil er der größte von mehreren verrauschten Werten ist.")
st.markdown("---")

# --- Experiment 4 --------------------------------------------------------------------------------------------------------------------------

st.subheader("🔬 Experiment 4: Was heißt „kein Ausbruch“?")
e4 = ev.definition(settings)
st.plotly_chart(V.build_theta(e4), width="stretch", key="chart_theta")
kind4, text4 = ev.verdict_definition(e4)
getattr(st, kind4)(text4)
tab4 = []
for z in e4["zeilen"]:
    tab4.append({"θ (% von N)": ev.zahl(z["theta"]), f"Schwelle (Agenten) bei N = {e4['N']}": z["schwelle"],
                 f"kein Ausbruch, exakt N = {e4['N']}": "–" if z["live"] is None else ev.pct(z["live"], 2),
                 f"kein Ausbruch, exakt N = {C.N_EINGEFROREN} (eingefroren)": "–" if z["n10000"] is None else ev.pct(z["n10000"], 2)})
st.dataframe(tab4, hide_index=True, width="stretch")
absolut = [{"Schwelle c (Agenten)": a["c"], f"kein Ausbruch, exakt N = {e4['N']}": "–" if a["live"] is None else ev.pct(a["live"], 2)} for a in e4["absolut"]]
if e4["absolut_n10000"] is not None:
    for a, b in zip(absolut, e4["absolut_n10000"]):
        a[f"kein Ausbruch, exakt N = {C.N_EINGEFROREN} (eingefroren)"] = ev.pct(b["n10000"], 2)
st.dataframe(absolut, hide_index=True, width="stretch")
st.markdown("---")

# --- Experiment 5 --------------------------------------------------------------------------------------------------------------------------

st.subheader("🔬 Experiment 5: Wie viele Läufe?")
e5 = ev.laeufe_zahl(settings)
kind5, text5 = ev.verdict_laeufe(e5)
getattr(st, kind5)(text5)
if e5["brauchbar"] and e5["unterschied"] > 0:
    st.plotly_chart(V.build_guete(e5), width="stretch", key="chart_guete")
    zelle = TAB.zelle_guete(settings.r0, settings.i0)
    if zelle is not None and (settings.ka, settings.kb) == (5.0, math.inf):
        st.caption(f"Läufe je Spalte für Güte 0,8 bei diesen Grenzwerten (Normalnäherung): {round(zelle['laeufe_gueter_0_8'])}. Exakte Binomialgüte, eingefroren: "
                   + ", ".join(f"{n} Läufe: {ev.de(g, 3)}" for n, g in zelle["guete_exakt"].items()) + ".")
    bz = ev.block_z_passend(settings)
    if bz is not None:
        st.markdown(f"**Die echte Simulation (eingefroren):** N = {bz['N']}, R0 = {ev.zahl(bz['R0'])}, I0 = {bz['I0']}, je {bz['laeufe_je_spalte']} Läufe je Spalte; Anteil ohne Ausbruch k = 5: "
                    f"{ev.pct(bz['p_k5'], 2)} (± {ev.pct(bz['se_k5'], 2)}), k = ∞: {ev.pct(bz['p_unendlich'], 2)} (± {ev.pct(bz['se_unendlich'], 2)}). "
                    "Jeder Punkt unten ist ein z-Wert aus einem Block von n Läufen je Spalte.")
        st.plotly_chart(V.build_block_z(bz), width="stretch", key="chart_blockz")
    else:
        st.caption("Block-z-Werte der echten Simulation liegen nur für R0 = 1,5, I0 = 1 und k = 5 gegen ∞ vor (N = 10 000).")
st.markdown("---")

# --- PDF auf Klick ---------------------------------------------------------------------------------------------------------------------------

if st.session_state.get("pdf_angefordert"):
    st.session_state["pdf_bytes"] = erzeuge_pdf(settings, [("Experiment 1: Bleibt der Ausbruch aus?", text), ("Experiment 2: Die Dauer entscheidet", text2),
                                                           ("Experiment 3: Ungleiche Einzelne", text3), ("Experiment 4: Was heißt kein Ausbruch?", text4),
                                                           ("Experiment 5: Wie viele Läufe?", text5)])
    st.session_state["pdf_angefordert"] = False
if st.session_state.get("pdf_bytes"):
    st.download_button("⬇️ PDF herunterladen", st.session_state["pdf_bytes"], file_name="ausbruch-bleibt-aus.pdf", mime="application/pdf")

# --- Grenzen -------------------------------------------------------------------------------------------------------------------------------

st.subheader("🚧 Wo die Annahmen enden")
st.markdown(
    """
| Annahme | Was passiert, wenn sie verletzt ist |
|---|---|
| **Gut durchmischt:** jeder trifft jeden mit gleicher Rate | Mit Raum oder Netz ändern sich Schwelle und Endgröße; das zeigt diese Demo nicht. |
| **Alle gleich anfällig** | Heterogene Anfälligkeit ist nicht Teil des Modells; ihr Einfluss auf die Endgröße ist hier nicht gemessen. |
| **Grenzwert N → ∞** gilt nur für N groß gegen I0 | Bei I0 = 5, R0 = 1,5 liegt der exakte Anteil über dem Grenzwert (N = 1000: 14,41 %, N = 500: 14,88 %; Experiment 1, Preset „Fünf Anfangsinfizierte“ mit N = 500). |
| **Dauer exponentiell oder fest** | Andere Dauer-Verteilungen und Dauern dazwischen sind nicht gemessen. |
| **Ausbruch ab θ · N** ist eine Festlegung | Der Anteil „kein Ausbruch“ hängt an θ, bei R0 nahe 1 stark (Experiment 4). |
| **Eine Gleichung für den Mittelwert** | Bedingt auf Ausbruch liegt sie in der Messung dieser Demo bei N = 10 000 für R0 von 1,5 bis 5 innerhalb von 0,001, nicht für R0 = 1,1 (Fehler siehe Tabelle der Zerlegung); der Mittelwert über alle Läufe liegt um q^I0 · z darunter. |
"""
)
st.markdown("---")

with st.expander("📐 Mathematische Formulierung"):
    # erklaerseite:lesehilfe:start (erzeugt von tools/set_demo_explainer.py (Website-Repo) aus tools/content/explainers/ausbruch-bleibt-aus-erklaert.json, nicht von Hand ändern)
    st.markdown(
        r"""
**Lesehilfe.** Gegeben sind $N$, $I_0$, $R_0$, die Dauer der Ansteckung und eine Ausbruchsschwelle $\theta$; gesucht sind die Verteilung der Endgröße und der Anteil der Läufe, in denen der Ausbruch ausbleibt.

| Symbol | Bedeutung |
|---|---|
| $N$, $I_0$ | Zahl der Agenten, Zahl der Anfangsinfizierten |
| $R_0$ | Ansteckungszahl: Rate $R_0/N$ je Paar (infiziert, anfällig), Dauer mit Mittel 1 |
| $z$ | Endgröße der Gleichung als Anteil von $N$ |
| $\theta$ | Ausbruch, wenn die Endgröße mindestens $\theta N$ beträgt |
| $q$ | Aussterbewahrscheinlichkeit eines Verzweigungsprozesses (ein Anfangsinfizierter), $N \to \infty$ |
| $G(s)$ | erzeugende Funktion der Nachkommenzahl, $q$ ist die kleinste Lösung von $G(q) = q$ |
| $\nu$, $k$ | Ansteckungskraft, gamma-verteilt mit Mittel 1 und Form $k$ (klein = ungleich) |
| $z_\alpha$, $z_\beta$ | Quantile der Normalverteilung für Test und Güte |

[Schritt für Schritt erklärt, mit Herleitung und Literatur](https://sebastianhanisch.net/ausbruch-bleibt-aus-erklaert.html#fachleute)
        """
    )
    # erklaerseite:lesehilfe:end
    st.markdown(
        r"""
**Gleichung für den Mittelwert** (Endgröße als Anteil, Anfangsanteil $I_0/N$):
$$z = 1 - \left(1 - \tfrac{I_0}{N}\right) e^{-R_0 z},$$
sie hat für $R_0 > 1$ eine Lösung $z > 0$ (eine positive Endgröße; ob sie die Schwelle $\theta N$ erreicht, hängt bei $R_0$ nahe 1 an $\theta$) und kennt weder die Dauer noch den Zufall.

**Grenzwert** $N \to \infty$: die ersten Angesteckten bilden einen Verzweigungsprozess, $I_0$ unabhängige Äste sterben mit $q^{I_0}$ aus. Exponentielle Dauer, alle gleich: geometrische Nachkommenzahl,
$G(s) = \dfrac{1}{1 + R_0 (1 - s)}$, also $q = 1/R_0$. Feste Dauer, alle gleich: Poisson, $G(s) = e^{R_0 (s - 1)}$, $q$ löst $q = e^{R_0 (q - 1)}$ (kleiner als $1/R_0$).
Gamma-Kraft, feste Dauer: negativ binomial, $G(s) = \left(1 + R_0 (1-s)/k\right)^{-k}$. Gamma-Kraft, exponentielle Dauer: gemischt-geometrisch,
$G(s) = \int_0^\infty e^{-t} \left(1 + t R_0 (1-s)/k\right)^{-k} dt$ (eigene Herleitung).

**Zerlegung des Mittels.** Ein Anteil $q^{I_0}$ der Läufe bleibt klein, der Rest erreicht ungefähr $z$: Mittel über alle Läufe $\approx (1 - q^{I_0})\, z$, Fehler der Gleichung $\approx q^{I_0} z$.

**Exakt, exponentielle Dauer:** Kette der Ereignisse $(S, I)$; nächstes Ereignis ist eine Ansteckung mit $p = a/(a+1)$, $a = R_0 S/N$, sonst eine Genesung (Zeilenrekursion). Bei fester Dauer ein Dreieckssystem aus der Laplace-Transformierten der Dauer (nur eingefroren).

**Simulation (Sellke 1983).** Anfällige tragen Exp(1)-Schwellen $Q_{(i)} = \sum_{l \le i} E_l/(N_t - l + 1)$, $N_t = N - I_0$; die Endgröße ist das kleinste $m \ge I_0$ mit $Q_{(m - I_0 + 1)} > \tfrac{R_0}{N} \sum_{j \le m} L_j$ (Last $L_j = \nu_j D_j$), sonst $N$.

**Läufezahl.** Zwei Anteile $p_1, p_2$ mit je $n$ Läufen, Test $|z| > z_\alpha$ mit gepoolter Varianz; Güte $1 - \beta$ bei $n = \left(\dfrac{z_\alpha \sqrt{2 \bar p (1 - \bar p)} + z_\beta \sqrt{p_1 (1-p_1) + p_2 (1-p_2)}}{|p_1 - p_2|}\right)^2$.

**Literatur:** Britton und Pardoux, *Stochastic epidemics in a homogeneous community* ([arXiv 1808.05350](https://arxiv.org/abs/1808.05350), Teil I von Lecture Notes in Mathematics 2255, Springer 2019): Verzweigungsnäherung (Abschnitt 1.2), Dreieckssystem (Satz 3.1.2, dort mit Verweis auf Ball 1986)
und Sellke-Konstruktion (Abschnitt 3.2, nach Sellke 1983). Lloyd-Smith, Schreiber, Kopp und Getz (2005, *Nature* 438, 355–359): negativ binomiale Nachkommenzahl bei gamma-verteilter erwarteter Nachkommenzahl. Ball 1986 und Sellke 1983 sind nur nach Britton und Pardoux zitiert, nicht selbst gelesen.
        """
    )

with st.expander("⚠️ Annahmen, Grenzen und bekannte Probleme"):
    st.markdown(
        """
**Annahmen:** gut durchmischte Population, alle gleich anfällig, Dauer der Ansteckung exponentiell oder fest, Ansteckungskraft gleich oder gamma-verteilt; die Aussagen gelten für dieses Modell, nicht für reale Seuchen.

**Grenzen:** Jede Zahl der Texte nennt N, R0, I0, Dauer, θ und die Zahl der Läufe. Der Grenzwert (1/R0)^I0 gilt nur für exponentielle Dauer, alle gleich ansteckend und N gegen unendlich.
Die exakte Rechnung liegt live nur für exponentielle Dauer bis N = 1000 vor, für feste Dauer nur eingefroren bei N = 1000 (fünf Zellen), für N = 10 000 nur eingefroren.

**Bekannte Probleme und Unsicherheiten:** Das Rechenbudget (N × Läufe ≤ 3·10⁶) ist eine Annahme über die Cloud (lokale Wanduhr mal 3 bis 5), keine Messung dort. Die Läufezahl der eingefrorenen Simulationen ist klein
(Tabelle in Experiment 3: 10 000 Läufe bei N = 1000, 6000 bei N = 10 000); ihre Zahlen sind Messungen mit Standardfehler, keine exakten Werte. Der Abstand des exakten Anteils zum Grenzwert nimmt mit N nicht
monoton ab (bei R0 = 2, I0 = 1, θ = 10 % wechselt er zwischen N = 50 und N = 100 das Vorzeichen); die Ursache ist nicht untersucht.
        """
    )

st.markdown("---")
st.caption(
    "Diese Demo ist Teil des Portfolios von [Sebastian Hanisch](https://sebastianhanisch.net) – "
    "Operations Research und Machine Learning ([Über mich](https://sebastianhanisch.net/ueber-mich.html)). "
    "Mehr zu den Demos: [Interaktive Demos](https://sebastianhanisch.net/demos.html)."
)
