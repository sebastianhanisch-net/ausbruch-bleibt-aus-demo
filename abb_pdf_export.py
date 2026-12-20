"""PDF-Export (fpdf2): Einstellungen und die fünf Verdikte auf einer Seite. Erst auf Klick erzeugt (die App ruft `erzeuge_pdf` nur dann)."""

from fpdf import FPDF

import abb_evaluation as ev

# Die eingebauten PDF-Schriften kennen nur Latin-1: Zeichen außerhalb werden durch Ersatzschreibweisen ersetzt.
_ERSATZ = {"→": "->", "≥": ">=", "≤": "<=", "θ": "Theta", "∞": "unendlich", "−": "-", "–": "-", "—": "-", "‑": "-", "·": "*", "×": "x", "⁶": "^6", "∈": "in",
           "„": '"', "“": '"', "”": '"', "’": "'", "±": "+-", "²": "^2", "³": "^3", "…": "...", "≈": "~", "⁻": "-", "¹": "^1", "⁰": "^0", "²": "^2"}


def latin1(text: str) -> str:
    for a, b in _ERSATZ.items():
        text = text.replace(a, b)
    text = text.replace("**", "")
    return text.encode("latin-1", errors="replace").decode("latin-1")


def erzeuge_pdf(settings: ev.Settings, verdikte: list[tuple[str, str]]) -> bytes:
    """Eine Seite: Titel, Einstellungen, je Experiment die Verdikt-Zeile (Titel, Text)."""
    pdf = FPDF()
    pdf.set_auto_page_break(auto=True, margin=15)
    pdf.add_page()
    pdf.set_font("Helvetica", "B", 15)
    pdf.cell(0, 9, latin1("Der Ausbruch, der nicht kommt"), new_x="LMARGIN", new_y="NEXT")
    pdf.set_font("Helvetica", "", 9)
    s = settings
    k_text = "unendlich" if s.k == float("inf") else f"{s.k:g}"
    pdf.multi_cell(0, 5, latin1(
        f"Einstellungen: N = {s.n}, R0 = {s.r0:g}, I0 = {s.i0}, Dauer {ev.DAUER_TEXT[s.dauer]}, Ausbruch ab {s.theta:g} % von N, Läufe {s.laeufe}, Form k = {k_text}, "
        f"Zufalls-Seed {s.seed}."), new_x="LMARGIN", new_y="NEXT")
    pdf.ln(2)
    for titel, text in verdikte:
        pdf.set_font("Helvetica", "B", 10)
        pdf.multi_cell(0, 5.5, latin1(titel), new_x="LMARGIN", new_y="NEXT")
        pdf.set_font("Helvetica", "", 9)
        pdf.multi_cell(0, 4.8, latin1(text), new_x="LMARGIN", new_y="NEXT")
        pdf.ln(1.5)
    pdf.set_font("Helvetica", "I", 8)
    pdf.multi_cell(0, 4, latin1("Modell, keine Aussage über reale Seuchen. Sebastian Hanisch - Operations Research und Machine Learning."), new_x="LMARGIN", new_y="NEXT")
    return bytes(pdf.output())
