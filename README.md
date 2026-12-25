# Der Ausbruch, der nicht kommt – Streamlit-Demo

**[→ Demo live ausprobieren](https://sebastianhanisch-ausbruch-bleibt-aus-demo.streamlit.app/)**

Zweite Demo der Reihe **mittelfeld** („Mittelfeld gegen Agenten“) in der „Konzepte“-Reihe für die Website „Sebastian Hanisch – Operations Research und Machine Learning“.
**„Mittelfeld“ heißt hier die Gleichung für den Mittelwert**: eine einzige Kurve für den Anteil der Angesteckten, ohne Zufall (nicht das Stellplatzfeld aus `hof-disposition-erklaert`).
Die Demo zeigt an einem Ansteckungsmodell auf N gut durchmischten Agenten, was diese eine Kurve nicht kennt: Bei einer Ansteckungszahl R0 über 1 sagt sie eine positive Endgröße voraus; ob das nach der gewählten Schwelle ein „Ausbruch“ ist, hängt bei R0 nahe 1 an der Schwelle θ (Experiment 4). In einzelnen Läufen
bleibt er aber oft aus, und wie oft, hängt an der Dauer der Ansteckung, an der Zahl der Anfangsinfizierten, an N und an der Festlegung, was „Ausbruch“ heißen soll.
Das ist ein Modell, keine Aussage über reale Seuchen.

Die Demo schließt an die Frage an, wie gut die Gleichung das Mittel der Läufe trifft: sie trifft es bei großem N und R0 deutlich über 1, wenn der Ausbruch kommt (Abstand unter 0,001 bei N = 10 000 und R0 = 1,5 bis 5, nicht bei R0 = 1,1; bei N = 1000 ist der Abstand größer), und sie trifft es nicht, wenn man alle Läufe mittelt.
Die Verzweigungsbäume des Anfangs untersucht `galton-watson-demo` (dort ist die Kinderzahl-Verteilung die Eingabe, etwa Poisson(2) mit Aussterbewahrscheinlichkeit 0,2032, und geometrisch mit Mittel 1,2 mit 5/6).
Hier kommt die Kinderzahl **aus der Zeit**: zwei Uhren (Ansteckung und Genesung) geben eine geometrische, eine feste Dauer eine Poisson-Kinderzahl; dazu kommen mehrere Anfangsinfizierte, endliches N exakt,
die Ausbruchsschwelle, die Zerlegung des Mittels, ungleich ansteckende Agenten (Gamma-Mischung) und die Frage, wie viele Läufe man braucht. `zaehldaten-demo` zeigt die negativ binomiale Verteilung als
Poisson-Gamma-Mischung der Zählrate; hier ist sie nur für die feste Dauer richtig (Experiment 3). „Superspreader“ meint in `kaskaden-demo` Hubs im Netz; hier gibt es kein Netz, nur eine gamma-verteilte Ansteckungskraft.

## Warum dieses Problem

Eine Gleichung für den Mittelwert ist bequem und stimmt oft. Sie versteckt aber, dass es in einem Teil der Läufe gar keinen Ausbruch gibt: die ersten Angesteckten geben die Krankheit nicht weiter.
Die Kernfrage der Demo: **Wie oft bleibt der Ausbruch aus, was sagt die Gleichung dazu, und wovon hängt es ab?**

## Modell

Zeitstetiges SIR auf N Agenten, I0 sind am Anfang infiziert. Jeder Infizierte steckt jeden Anfälligen mit der Rate R0/N an. Die Dauer der Ansteckung ist **exponentiell** (Mittel 1) oder **fest** (genau 1);
wahlweise hat jeder Agent eine gamma-verteilte Ansteckungskraft (Mittel 1, Form k; kleines k heißt sehr ungleich, k = ∞ heißt alle gleich). Die **Endgröße** ist die Zahl der je Infizierten einschließlich der Anfangsinfizierten.
Ein **Ausbruch** ist eine Endgröße von mindestens θ · N (Regler „Ausbruch ab“, 0,5 bis 30 %, voreingestellt 10 %); **„kein Ausbruch“ ist das Komplement**, alle Läufe zählen mit, auch die, die nur klein bleiben.

Die Gleichung für den Mittelwert lautet z = 1 − (1 − I0/N) · exp(−R0 · z), z ist die Endgröße als Anteil von N. Sie kennt weder die Dauer noch den Zufall.
Der Grenzwert N → ∞ kommt aus dem Verzweigungsprozess der ersten Angesteckten: bei exponentieller Dauer und gleich ansteckenden Agenten ist die Kinderzahl geometrisch und q = 1/R0, bei fester Dauer Poisson und q löst q = exp(R0 (q − 1));
mit Gamma-Kraft ist es bei fester Dauer negativ binomial, bei exponentieller Dauer gemischt-geometrisch (eigene Herleitung); I0 Äste geben q^I0. Alle Formeln stehen im 📐-Expander der App.

## Methodik

- **Simulation:** Sellke-Konstruktion (geordnete Exp(1)-Schwellen gegen die kumulierte Last), O(N) je Lauf, trägt beide Dauern und die Gamma-Kraft; Zufallsquelle SplitMix64 als Zähler-Fassung ohne Zustand (`abb_block.py`), plattformfest.
- **Exakt:** für exponentielle Dauer die Zeilenrekursion der Kette (S, I) in reinem Python (live bis N = 1000); für feste Dauer ein Dreieckssystem aus der Laplace-Transformierten der Dauer (Dezimalzahlen mit 900 Stellen), nur eingefroren (N = 1000, fünf Zellen), ebenso N = 10 000.
- **Grenzwert:** Fixpunkt der erzeugenden Funktion, bei Gamma-Kraft mit Gauß-Legendre-Quadratur.
- **Läufezahl:** Zwei-Stichproben-z-Test mit |z| > 3; Güte in Normalnäherung (live) und durch exakte Aufzählung der Binomialzahlen (live bis 2000 Läufe, sonst eingefroren).
- **Rechenbudget:** N × Läufe ≤ 3·10⁶, bei Gamma-Kraft durch 7 geteilt; die Texte nennen die gerechnete Läufezahl.
- **Literatur:** Britton und Pardoux, *Stochastic epidemics in a homogeneous community* ([arXiv 1808.05350](https://arxiv.org/abs/1808.05350); Teil I des Bandes *Stochastic Epidemic Models with Inference*, Lecture Notes in Mathematics 2255, Springer 2019): Verzweigungsnäherung des Anfangs (Abschnitt 1.2), Rekursion für die exakte Endgröße (Satz 3.1.2, dort mit Verweis auf Ball 1986) und Sellke-Konstruktion (Abschnitt 3.2, nach Sellke 1983).
  Lloyd-Smith, Schreiber, Kopp und Getz (2005, *Nature* 438, 355–359, [Volltext](https://pmc.ncbi.nlm.nih.gov/articles/PMC7094981/)): eine gamma-verteilte erwartete Nachkommenzahl gibt eine negativ binomiale Kinderzahl (mit k = 1 geometrisch, mit k → ∞ Poisson). In der Demo ist das der Fall fester Dauer.
  Ball 1986 und Sellke 1983 sind nur nach Britton und Pardoux zitiert, nicht selbst gelesen.
- **Eingefroren** (`abb_tabellen.json`, Erzeuger `tools/abb_make_tables.py`, Prüfung mit `--check`) ist, was live zu lange dauert.

## Befunde (gemessen, keine Behauptungen)

Alle Zahlen: Modell dieser Demo, θ = 10 % von N, Dauer exponentiell und gleich ansteckend, wo nichts anderes steht. „Exakt“ heißt Zeilenrekursion, „Läufe“ heißen Simulation mit dem Zufalls-Seed `0x5BE0CD19137E2179`
(je Zelle abgeleitet; Messung dieser README). Jede Zeile hat ihren Test in `tests/test_claims.py`.

| Frage | Befund | Test |
|---|---|---|
| Wie oft bleibt der Ausbruch aus (Dauer exponentiell, N = 10 000, I0 = 1)? | exakt 66,73 % / 50,02 % / 33,34 % für R0 = 1,5 / 2 / 3; Grenzwert 1/R0 = 66,67 % / 50,00 % / 33,33 % | `test_exakt_n10000_gegen_grenzwert` |
| Dasselbe mit fünf Anfangsinfizierten (N = 10 000)? | exakt 13,28 % / 3,14 % / 0,41 %; Grenzwert (1/R0)^5 = 13,17 % / 3,12 % / 0,41 % | `test_exakt_n10000_gegen_grenzwert` |
| Trifft der Grenzwert bei N = 1000 (I0 = 1)? | exakt 67,32 % / 50,21 % / 33,41 % für R0 = 1,5 / 2 / 3: bis 0,65 Prozentpunkte über dem Grenzwert | `test_exakt_n1000_gegen_grenzwert` |
| Und bei N = 1000 mit I0 = 5? | **nein, nicht bei R0 = 1,5:** exakt 14,41 % gegen Grenzwert 13,17 %, 1,2 Prozentpunkte; R0 = 2: 3,29 % gegen 3,12 %; der Grenzwert braucht N groß gegen I0 | `test_gegenprobe_grenzwert_bei_fuenf_anfangsinfizierten` |
| Wie oft bleibt er bei fester Dauer aus (N → ∞)? | 20,32 % (R0 = 2) und 5,95 % (R0 = 3) gegen 50,00 % und 33,33 % bei exponentieller Dauer; die Faustregel (1/R0)^I0 gilt nur für die exponentielle Dauer | `test_feste_dauer_grenzwerte` |
| Feste Dauer exakt bei N = 1000 (I0 = 1)? | 42,23 % / 20,44 % / 5,98 % für R0 = 1,5 / 2 / 3; I0 = 5: 1,48 % und 0,04 % für R0 = 1,5 und 2 | `test_feste_dauer_exakt_n1000` |
| Ungleiche Ansteckungskraft (R0 = 3, k = 1, N → ∞)? | exponentielle Dauer 52,90 % (gemischt-geometrisch), feste Dauer 33,33 % (negativ binomial); bei exponentieller Dauer liegt die negativ binomiale Zahl um 19,6 Prozentpunkte daneben | `test_gamma_grenzwerte` |
| Gamma bei N = 10 000, 6000 Läufe, R0 = 3, k = 1, exponentielle Dauer | 53,63 % ± 0,64 % ohne Ausbruch gegen den Grenzwert 52,90 %; die negativ binomiale Zahl 33,33 % läge mehr als 10 Standardfehler daneben | `test_gamma_simulation_gegen_grenzwert` |
| Zerlegung des Mittels (N = 10 000, R0 = 2, I0 = 1) | Gleichung z = 0,7968; Mittel über alle Läufe 0,3983, also 0,3986 darunter (aus den ungerundeten Werten; q^I0 · z = 0,3984); bedingt auf Ausbruch liegt sie bei R0 = 1,5 bis 5 innerhalb von 0,001 (Betrag des Abstands), bei R0 = 1,1 nicht (+0,0132); bei N = 1000 ist der Abstand größer | `test_zerlegung_des_mittels` |
| Was heißt „kein Ausbruch“ (R0 = 1,1, N = 10 000, I0 = 1)? | 87,0 % bei θ = 0,5 % bis 92,5 % bei θ = 10 % und 99,98 % bei θ = 30 %; Grenzwert 90,9 %; ab θ = 20 % liegt θ über der Endgröße der Gleichung (0,177) | `test_schwelle_r0_1_1` |
| Und bei R0 = 2 (N = 1000, I0 = 1)? | 49,08 % / 50,04 % / 50,20 % / 50,21 % für θ = 1 / 2 / 5 / 10 %; bei N = 10 000 schon ab θ = 1 % gleich (50,02 %) | `test_schwelle_r0_2` |
| Endgröße im Ausbruch gegen die Gleichung (N = 1000, R0 = 2, 10 000 Läufe) | Mittel der Endgröße im Ausbruch minus Gleichung bei k = 0,1 / 0,5 / 1 / 5 / ∞: -0,0614 / -0,0085 / -0,0039 / -0,0024 / -0,0013 (Anteil von N; Standardfehler 0,0071 / 0,0013 / 0,0007 / 0,0005 / 0,0004); die Reihenfolge nach k ist gemessen, k = 5 und k = ∞ sind mit diesen Läufen nicht zu trennen; die Endgröße im Ausbruch hängt bei N = 1000 an k, bei k = 0,1 liegt sie etwa 0,05 von N unter der Gleichung (Messung -0,0614 ± 0,0071, eine unabhängige Prüfung mit 100.000 Läufen fand -0,0521 ± 0,0020) | `test_endgroesse_haengt_bei_n1000_an_k` |
| Dasselbe bei N = 10 000 | größter Betrag 0,0050 (R0 = 2, k = 0,1: 447 Ausbrüche, Standardfehler 0,0016, also 3,2 Standardfehler); das ist der größte von sieben verrauschten Werten (so viele Zeilen hat die Tabelle für N = 10 000) und damit nach oben verzerrt (eine unabhängige Prüfung mit 150.000 Läufen fand -0,0019 ± 0,0003); bei k ≥ 1 und R0 ≥ 2 höchstens 0,0001 gemessen, im Rahmen des Standardfehlers (der exakte Wert für k = ∞ und R0 = 2 ist -0,0002); es bleibt eine kleine, bei k = 0,1 erkennbare Abweichung unter der Gleichung | `test_endgroesse_n10000` |
| Wie viele Läufe trennen k = 5 von k = ∞ (R0 = 1,5, I0 = 1, N → ∞)? | die Theorie trennt sofort (70,65 % gegen 66,67 %); für Güte 0,8 bei \|z\| > 3 etwa 4002 Läufe je Spalte; bei 3000 Läufen ist die exakte Güte 0,63; je nach R0 und I0 (fünf Zellen) 3309 bis 13 343 | `test_laeufe_fuer_gueter` |
| Block-z der echten Simulation (N = 10 000, R0 = 1,5, I0 = 1, 12 000 Läufe je Spalte) | Anteil ohne Ausbruch 71,35 % gegen 66,27 % (k = 5 gegen ∞); Unterschied 5,08 Prozentpunkte ± 0,60 gegen 3,98 nach den Grenzwerten, also 1,8 Standardfehler über der Theorie (mit Zufall verträglich). Blöcke von n Läufen je Spalte: \|z\| > 3 in 4 von 4 Blöcken zu je 3000 Läufen (Güte laut Formel 0,63) und in 3 von 12 Blöcken zu je 1000 Läufen (Güte 0,14); beides ist mit dem Zufall verträglich (4 von 4 bei Güte 0,63 hätte bei unabhängigen Blöcken die Wahrscheinlichkeit 0,16); es ist eine einzelne Reihe, die Blöcke stammen aus denselben 12.000 Läufen und sind keine unabhängigen Messungen | `test_block_z` |

## Ehrliche Grenzen

- Die Gleichung für den Mittelwert und der Grenzwert gelten für **dieses** Modell (gut durchmischt, alle gleich anfällig); Raum, Netz und ungleiche Anfälligkeit zeigt die Demo nicht, ihr Einfluss ist nicht gemessen.
- Der Grenzwert (1/R0)^I0 gilt nur für exponentielle Dauer, gleich ansteckende Agenten und N groß gegen I0 (Gegenprobe: N = 1000, R0 = 1,5, I0 = 5).
- „Kein Ausbruch“ ist eine Festlegung der Schwelle θ; bei R0 nahe 1 hängt der Anteil stark daran, bei R0 ≥ 2 und N = 10 000 ab θ = 1 % nicht mehr.
- Die Endgröße im Ausbruch hängt bei N = 1000 an k; dass die Gleichung sie unabhängig von k trifft, gilt in der Messung bei N = 10 000 und R0 ≥ 2 bis auf eine kleine Abweichung bei k = 0,1, und bei k = 0,1 wegen weniger Ausbrüche nur mit großer Streuung (der größte Betrag der Tabelle ist der größte von sieben verrauschten Werten, also nach oben verzerrt).
- Der Abstand des exakten Anteils zum Grenzwert nimmt mit N nicht monoton ab (R0 = 2, I0 = 1: bei N = 50 liegt der exakte Wert unter, ab N = 100 über dem Grenzwert); die Ursache ist nicht untersucht.
- Das Rechenbudget (N × Läufe ≤ 3·10⁶) ist eine Annahme über die Cloud (lokale Wanduhr mal 3 bis 5), nicht dort gemessen.
- Die Simulationszahlen der eingefrorenen Tabellen sind einzelne Messreihen mit Standardfehler; Läufe sind Zufall.
- Das Dreieckssystem für feste Dauer ist die Rekursion aus Britton und Pardoux (Satz 3.1.2), hier für I0 Anfangsinfizierte geschrieben. Dort heißt sie ab etwa N = 40 numerisch instabil; die Demo rechnet deshalb mit 900 Dezimalstellen und prüft die Rechnung gegen die Reed-Frost-Kette und die Graphenaufzählung. Die gemischt-geometrische Zahl ist eigene Herleitung, mit Quadratur, `scipy.integrate.quad` und dem Exponentialintegral bestätigt.

## Verifikation

- **Kern gegen Handrechnung:** exakte Verteilung bei N = 3, R0 = 2, I0 = 1 (3/7, 36/175, 64/175), q = 1/R0 (Irrfahrt mit Randabsorption in Brüchen), Poisson-Fixpunkt, Läufezahl (`tests/test_algorithm.py`).
- **Orakel (`tests/test_oracle_ausbruch.py`):** Zeilenrekursion gegen Pfadaufzählung in Brüchen (N ≤ 12) und gegen das Dreieckssystem; Reed-Frost-Kette gegen die Aufzählung aller gerichteten Graphen (N = 3, 4) und gegen das Dreieckssystem für feste Dauer; die Simulation gegen die exakte Verteilung (Chi-Quadrat, Bins ab I0, auch feste Dauer mit I0 = 2 und 5; eine Statistik `nan` zählt als Fehler) und gegen eine Uhren-Simulation und eine zweite, skalare Umsetzung; Quadratur gegen Simpson, `scipy.integrate.quad` und das Exponentialintegral; Läufezahl gegen die Doppelschleife.
- **Zufallsquelle (`tests/test_block.py`):** Zählerfassung gleich der skalaren Folge, Funktionen gegen `exact_log` und `exact_cos`, Kopie der Vorlage.
- **Eingefrorene Tabellen (`tests/test_tabellen.py`):** Summen, Aufbau, Abgleich mit Simulation und Grenzwerten, Neuberechnung der billigen Teile durch den Erzeuger.
- **Randfälle, Verdikte, Presets, Oberfläche, Layout, Footer, Laufzeit-Importe:** `tests/test_edge_cases.py`, `tests/test_verdicts.py`, `tests/test_presets.py`, `tests/test_app.py`, `tests/test_layout.py`, `tests/test_footer.py`, `tests/test_runtime_imports.py`.
- **Zahlen der README:** `tests/test_claims.py` rechnet jede Zeile der Befunde nach.
- **Testzahl:** 238 Tests (`pytest --collect-only -q tests`).

## Dateistruktur

| Datei | Zweck |
|---|---|
| `.github/workflows/tests.yml` | CI: Push, Pull Request, wöchentlicher Canary |
| `.gitignore` | venv, Caches, Streamlit-Secrets |
| `.streamlit/config.toml` | Streamlit-Einstellungen (keine Nutzungsstatistik) |
| `abb_block.py` | Zähler-Fassung von SplitMix64, plattformfeste log, exp, cos, Gamma-Ziehung |
| `abb_constants.py` | Regler-Grenzen, feste Annahmen, Rechenbudget, Farben, Presets |
| `abb_evaluation.py` | Experimente und Verdikte (reine Funktionen) |
| `abb_exakt.py` | Exakte Verteilung der Endgröße (Zeilenrekursion, reines Python) |
| `abb_layout.py` | Fester Kopf (Stylesheet) |
| `abb_pdf_export.py` | PDF-Bericht (nur auf Klick) |
| `abb_presets.py` | Permalink (Begrenzen, Einrasten), Presets (Schnellstart in der Seitenleiste), Zufalls-Seed-Button |
| `abb_rng.py` | SplitMix64 und plattformfeste `exact_log` (Kopie der Vorlage) |
| `abb_sellke.py` | Simulation der Endgröße (Sellke-Konstruktion) |
| `abb_tabellen.json` | Eingefrorene Tabellen (Erzeuger: `tools/abb_make_tables.py`) |
| `abb_tabellen.py` | Zugriff auf die Tabellen |
| `abb_theorie.py` | Gleichung, Grenzwerte, Gamma-Mischung, Läufezahl |
| `abb_visualization.py` | Plotly-Abbildungen (Achsen gesperrt) |
| `app.py` | Streamlit-App |
| `requirements-dev.txt` | Laufzeit plus pytest und scipy (nur Tests und Erzeuger) |
| `requirements.txt` | Laufzeit-Bibliotheken (ungepinnt) |
| `tools/abb_make_tables.py` | Erzeuger und Prüfer der eingefrorenen Tabellen (`--erzeugen`, `--check`) |
| `tests/` | Referenzen, Orakel, Handwerte, Tabellen, Randfälle, Verdikte, Presets, Layout, AppTest, Footer, Laufzeit-Importe, README-Zahlen |

## Bewusst nicht umgesetzt

- Raum und Netz (ändern Schwelle und Endgröße), ungleiche Anfälligkeit, andere Dauer-Verteilungen (Gamma, Erlang): nicht Teil dieses Modells.
- Der kritische Fall R0 = 1 und R0 unter 1 als Hauptthema: die Regler reichen bis R0 = 0,8, das Verdikt sagt dort nur, dass beide Modelle aussterben.
- N über 3000 live und die exakte Rechnung für feste Dauer live: zu langsam, daher eingefroren.
- Aussagen über reale Seuchen.

## Lokal ausführen

```bash
python3 -m venv venv
source venv/bin/activate          # Windows: venv\Scripts\activate

pip install -r requirements.txt
streamlit run app.py --server.port 9651
```

## Tests ausführen

```bash
pip install -r requirements-dev.txt
pytest tests/ -v
```

Die Tabellen prüft `python tools/abb_make_tables.py --check` (rechnet den billigen Teil neu), `--check --voll` alle Teile (etwa zwanzig Minuten).

Gebaut mit Streamlit, Plotly, NumPy und fpdf2.

---

Diese Demo ist Teil des Portfolios von [Sebastian Hanisch](https://sebastianhanisch.net) – Operations Research und Machine Learning ([Über mich](https://sebastianhanisch.net/ueber-mich.html)). Mehr zu den Demos: [Interaktive Demos](https://sebastianhanisch.net/demos.html).
