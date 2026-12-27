# MAP-Elites – nicht die eine beste Lösung, sondern die beste je Verhalten (Streamlit-Demo)

**[→ Demo live ausprobieren](https://sebastianhanisch-map-elites-demo.streamlit.app/)**

---

Interaktive Demo zu **MAP-Elites und Qualität-Vielfalt-Kennzahlen**. **Fünftes Stück der Konzepte-Linie „Novelty Search und Quality-Diversity“** im Portfolio von
[Sebastian Hanisch](https://sebastianhanisch.net) (Operations Research und Machine Learning): ein Verfahren, ein wachsendes Beispiel, jedes Folgestück hebt genau eine Annahme auf.

Derselbe Hof-Roboter und dasselbe täuschende Labyrinth wie in [`deception-maze-demo`](https://github.com/sebastian-hanisch/deception-maze-demo) (Stück 1), [`novelty-search-demo`](https://github.com/sebastian-hanisch/novelty-search-demo) (Stück 2),
[`behavior-space-demo`](https://github.com/sebastian-hanisch/behavior-space-demo) (Stück 3) und [`novelty-objective-demo`](https://github.com/sebastian-hanisch/novelty-objective-demo) (Stück 4). Bisher suchte jedes Verfahren **eine** Fahrt zum Ziel;
**MAP-Elites** sammelt ein **Archiv**: je Zelle des Verhaltensraums (Endposition) die Fahrt mit der höchsten **Qualität** (Direktheit). Das Stück misst, was das **bringt** (Qualität je Zelle) und was es **kostet** (Weg zum Ziel auf der Schlangenlinie), mit den
Kennzahlen **Abdeckung**, **QD-Score** und **beste Qualität**, gegen Zufallsprobieren, Novelty-Suche und Fitness-Suche bei gleichem Budget.

## Kernfrage

Was gewinnt man mit einem Archiv der besten Fahrt je Ort, und was verliert man beim Weg zum Ziel?

## Modell und Methodik

- **Labyrinth, Roboter** (`me_maze.py`, `me_robot.py`): unverändert aus Stück 1 bis 4. 24 × 24 Zellen, Start (3.5, 3.5), Ziel (3.5, 20.5); Stufe 3 eine Querwand mit Öffnung rechts (Falle 9 Zellen vor dem Ziel), Stufe 4 drei Wände. Feste Steuerfolge aus 140 Befehlen
  (im Langlauf 300), kein Sensor; Verhalten = Endposition. **Erfolg:** eine Fahrt endet weniger als 2 Zellen vom Ziel.
- **Archiv** (`me_search.py`): die Endposition wird in Blöcke der Kantenlänge **b = 1, 2 oder 4** Zellen eingeteilt (Archivzellen mit freier Fläche: 465 / 144 / 36 auf Stufe 3, 427 / 144 / 36 auf Stufe 4). **Qualität = Direktheit:** Luftlinie von Start zu Ende geteilt durch die
  gefahrene Weglänge, 0 bis 1 (1 = gefahrener Weg so lang wie die Luftlinie, kein Umweg; ein an der Wand blockierter Schritt verlängert den Weg nicht, Stehenbleiben senkt die Direktheit also nicht; 0, wenn der Roboter nicht gefahren ist).
- **MAP-Elites:** erste Generation 100 zufällige Steuerfolgen; danach je Generation 100 Eltern **gleichverteilt aus den belegten Zellen**, Mutation wie im Genetischen Algorithmus der früheren Stücke (Gauß σ = 0.25 auf 15 % der Gene), Bewertung, und jedes Kind
  ersetzt den Elite seiner Zelle bei **strikt** höherer Qualität (oder in einer leeren Zelle); Kinder einer Generation werden der Reihe nach eingetragen.
- **Vergleichsverfahren** (Zufallsprobieren, Novelty-Suche mit k = 15, Fitness-Suche) wählen nicht nach dem Archiv; ihr Archiv entsteht **nachträglich** aus allen bewerteten Fahrten (je Zelle die direkteste). Alle Verfahren haben dasselbe Budget (400 Generationen
  × 100 = 40 000 Evaluationen) und werden mit denselben Kennzahlen gemessen, bei allen drei Zellgrößen.
- **Kennzahlen:** **Abdeckung** = belegte Zellen; **QD-Score** = Summe der Direktheit über die belegten Zellen (eigene Umsetzung der in der Quality-Diversity-Literatur üblichen Summenkennzahl); **beste Direktheit** = beste Fahrt im Archiv; dazu Evaluationen bis zum
  Erfolg und der wahre Restweg (kürzester Weg von der besten besuchten Zelle zum Ziel).
- **Statistik:** Mann-Whitney-Test für Abdeckung und QD-Score gegen die Novelty-Suche; Fisher-Test und 95-%-Wilson-Intervall für Erfolgsquoten.
- **Gegenproben:** (1) die Direktheit von Hand an bekannten Fahrten (langsam geradeaus: genau 1; Stillstand: 0; hin und zurück: 0.2); (2) Zellen, Zahl der Archivzellen mit freier Fläche und Kennzahlen eines Archivs von Hand; (3) das Eintragen (leere Zelle, besser, schlechter,
  gleich, Reihenfolge einer Generation, Qualität 0 füllt eine leere Zelle); (4) **Orakel:** die Direktheit gegen eine skalare Neuberechnung der Fahrt; **MAP-Elites als Ganzes** gegen eine unabhängige Neuimplementierung mit einem Wörterbuch (dieselben Zufallszahlen, am Ende dieselben Zellen,
  Qualitäten und Steuerfolgen, bei allen drei Zellgrößen); das nachträgliche Archiv des Zufallsprobierens gegen ein Wörterbuch über alle bewerteten Fahrten; der Restweg gegen SciPys Breitensuche; (5) das Ziel wandert: nur die Fitness-Suche ändert ihre Archiv-Kurven; (6) die Novelty-Suche
  reproduziert die Läufe aus Stück 2; (7) Studienläufe werden mit demselben Seed frisch reproduziert, auch mit 300 Schritten.
- **Vorgerechnete Studie** (`generate_precomputed.py` → `precomputed_sweep.json`, rund fünf Minuten parallel): sechs Verfahren (MAP-Elites mit Zellgröße 1, 2, 4; Zufallsprobieren; Novelty-Suche; Fitness-Suche) auf Stufe 3 und Stufe 4 (je 140 Schritte, 20 Läufe) und auf
  Stufe 4 mit 300 Schritten (**100 Läufe**); je 400 Generationen.

## Befunde (gemessen, keine Behauptungen)

Alle Zahlen stehen in `tests/test_claims.py`. Die Kennzahlen gelten für das Archiv der Zellgröße 2 (144 Archivzellen); Zahlen verschiedener Zellgrößen sind nicht vergleichbar. Der Median zählt nur die erfolgreichen Läufe; „±“ ist die Standardabweichung über die Läufe.

| Fall | Verfahren | Erfolg | Median der Evaluationen | belegte Zellen (von 144) | QD-Score (Mittel ± SD) | beste Direktheit | Restweg |
|---|---|---|---|---|---|---|---|
| Stufe 3 (140 Schritte) | MAP-Elites, Zellgröße 1 | 20 von 20 | 3 075.5 | 144.00 | 102.02 ± 0.74 | 0.9855 | 0.00 |
| Stufe 3 (140 Schritte) | MAP-Elites, Zellgröße 2 | 20 von 20 | 1 525 | 144.00 | 102.96 ± 0.65 | 0.9932 | 0.00 |
| Stufe 3 (140 Schritte) | MAP-Elites, Zellgröße 4 | 20 von 20 | 870.5 | 144.00 | 99.64 ± 1.73 | 0.9975 | 0.00 |
| Stufe 3 (140 Schritte) | Zufallsprobieren | 20 von 20 | 10 138 | 138.60 | 87.70 ± 0.72 | 0.9605 | 0.90 |
| Stufe 3 (140 Schritte) | Novelty-Suche | 20 von 20 | 988.5 | 144.00 | 86.01 ± 1.18 | 0.9462 | 0.00 |
| Stufe 3 (140 Schritte) | Fitness-Suche (Bezug aus Stück 1) | 11 von 20 | 1 267 | 116.30 | 60.09 ± 16.10 | 0.9188 | 5.55 |
| Stufe 4 (140 Schritte) | MAP-Elites, Zellgröße 1 | 0 von 20 | – | 83.45 | 58.32 ± 1.27 | 0.9939 | 31.85 |
| Stufe 4 (140 Schritte) | MAP-Elites, Zellgröße 2 | 0 von 20 | – | 85.90 | 59.29 ± 1.88 | 0.9972 | 29.75 |
| Stufe 4 (140 Schritte) | MAP-Elites, Zellgröße 4 | 0 von 20 | – | 85.65 | 55.76 ± 2.11 | 0.9989 | 29.85 |
| Stufe 4 (140 Schritte) | Zufallsprobieren | 0 von 20 | – | 72.45 | 49.15 ± 0.47 | 0.9770 | 36.60 |
| Stufe 4 (140 Schritte) | Novelty-Suche | 0 von 20 | – | 90.80 | 51.60 ± 1.16 | 0.9534 | 26.25 |
| Stufe 4 (140 Schritte) | Fitness-Suche (Bezug aus Stück 1) | 0 von 20 | – | 78.65 | 40.79 ± 7.33 | 0.9389 | 34.75 |
| Stufe 4 (300 Schritte) | MAP-Elites, Zellgröße 1 | 1 von 100 | 33 723 | 110.35 | 60.81 ± 3.13 | 0.9769 | 17.15 |
| Stufe 4 (300 Schritte) | MAP-Elites, Zellgröße 2 | 4 von 100 | 31 766.5 | 112.80 | 62.61 ± 3.52 | 0.9822 | 16.43 |
| Stufe 4 (300 Schritte) | MAP-Elites, Zellgröße 4 | 2 von 100 | 33 932 | 110.93 | 59.78 ± 3.20 | 0.9873 | 17.16 |
| Stufe 4 (300 Schritte) | Zufallsprobieren | 0 von 100 | – | 98.89 | 40.71 ± 0.75 | 0.8989 | 19.11 |
| Stufe 4 (300 Schritte) | Novelty-Suche | 11 von 100 | 27 378 | 124.90 | 41.58 ± 2.95 | 0.8289 | 7.97 |
| Stufe 4 (300 Schritte) | Fitness-Suche (Bezug aus Stück 1) | 0 von 100 | – | 109.46 | 35.28 ± 2.94 | 0.7977 | 17.40 |

| Frage | Befund |
|---|---|
| Was gewinnt MAP-Elites auf Stufe 3? | **Qualität je Zelle, nicht mehr Zellen.** Alle Verfahren außer der Fitness (116.30 von 144 Zellen) und dem Zufallsprobieren (138.60) belegen im Mittel alle 144 Zellen; MAP-Elites (Zellgröße 2) und Novelty-Suche gleich. Der **QD-Score** ist bei MAP-Elites mit 102.96 um **19.7 %** höher als bei Novelty (86.01; Mann-Whitney p < 0.001), die beste Direktheit 0.9932 gegen 0.9462; Zufallsprobieren 87.70, Fitness 60.09 (± 16.10, weil in 9 von 20 Läufen die Falle wirkt). |
| Hängt das an der Zellgröße? | Der Gewinn bleibt: QD-Score von MAP-Elites mit Zellgröße 1 / 2 / 4: 102.02 / 102.96 / 99.64 (im Raster der Größe 2); beste Direktheit 0.9855 / 0.9932 / 0.9975. Mit feinerem Raster mehr Zellen und größerer Wert: der QD-Score von MAP-Elites (Zellgröße 2) ist im Raster der Größe 1 / 2 / 4 gemessen 310.04 / 102.96 / 28.43. **Deshalb sind Werte verschiedener Zellgrößen nicht vergleichbar.** |
| Ist MAP-Elites schneller beim Ziel (Stufe 3)? | **Nein.** Median der Evaluationen bis zum Erfolg: MAP-Elites 3 075.5 / 1 525 / 870.5 (Zellgröße 1 / 2 / 4), Novelty 988.5, Zufallsprobieren 10 138, Fitness 1 267 (nur 11 von 20 Läufen). Mit Zellgröße 1 und 2 braucht MAP-Elites das 3.1- und 1.5-fache der Novelty-Suche; erst mit der gröbsten Zellgröße 4 ist es etwas schneller (870.5). |
| Und das Zufallsprobieren? | Löst Stufe 3 in 20 von 20 Läufen (Median 10 138), aber mit 40 000 Evaluationen bleibt der Archivwert klein (QD 87.70, beste Direktheit 0.9605): auf Stufe 3 genügt ein größeres Budget, um das Ziel zu finden. |
| Was gewinnt es auf Stufe 4 (140 Schritte)? | Keines der Verfahren löst einen Lauf (0 von 20). MAP-Elites hat auch hier den höheren QD-Score: 58.32 / 59.29 / 55.76 (Zellgröße 1 / 2 / 4) gegen Novelty 51.60, Zufall 49.15, Fitness 40.79 (p < 0.001 gegen Novelty). |
| Und was kostet es dort? | **Weniger Abdeckung als Novelty:** belegte Zellen 83.45 / 85.90 / 85.65 gegen 90.80 (Mann-Whitney für Zellgröße 2: p = 0.003); Zufall 72.45, Fitness 78.65. **Weiter weg vom Ziel:** Restweg 31.85 / 29.75 / 29.85 gegen 26.25 bei Novelty (Zufall 36.60, Fitness 34.75). |
| Und mit 300 Schritten (100 Läufe)? | Erfolge von 100: MAP-Elites **1 / 4 / 2** (Zellgröße 1 / 2 / 4), Zufall 0, Novelty **11**, Fitness 0. Fisher-Test gegen Novelty: p = 0.005 / 0.105 / 0.018 für MAP-Elites, 0.001 für Zufall und Fitness; 95-%-Intervall der Novelty 6.3 % bis 18.6 %. MAP-Elites ist damit in zwei von drei Fällen belegt schlechter als Novelty (ohne Korrektur für mehrfache Vergleiche; Zellgröße 2 ist mit p = 0.105 nicht belegt). |
| Abdeckung und Qualität mit 300 Schritten? | MAP-Elites (Zellgröße 2) belegt 112.8 gegen 124.9 Zellen bei Novelty (p < 0.001), hat aber den höheren QD-Score (62.61 gegen 41.58, p < 0.001) und die höhere beste Direktheit (0.9822 gegen 0.8289; Fitness 0.7977). Restweg: MAP-Elites 17.15 / 16.43 / 17.16, Zufall 19.11, Novelty 7.97, Fitness 17.40. |

## Befunde und Korrekturen gegenüber der Vorab-Messreihe

- **Die Zahlen der Vorab-Messreihe halten.** Mit dem gebauten Code, der gegen eine unabhängige Neuimplementierung geprüft ist, kommen dieselben Mittelwerte heraus (zum Beispiel Stufe 3: Median 1 525, QD-Score 102.96 und 86.01); anders als beim Pareto-Verfahren in Stück 4 war die Vorab-Messung hier kein Artefakt.
- **Der Gewinn von MAP-Elites liegt in der Qualität, nicht im Auffinden des Ziels.** Erwartet war, dass ein Archiv aller Orte auch den Weg zum Ziel auf der Schlangenlinie besser findet (Trittsteine). Gemessen ist das Gegenteil: MAP-Elites belegt dort weniger Zellen, ist weiter vom Ziel
  entfernt und löst mit 300 Schritten seltener als Novelty. Eine Deutung (nicht gesondert gemessen): MAP-Elites zieht Eltern **gleichverteilt** aus allen belegten Zellen und verteilt sein Budget damit auf das ganze Repertoire, auch auf Sackgassen; Novelty drängt an die Grenze des
  Erreichten.
- **Mit 20 Läufen wäre die Rangfolge zwischen MAP-Elites (1 von 20) und Novelty (2 von 20) nicht erkennbar gewesen;** mit 100 Läufen ist sie es für Zellgröße 1 und 4 (p = 0.005 und 0.018), nicht für Zellgröße 2 (p = 0.105).
- **Der QD-Score ist eine Summenkennzahl mit Tücken.** Er hängt an Zellgröße und Qualitätsmaß (hier: Direktheit, ein von mir gewähltes Maß), und er belohnt viele mittelmäßige Zellen so wie wenige sehr gute. Deshalb stehen Abdeckung und beste Direktheit daneben.

## Ehrliche Grenzen

- **Die Direktheit ist ein gewähltes Qualitätsmaß.** Ein anderes Maß (Energie, Zeit, Sicherheit) kann die Rangfolge der Verfahren ändern; nur dieses eine wurde gemessen.
- **Gleichverteilte Eltern sind eine Wahl.** MAP-Elites mit anderer Elternwahl (nach Seltenheit der Zelle, nach Alter) ist nicht gemessen; die Deutung des Rückstands auf Stufe 4 ist eine Vermutung.
- **Ein festes Raster, ein Verhalten.** Die Endposition (zwei Zahlen) wird in Blöcke eingeteilt; mehr Dimensionen oder gelernte Beschreibungen sind nicht Gegenstand dieses Stücks.
- **Nachträgliche Archive der Vergleichsverfahren** sind eine Konstruktion für den fairen Vergleich: die Vergleichsverfahren selbst optimieren nicht auf das Archiv. Ein Vergleich mit Novelty-Suche, die ein Archiv mit lokalem Wettbewerb nutzt (NSLC, Stück 4), ist nicht gerechnet.
- **20 Läufe auf Stufe 3 und Stufe 4 mit 140 Schritten.** Die Erfolgsquote 20 von 20 hat bei dieser Stichprobe ein breites Intervall (Wilson 84 % bis 100 %); entscheidend sind die großen Unterschiede (QD-Score, Abdeckung auf Stufe 4), nicht kleine.
- **Warum Zellgröße 1 langsamer beim Ziel ist (3 075.5 Evaluationen), ist nicht untersucht.** Mit 465 Zellen zieht MAP-Elites seine Eltern aus mehr verschiedenen Elites; ob das die Ursache ist, wurde nicht gemessen.
- **Ein einfacher GA ohne Kreuzung** (für die Vergleichsverfahren); Kreuzung und andere Operatoren würden die Zahlen ändern (nicht gemessen).

## Verwandte Demos im Portfolio

- [`deception-maze-demo`](https://github.com/sebastian-hanisch/deception-maze-demo): Stück 1, das täuschende Labyrinth und die zielgetriebene Suche.
- [`novelty-search-demo`](https://github.com/sebastian-hanisch/novelty-search-demo): Stück 2, Novelty Search mit und ohne Archiv.
- [`behavior-space-demo`](https://github.com/sebastian-hanisch/behavior-space-demo): Stück 3, zwölf Verhaltensräume.
- [`novelty-objective-demo`](https://github.com/sebastian-hanisch/novelty-objective-demo): Stück 4, Novelty plus Ziel (darunter NSLC).

## Bewusst nicht umgesetzt

Jede dieser Annahmen hebt ein Folgestück der Linie auf:

| Annahme | Folgestück |
|---|---|
| Das Qualitätsmaß ist sinnvoll | kein Folgestück |
| Gleichverteilte Eltern genügen | CMA-ME (Folgestück) |
| Das Archiv ist ein festes Raster | CVT-MAP-Elites (Folgestück) |
| Die Beschreibung ist von Hand gewählt | kein Folgestück |
| Eine Suche mit fester Steuerfolge (Stufe 4 hängt am Suchraum) | Go-Explore und POET (Folgestücke) |

## Tests

210 Tests, rund anderthalb Minuten: Labyrinth und Roboter (aus Stück 1), Direktheit, Zellen und Archivkennzahlen von Hand, das Eintragen ins Archiv, Suche (Reproduzierbarkeit je Verfahren, Zählung der Evaluationen, Kurven, gespeichertes Archiv in sich stimmig, wer das Ziel
sieht), **Orakel** (Direktheit skalar, MAP-Elites als Ganzes gegen eine Wörterbuch-Neuimplementierung, nachträgliches Archiv des Zufallsprobierens, Restweg gegen SciPy), Auswertung und Vollständigkeit der vorgerechneten Datei (inklusive Neurechnung einzelner Läufe und eines Langlaufs,
Wilson-, Fisher- und Mann-Whitney-Hilfen), Presets und Permalink, Diagramme (gesperrte Achsen, Fehlerbalken), AppTest-Rauchtests mit festem Würfel-Seed, der Smoke-Test der Portfolio-Vorlage, ein Quelltext-Test gegen Satz-Komma-Fehler und `test_claims.py` für jede Zahl dieser README.

## Dateistruktur

| Datei | Inhalt |
|---|---|
| `app.py` | Streamlit-Oberfläche |
| `me_maze.py`, `me_robot.py` | Labyrinth, Breitensuche, Täuschungsmaße; Kinematik, Population, Pfad-Regler (wie Stück 1) |
| `me_search.py` | Direktheit, Archivzellen, Eintragen, MAP-Elites und die Vergleichsverfahren mit nachträglichem Archiv, Kennzahlen |
| `me_evaluation.py` | Maße je Stufe, Lösbarkeit, Live-Paar, Zugriff auf die Studie, Wilson-, Fisher-, Mann-Whitney-Hilfen |
| `generate_precomputed.py` | rechnet die Studie vor → `precomputed_sweep.json` |
| `me_visualization.py` | Plotly-Abbildungen (Achsen gesperrt) |
| `me_presets.py`, `me_constants.py` | Presets, Permalink, Grenzen |
| `tests/` | siehe oben |

## Literatur

- Mouret, J.-B., Clune, J. (2015): Illuminating search spaces by mapping elites. arXiv:1504.04909.
- Pugh, J. K., Soros, L. B., Stanley, K. O. (2016): Quality diversity: a new frontier for evolutionary computation. *Frontiers in Robotics and AI* 3:40.
- Lehman, J., Stanley, K. O. (2011): Abandoning objectives: evolution through the search for novelty alone. *Evolutionary Computation* 19(2), 189–223.

## Lokal ausführen

```
pip install -r requirements.txt
streamlit run app.py
```

Tests: `pip install -r requirements-dev.txt` und `python -m pytest tests/ -v`. Studie neu rechnen: `python generate_precomputed.py` (rund fünf Minuten).

Gebaut mit Streamlit und Plotly (die Simulation rechnet NumPy).
