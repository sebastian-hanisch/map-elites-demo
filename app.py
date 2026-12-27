"""MAP-Elites – nicht die eine beste Lösung, sondern die beste je Verhalten - Stück 5 der Konzepte-Linie "Novelty Search und Quality-Diversity"
Sebastian Hanisch - Operations Research und Machine Learning

Derselbe Hof-Roboter und dasselbe täuschende Labyrinth wie in Stück 1 bis 4 - aber die Suche sammelt ein Archiv: je Zelle des Verhaltensraums (Endposition) die Fahrt mit der höchsten Qualität (Direktheit). Qualität-und-Vielfalt statt
einer einzigen Lösung, gemessen mit Abdeckung und QD-Score. Siehe README für die Einordnung in die Linie.

Lauffähig mit: streamlit run app.py
"""

import numpy as np
import streamlit as st

import me_constants as C
import me_evaluation as E
import me_maze as M
from me_presets import (apply_preset, bounds, init_session_state_defaults, load_permalink_settings, randomize_seed, sync_query_params)
from me_visualization import (build_archive_map, build_coverage_curve, build_grouped_chart, build_long_chart, build_paths_figure, build_qd_curve, build_study_curve)

st.set_page_config(page_title="MAP-Elites – Sebastian Hanisch", layout="wide")

PRE = E.load_precomputed()
N = PRE["cases"]["l3"]["seeds"]
NL = PRE["cases"]["l4long"]["seeds"]


@st.cache_data(show_spinner=False)
def _pair(level, gens, seed, cell, comparator):
    return E.live_pair(level, gens, seed, cell, comparator)


@st.cache_data(show_spinner=False)
def _solvability(level):
    return E.solvability(level)


def _evals(x):
    return C.fmt_med(x)


def _cm(case, method):
    return E.study_cell(PRE, case, method)


def _succ(case, method):
    return E.success_count(_cm(case, method)["runs"])


def _mean(case, method, kind, b):
    """Mittelwert über die Läufe: kind = 'coverage' (belegte Zellen) oder 'qd' (QD-Score) bei Zellgröße b."""
    return float(np.mean(_cm(case, method)[kind][str(b)]))


def _total(case, b):
    return PRE["cases"][case]["totals"][str(b)]


def _pct(x):
    """Anteil als Prozent mit Leerzeichen (0.197 -> "20 %")."""
    return f"{100 * x:.0f} %"


def _pstr(p):
    return "p < 0.001" if p < 0.001 else f"p = {p:.3f}"


st.title("🧭 MAP-Elites – nicht die eine beste Lösung, sondern die beste je Verhalten")
st.markdown(
    """
Bisher suchte jede Suche **eine** Fahrt zum Ziel. **MAP-Elites** fragt anders: Die Endposition des Roboters wird in **Zellen** eingeteilt, und für jede Zelle merkt sich ein **Archiv** die beste Fahrt, die dort endet („beste“ heißt hier:
am **direktesten** gefahren, also wenig Umweg und kein Hängenbleiben an Wänden). Aus dem Archiv werden Eltern gezogen, mutiert, und jedes Kind ersetzt den Elite seiner Zelle, wenn es besser ist. Das Ergebnis ist keine Lösung, sondern ein
**Repertoire**: eine gute Fahrt für jeden Ort, den der Roboter erreichen kann. Dieses Stück misst, was das **bringt** (Qualität je Zelle) und was es **kostet** (Weg zum Ziel auf der Schlangenlinie), mit den Kennzahlen **Abdeckung** und **QD-Score**.
"""
)
st.caption(
    "Stück 5 der Linie „Novelty Search und Quality-Diversity“; Labyrinth, Roboter und Mutation wie in [Stück 1](https://sebastianhanisch-deception-maze-demo.streamlit.app/) bis "
    "[Stück 4](https://sebastianhanisch-novelty-objective-demo.streamlit.app/). Das Verhalten ist die Endposition (wie in Stück 2)."
)

with st.expander("So funktioniert MAP-Elites, und was die Kennzahlen sagen", expanded=True):
    st.markdown(
        """
- **Archivzellen:** Die Endposition wird in Blöcke der Kantenlänge **b = 1, 2 oder 4 Zellen** eingeteilt (465, 144 oder 36 Archivzellen mit freier Fläche auf Stufe 3). Je kleiner die Zellen, desto feiner das Repertoire.
- **Qualität = Direktheit:** Luftlinie von Start zu Ende geteilt durch die gefahrene Weglänge, von 0 bis 1. 1 heißt: der gefahrene Weg ist so lang wie die Luftlinie; wer im Kreis oder hin und her fährt, bekommt wenig. Ein an der Wand blockierter Schritt verlängert den Weg nicht: Stehenbleiben senkt die Direktheit also nicht.
- **MAP-Elites:** Zuerst 100 zufällige Fahrten. Danach in jeder Generation: 100 Eltern, **gleichverteilt aus den belegten Zellen**, mutieren (wie im Genetischen Algorithmus der früheren Stücke), und jedes Kind ersetzt den Elite seiner Zelle, wenn
  es dort mehr Direktheit hat (oder die Zelle leer war).
- **Vergleichsverfahren:** Zufallsprobieren, Novelty-Suche und Fitness-Suche wählen nicht nach dem Archiv; ihr Archiv entsteht **nachträglich** aus allen bewerteten Fahrten (je Zelle die direkteste). So führen alle Verfahren bei gleichem Budget zu denselben Kennzahlen.
- **Abdeckung:** Zahl der belegten Zellen (von denen mit freier Fläche). **QD-Score:** Summe der Direktheit über die belegten Zellen: er wächst mit mehr Zellen und mit besseren Elites. **Beste Direktheit:** die beste Fahrt irgendwo im Archiv.
  Der QD-Score hängt an Zellgröße und Qualitätsmaß: Zahlen mit verschiedener Zellgröße sind nicht vergleichbar, nur Verfahren **bei gleicher Zellgröße**.
        """
    )

st.caption("🎯 Schnellstart – ein Beispielszenario laden:")
preset_cols = st.columns(len(C.PRESET_ORDER))
for i, name in enumerate(C.PRESET_ORDER):
    with preset_cols[i]:
        st.button(name, key=f"preset_{name}", width="stretch", on_click=apply_preset, args=(name,), help=C.PRESET_HELP[name] or None)

st.caption(
    "🔗 Die Adresszeile oben spiegelt Ihre aktuelle Konfiguration wider – einfach kopieren, "
    "um ein Szenario zu teilen."
)

load_permalink_settings()
init_session_state_defaults()

with st.sidebar:
    st.header("⚙️ Einstellungen")
    level = st.select_slider("Labyrinth (Stufe)", options=C.LEVELS, key="level_select", format_func=lambda v: C.LEVEL_LABELS[v], help="0 freies Feld bis 4 Schlangenlinie; je höher, desto länger der Umweg.")
    cell = st.select_slider("Zellgröße des Archivs", options=C.CELL_SIZES, key="cell_select", format_func=lambda v: f"{v} × {v} Zellen", help="Kantenlänge einer Archivzelle in Labyrinthzellen. Wirkt auf MAP-Elites (Wahl der Eltern) und auf das nachträgliche Archiv des Vergleichs.")
    comparator = st.selectbox("Vergleichsverfahren", options=C.COMPARATORS, key="comparator_select", format_func=lambda v: C.METHOD_LABELS[v],
                              help="Läuft neben MAP-Elites mit gleichem Seed und gleichem Budget; sein Archiv entsteht nachträglich aus allen bewerteten Fahrten.")
    gens = st.slider("Generationen im Live-Lauf", *bounds("gens_slider"), step=C.GENS_STEP, key="gens_slider", help=f"Je Generation {C.POP} Fahrten, also {C.POP} Evaluationen.")
    seed = st.number_input("Zufalls-Seed", min_value=bounds("seed_input")[0], max_value=bounds("seed_input")[1], step=1, key="seed_input", help="Bestimmt die Anfangspopulation und alle Zufallsentscheidungen; beide Verfahren starten gleich.")
    st.button("🎲 Neuen Lauf würfeln", on_click=randomize_seed)

level, cell, comparator, gens, seed = int(level), int(cell), str(comparator), int(gens), int(seed)
sync_query_params({"level_select": level, "cell_select": cell, "comparator_select": comparator, "gens_slider": gens, "seed_input": seed})

grid = M.make_maze(level)
lm = E.level_metrics(level)

st.markdown("---")
st.markdown("## 🔗 Wie täuschend ist diese Stufe?")
st.caption(f"{C.LEVEL_LABELS[level]}. Die Maße stammen aus Stück 1: sie sagen, wie sehr die Fitness „Abstand zum Ziel“ in die Irre führt. MAP-Elites benutzt das Ziel nicht.")
m1 = st.columns(4)
m1[0].metric("Kürzester Weg", f"{lm['path']} Zellen", delta=f"{lm['detour']:.2f}-facher Umweg", delta_color="off")
m1[1].metric("Fitness-Distanz-Korrelation", f"{lm['fdc']:.2f}", help="1 = die Luftlinie führt zum Ziel; je kleiner, desto täuschender.")
m1[2].metric("Fallen (lokale Minima)", f"{lm['minima']}", help="Zellen, in denen die Luftlinie zum Ziel kleiner ist als in allen freien Nachbarzellen.")
m1[3].metric("Freie Zellen", f"{lm['free']}", help="So viele Zellen kann eine Endposition belegen.")
dist_ok, steps_used = _solvability(level)
st.caption(f"Lösbar? Ja: eine aus dem kürzesten Pfad abgeleitete Steuerfolge fährt ins Ziel (Abstand am Ende {dist_ok:.2f} Zellen, {steps_used} von {C.STEPS} Schritten benutzt).")

st.markdown("---")
st.subheader("📐 Ein Lauf: MAP-Elites gegen ein Vergleichsverfahren")
with st.spinner(f"Lasse beide Verfahren {gens} Generationen laufen …"):
    (me, me_q, me_tracks, _), (cmp_, cmp_q, cmp_tracks, _) = _pair(level, gens, seed, cell, comparator)
total = me.totals[cell]
me_ok, cmp_ok = me.first_solved is not None, cmp_.first_solved is not None
c_me, c_cmp = st.columns(2)
with c_me:
    st.markdown(f"**{C.METHOD_LABELS[f'me{cell}']}**")
    a1 = st.columns(2)
    a1[0].metric("MAP-Elites: belegte Zellen", f"{me.coverage[cell][-1]} von {total}")
    a1[1].metric("MAP-Elites: QD-Score", f"{me.qd_score[cell][-1]:.2f}")
    a2 = st.columns(2)
    a2[0].metric("MAP-Elites: beste Direktheit", f"{me.best_quality[-1]:.3f}")
    a2[1].metric("MAP-Elites: Evaluationen bis zum Erfolg", C.fmt_int(me.first_solved) if me_ok else "–")
    st.plotly_chart(build_archive_map(grid, me.archive_q, cell), width="stretch", key=f"map_me_{level}_{cell}_{gens}_{seed}")
    st.plotly_chart(build_paths_figure(grid, me_tracks, me_q), width="stretch", key=f"paths_me_{level}_{cell}_{gens}_{seed}")
with c_cmp:
    st.markdown(f"**{C.METHOD_LABELS[comparator]}** (nachträgliches Archiv)")
    b1 = st.columns(2)
    b1[0].metric("Vergleich: belegte Zellen", f"{cmp_.coverage[cell][-1]} von {total}")
    b1[1].metric("Vergleich: QD-Score", f"{cmp_.qd_score[cell][-1]:.2f}")
    b2 = st.columns(2)
    b2[0].metric("Vergleich: beste Direktheit", f"{cmp_.best_quality[-1]:.3f}")
    b2[1].metric("Vergleich: Evaluationen bis zum Erfolg", C.fmt_int(cmp_.first_solved) if cmp_ok else "–")
    st.plotly_chart(build_archive_map(grid, cmp_.archive_q, cell), width="stretch", key=f"map_cmp_{level}_{cell}_{gens}_{seed}_{comparator}")
    st.plotly_chart(build_paths_figure(grid, cmp_tracks, cmp_q), width="stretch", key=f"paths_cmp_{level}_{cell}_{gens}_{seed}_{comparator}")
st.caption("Oben: die Archiv-Karte (jede Zelle zeigt die Direktheit ihres Elites; grau = leer, dunkel = Wand). Unten: die Fahrten aller Elites, Endpunkte nach Direktheit gefärbt (hell = direkter).")
col_c, col_d = st.columns(2)
with col_c:
    st.markdown("**Belegte Zellen über den Generationen**")
    st.plotly_chart(build_coverage_curve(me.coverage[cell], cmp_.coverage[cell], comparator, total), width="stretch", key=f"cov_{level}_{cell}_{gens}_{seed}_{comparator}")
with col_d:
    st.markdown("**QD-Score über den Generationen**")
    st.plotly_chart(build_qd_curve(me.qd_score[cell], cmp_.qd_score[cell], comparator), width="stretch", key=f"qd_{level}_{cell}_{gens}_{seed}_{comparator}")
gain = me.qd_score[cell][-1] / cmp_.qd_score[cell][-1] - 1 if cmp_.qd_score[cell][-1] > 0 else float("nan")
st.info(
    f"Nach {gens} Generationen hat MAP-Elites {me.coverage[cell][-1]} von {total} Zellen belegt (Vergleich: {cmp_.coverage[cell][-1]}), einen QD-Score von {me.qd_score[cell][-1]:.2f} (Vergleich: {cmp_.qd_score[cell][-1]:.2f}, "
    f"{'MAP-Elites ' + _pct(abs(gain)) + (' höher' if gain >= 0 else ' niedriger')}) und eine beste Direktheit von {me.best_quality[-1]:.3f} (Vergleich: {cmp_.best_quality[-1]:.3f}). "
    f"Das ist ein Lauf; die Studie unten vergleicht {N} Läufe."
)

st.markdown("---")
st.subheader("🔬 Was bringt das Archiv? Die Studie über 20 Läufe")
study_b = st.select_slider("Zellgröße für die Kennzahlen", options=C.CELL_SIZES, value=C.DEFAULT_CELL, key="study_cell_select", format_func=lambda v: f"{v} × {v} Zellen")
st.markdown(
    f"Je Fall und Verfahren {N} Läufe (Stufe 4 mit 300 Schritten: {NL}) mit unterschiedlichem Seed, jeweils {C.fmt_int(PRE['budget'])} Evaluationen ({C.STUDY_GENS} Generationen). Alle Kennzahlen gelten für das **Archiv der gewählten Zellgröße** "
    f"({_total('l3', study_b)} Archivzellen mit freier Fläche auf Stufe 3, {_total('l4', study_b)} auf Stufe 4); bei den Vergleichsverfahren ist es das nachträgliche Archiv. **Erfolg:** irgendeine Fahrt endet weniger als {C.SUCCESS_RADIUS:g} Zellen vom Ziel."
)
col_e, col_f = st.columns(2)
with col_e:
    st.markdown("**Abdeckung: belegte Zellen**")
    st.plotly_chart(build_grouped_chart(PRE, study_b, "coverage"), width="stretch", key=f"grouped_cov_{study_b}")
with col_f:
    st.markdown("**QD-Score**")
    st.plotly_chart(build_grouped_chart(PRE, study_b, "qd"), width="stretch", key=f"grouped_qd_{study_b}")
rows = []
for case in C.CASES:
    for m in C.METHODS:
        c = _cm(case, m)
        qd = np.array(c["qd"][str(study_b)], float)
        rows.append(f"| {C.CASE_LABELS[case]} | {C.METHOD_LABELS[m]} | {E.success_count(c['runs'])} von {PRE['cases'][case]['seeds']} | {_evals(E.median_solved(c['runs']))} | {_mean(case, m, 'coverage', study_b):.1f} von {_total(case, study_b)} | "
                    f"{qd.mean():.2f} ± {qd.std(ddof=1):.2f} | {np.mean(c['best_quality']):.3f} | {np.mean(c['progress']):.2f} |")
st.markdown("| Fall | Verfahren | Erfolg | Median der Evaluationen | belegte Zellen (Mittel) | QD-Score (Mittel ± Standardabweichung) | beste Direktheit | Restweg |\n|---|---|---|---|---|---|---|---|\n" + "\n".join(rows))
me_key = f"me{study_b}"
p_qd3 = E.mannwhitney_p(_cm("l3", me_key)["qd"][str(study_b)], _cm("l3", "novelty")["qd"][str(study_b)])
gain3 = _mean("l3", me_key, "qd", study_b) / _mean("l3", "novelty", "qd", study_b) - 1
cov_l4 = [(_mean("l4", me_key, "coverage", study_b), _mean("l4", "novelty", "coverage", study_b)), (_mean("l4long", me_key, "coverage", study_b), _mean("l4long", "novelty", "coverage", study_b))]
st.info(
    f"**Stufe 3 (die Falle):** MAP-Elites belegt im Mittel {_mean('l3', me_key, 'coverage', study_b):.1f} von {_total('l3', study_b)} Zellen, Novelty {_mean('l3', 'novelty', 'coverage', study_b):.1f}: bei der Abdeckung kein Vorsprung. "
    f"Der **QD-Score** liegt bei MAP-Elites mit {_mean('l3', me_key, 'qd', study_b):.2f} um {_pct(gain3)} über dem der Novelty-Suche ({_mean('l3', 'novelty', 'qd', study_b):.2f}; Mann-Whitney-Test über die {N} Läufe, {_pstr(p_qd3)}), "
    f"die beste Direktheit bei {np.mean(_cm('l3', me_key)['best_quality']):.3f} gegen {np.mean(_cm('l3', 'novelty')['best_quality']):.3f}. **Der Gewinn liegt in der Qualität je Zelle, nicht in mehr Zellen.** "
    f"**Stufe 4:** MAP-Elites belegt weniger Zellen als Novelty ({cov_l4[0][0]:.1f} gegen {cov_l4[0][1]:.1f} mit 140 Schritten, {cov_l4[1][0]:.1f} gegen {cov_l4[1][1]:.1f} mit 300) und kommt dem Ziel weniger nahe "
    f"(Restweg {np.mean(_cm('l4long', me_key)['progress']):.2f} gegen {np.mean(_cm('l4long', 'novelty')['progress']):.2f} bei 300 Schritten), hat aber den höheren QD-Score ({_mean('l4', me_key, 'qd', study_b):.2f} gegen {_mean('l4', 'novelty', 'qd', study_b):.2f} mit 140 Schritten)."
)
st.markdown("**Der QD-Score über der Zahl der Evaluationen**")
study_case = st.select_slider("Fall für die Kurven", options=list(C.CASES), value="l3", key="study_case_select", format_func=lambda v: C.CASE_LABELS[v])
st.plotly_chart(build_study_curve(PRE, study_case, study_b), width="stretch", key=f"study_curve_{study_case}_{study_b}")

st.markdown("---")
st.subheader("🔬 Löst das Archiv die Schlangenlinie? Stufe 4 mit 300 Schritten")
st.markdown(
    f"Stufe 4 mit **300 statt 140 Schritten** (in Stück 3 die Länge, bei der Novelty die Schlangenlinie erstmals löst), je Verfahren **{NL} Läufe**. Die Balken zeigen die Erfolgsquote mit 95-%-Intervall (Wilson)."
)
st.plotly_chart(build_long_chart(PRE), width="stretch", key="long_chart")
nov_l = _cm("l4long", "novelty")["runs"]
fp = {m: E.fisher_p(nov_l, _cm("l4long", m)["runs"]) for m in C.METHODS if m != "novelty"}
st.info(
    f"Reine Novelty löst {_succ('l4long', 'novelty')} von {NL} Läufen, MAP-Elites mit Zellgröße 1 / 2 / 4 nur {_succ('l4long', 'me1')} / {_succ('l4long', 'me2')} / {_succ('l4long', 'me4')} "
    f"(Fisher-Test gegen Novelty: p = {fp['me1']:.3f} / {fp['me2']:.3f} / {fp['me4']:.3f}), Zufallsprobieren und Fitness {_succ('l4long', 'random')} und {_succ('l4long', 'fitness')} (jeweils p = {fp['fitness']:.3f}). "
    "**Das Archiv macht die Suche nach dem Ziel auf der Schlangenlinie nicht besser, eher schlechter:** MAP-Elites zieht seine Eltern gleichverteilt aus allen belegten Zellen und verteilt das Budget damit auf das ganze Repertoire, "
    "Novelty drängt dagegen an die Grenze des bisher Erreichten. Die Erklärung ist eine Deutung der Zahlen, nicht gesondert gemessen."
)

st.markdown("---")
st.subheader("🚧 Wo die Annahmen enden")
st.markdown(
    """
| Annahme | Was passiert, wenn sie verletzt ist | Wer setzt an |
|---|---|---|
| **Das Qualitätsmaß ist sinnvoll** | Die Direktheit ist ein von mir gewähltes Maß. Ein anderes Maß (Energie, Zeit, Sicherheit) kann Rangfolge und QD-Score verändern; der QD-Score hängt außerdem an der Zellgröße. | kein Folgestück |
| **Gleichverteilte Eltern genügen** | MAP-Elites zieht Eltern gleichverteilt aus allen belegten Zellen und löst Stufe 4 mit 300 Schritten schlechter als Novelty. Eine klügere Wahl der Eltern und Mutationsrichtungen ist eine eigene Frage. | **CMA-ME** (Folgestück) |
| **Das Archiv ist ein festes Raster** | Mit hochdimensionalem Verhalten wachsen die Zellen exponentiell; ein festes Raster passt dann nicht mehr. | **CVT-MAP-Elites** (Folgestück) |
| **Die Beschreibung ist von Hand gewählt** | Die Endposition ist eine Wahl von Hand (Stück 3); gelernte Beschreibungen kann diese Demo nicht. | kein Folgestück |
| **Eine Suche mit fester Steuerfolge** | Stufe 4 hängt am Suchraum (Stück 3): auch ein Archiv aller Orte ändert daran nichts. | **Go-Explore** und **POET** (Folgestücke) |
"""
)
st.caption(
    "Verwandt im Portfolio: [deception-maze-demo](https://sebastianhanisch-deception-maze-demo.streamlit.app/) (Stück 1), [novelty-search-demo](https://sebastianhanisch-novelty-search-demo.streamlit.app/) (Stück 2), "
    "[behavior-space-demo](https://sebastianhanisch-behavior-space-demo.streamlit.app/) (Stück 3), [novelty-objective-demo](https://sebastianhanisch-novelty-objective-demo.streamlit.app/) (Stück 4)."
)

st.markdown("---")

with st.expander("📐 Mathematische Formulierung"):
    st.markdown(
        r"""
**Fahrt und Qualität.** Positionen $p_0,\dots,p_T$ ($T = 140$, im Langlauf 300), Steuerfolge $g$. Verhalten $b(g) = p_T$; Qualität (Direktheit) $q(g) = \lVert p_T - p_0\rVert_2 \big/ \sum_{t=1}^{T}\lVert p_t - p_{t-1}\rVert_2$ (0, wenn der Roboter nicht gefahren ist), also $q \in [0, 1]$.

**Archiv.** Zellgröße $c \in \{1, 2, 4\}$; Zelle von $g$: $z(g) = (\lfloor x_T/c\rfloor, \lfloor y_T/c\rfloor)$. Das Archiv $\mathcal{A}$ ordnet jeder belegten Zelle den Elite $g^\ast_z = \arg\max\{q(g) : z(g) = z\}$ unter allen bisher bewerteten $g$ zu. MAP-Elites:
Eltern $\sim \mathrm{Gleichverteilung}$ über die belegten Zellen, Kind = Mutation (Gauß 0.25 auf 15 % der Gene), Eintrag der Kinder der Reihe nach, ein Kind ersetzt den Elite nur bei **strikt** größerem $q$.

**Kennzahlen.** Abdeckung $= |\mathcal{A}|$; QD-Score $= \sum_{z \in \mathcal{A}} q(g^\ast_z)$; beste Direktheit $= \max_z q(g^\ast_z)$. Erfolg: $\lVert p_T - p_{\text{Ziel}}\rVert_2 < 2$. Das Archiv der Vergleichsverfahren ist dieselbe Definition über alle von ihnen bewerteten $g$.

Implementiert in `me_search.py` (Qualität, Archiv, MAP-Elites, Kennzahlen), `me_maze.py` und `me_robot.py` (wie Stück 1).
        """
    )

st.markdown("---")
st.caption(
    "Diese Demo ist Teil des Portfolios von [Sebastian Hanisch](https://sebastianhanisch.net) – "
    "Operations Research und Machine Learning ([Über mich](https://sebastianhanisch.net/ueber-mich.html))."
)
