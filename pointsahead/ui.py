"""Presentation helpers. All numbers come from the saved experiment."""

from html import escape

import altair as alt
import pandas as pd
import streamlit as st

METHODS = {"baseline": "Five-game average", "linear": "Linear regression", "forest": "Random forest"}
MODES = {"nba": "NBA regular season", "demo": "Synthetic demo", "csv": "Local CSV"}
# Chart marks. The teal and orange pair passes the chroma, contrast and colour-blind checks.
INK, TEAL, ORANGE = "#142e43", "#008c7a", "#bf490f"

STYLE = """
<style>
[data-testid="stMainBlockContainer"] {max-width: 1180px; padding: 3.7rem 2.5rem 3rem;}
.st-key-trend, .st-key-detail {background: white; border-radius: 15px;}
.pa {color: #142e43; line-height: 1.35; font-variant-numeric: tabular-nums;}
.pa .muted {color: #52687b; font-size: .9rem;}
.pa .mast {display:flex; align-items:center; gap:10px; padding-bottom:16px;
  border-bottom:1px solid #d6dfe5; flex-wrap:wrap;}
.pa .brand {font-weight:800; font-size:1.45rem; letter-spacing:-.06em;}
.pa .mode {margin-left:auto; color:#006f65; font-weight:650; font-size:.88rem;}
.pa h1 {font-size:clamp(1.5rem, 3vw, 2.1rem); padding: 1.35rem 0 .4rem;
  font-weight:740; letter-spacing:-.035em; line-height:1.17;}
.pa h2 {font-size:1.38rem; padding: .55rem 0 0; letter-spacing:-.025em;}
.pa .scores {display:grid; grid-template-columns:repeat(3, minmax(0,1fr));
  gap:12px; margin:1.2rem 0 .55rem;}
.pa .score {background:white; padding:16px 20px; border:1px solid #d7e0e7;
  border-radius:13px; display:flex; flex-direction:column; gap:3px;}
.pa .label {font-size:.94rem; font-weight:650;}
.pa .num {font-size:2rem; font-weight:700; letter-spacing:-.04em; margin-top:auto;}
.pa .num small {font-size:.9rem; letter-spacing:0; font-weight:500;}
.pa .lead {background:#123448; color:white; border-color:#123448;}
.pa .lead .muted {color:#a7f2df;}
.pa .row {display:flex; flex-wrap:wrap; gap:10px; align-items:center; justify-content:space-between;}
.pa .legend {display:flex; gap:18px; flex-wrap:wrap; font-size:.85rem; font-weight:600;}
.pa .legend span:before {content:""; display:inline-block; width:24px; vertical-align:middle;
  border-top:3px solid #008c7a; margin-right:6px;}
.pa .legend span:last-child:before {border-top:3px dashed #bf490f;}
.pa .five {display:grid; grid-template-columns:repeat(5,1fr); gap:6px; margin:10px 0;}
.pa .five div {background:#f1f6f8; padding:9px 0; border-radius:8px; text-align:center;}
.pa .five b {display:block; font-size:1.25rem;}
.pa .result {display:flex; flex-wrap:wrap; gap:12px 32px; margin:8px 0;}
.pa .result strong {display:block; font-size:1.4rem;}
.pa .fresh {display:flex; flex-wrap:wrap; gap:6px 18px; margin:.9rem 0 .2rem; padding:10px 14px;
  background:#e8f4f1; border-radius:10px; font-size:.9rem;}
.pa .fresh b {color:#00594f;}
.pa .player {display:flex; flex-wrap:wrap; align-items:baseline; gap:4px 14px; margin:.3rem 0 .1rem;}
.pa .player h3 {font-size:1.6rem; font-weight:740; letter-spacing:-.03em; margin:0; padding:0;}
.pa .tiles {display:grid; grid-template-columns:repeat(10, minmax(0, 1fr)); gap:8px; margin:.7rem 0;}
.pa .tile {background:white; border:1px solid #d7e0e7; border-radius:11px; padding:10px 12px;}
.pa .tile b {display:block; font-size:1.5rem; letter-spacing:-.03em; line-height:1.15;}
.pa .tile .muted {font-size:.8rem; font-weight:650; letter-spacing:.03em;}
.pa .leaders {display:grid; grid-template-columns:repeat(3, minmax(0, 1fr)); gap:10px; margin:.6rem 0 1rem;}
.pa .board {background:white; border:1px solid #d7e0e7; border-radius:12px; padding:12px 14px;}
.pa .board h4 {font-size:.95rem; margin:0 0 6px; padding:0;}
.pa .board ol {margin:0; padding:0; list-style:none; counter-reset:rank;}
.pa .board li {display:flex; gap:8px; padding:4px 0; border-top:1px solid #eef2f5; font-size:.9rem;}
.pa .board li:first-child {border-top:none; font-weight:700;}
.pa .board li:before {counter-increment:rank; content:counter(rank); color:#52687b; width:1.1em;}
.pa .board li .nm {overflow:hidden; text-overflow:ellipsis; white-space:nowrap; min-width:0;}
.pa .board li .tm {color:#52687b; font-size:.8rem; align-self:center;}
.pa .board li strong {margin-left:auto; padding-left:8px;}
@media(max-width:900px) {
  .pa .tiles {grid-template-columns:repeat(5, minmax(0, 1fr));}
  .pa .leaders {grid-template-columns:repeat(2, minmax(0, 1fr));}
}
@media(max-width:640px) {
  [data-testid="stMainBlockContainer"] {padding:3.7rem .95rem 2rem;}
  .pa .mode {margin:0; width:100%;}
  .pa .scores {gap:5px;}
  .pa .score {padding:11px 8px; border-radius:9px;}
  .pa .label, .pa .score .muted, .pa .five .muted {font-size:.78rem;}
  .pa .num {font-size:1.36rem;}
  .pa .num small {display:block; font-size:.72rem;}
  .pa .result {gap:8px 15px;}
  .pa .tiles {gap:5px;}
  .pa .leaders {grid-template-columns:1fr;}
  .pa .tile {padding:8px;}
  .pa .tile b {font-size:1.2rem;}
}
</style>
"""

# A small basketball with two motion lines. The wordmark is ordinary selectable text.
MARK = """<svg aria-hidden="true" width="43" height="34" viewBox="0 0 43 34">
<path d="M1 14h15M5 21h11" stroke="#007767" stroke-width="3" stroke-linecap="round"/>
<g transform="rotate(-30 26 17)" fill="none" stroke="#142e43" stroke-width="1.8">
<circle cx="26" cy="17" r="15" fill="#ff924d"/>
<path d="M11 17h30M26 2v30M17 5Q27 17 17 29M35 5Q25 17 35 29"/></g></svg>"""


def panel(content: str) -> None:
    """Callers escape all dynamic names, teams and season strings."""
    st.markdown(f'<div class="pa">{content}</div>', unsafe_allow_html=True)


def verdict(mae: dict) -> str:
    best = min(mae.values())
    winners = [name for name, score in mae.items() if abs(score - best) < 1e-10]
    if len(winners) > 1:
        return "The lowest forecast error is a tie."
    if winners[0] == "baseline":
        return "The five-game average beats both models."
    margin = mae["baseline"] - best
    gap = f"{margin:.3f}" if margin >= 0.001 else "less than 0.001"
    return f"{METHODS[winners[0]]} beats the baseline by {gap} points."


def overview(report: dict) -> None:
    test = report["test"]
    first, last = pd.Timestamp(test["first_scored_date"]), pd.Timestamp(test["last_scored_date"])
    scope = "Season-to-date test set" if report["provenance"].get("season_to_date") else "Full test set"
    cards = []
    for key, name in METHODS.items():
        score = test["mae"][key]
        lead = abs(score - min(test["mae"].values())) < 1e-10
        diff = "Baseline" if key == "baseline" else f'{test["delta"][key]:+.3f} vs baseline'
        cards.append(
            f'<div class="score {"lead" if lead else ""}"><div class="label">{name}</div>'
            f'<div class="num">{score:.3f} <small>pts MAE</small></div>'
            f'<div class="muted">{diff}</div></div>'
        )
    panel(
        f'<div class="mast">{MARK}<span class="brand">PointsAhead</span>'
        f'<span class="mode">{MODES[report["mode"]]} &nbsp; / &nbsp; {escape(test["season"])}</span></div>'
        f'<h1>{verdict(test["mae"])}</h1>'
        f'<div class="muted">{scope} &nbsp; · &nbsp; {test["n"]:,} appearances &nbsp; · &nbsp; '
        f'{test["players"]:,} players &nbsp; · &nbsp; {first:%b %d, %Y} – {last:%b %d, %Y}</div>'
        f'<div class="scores">{"".join(cards)}</div>'
        '<div class="muted">Mean absolute error (MAE) measures how many points a forecast misses by '
        'on average. Lower is better.</div>'
    )


def trend(rows: pd.DataFrame, player: str, model: str, scope: str = "Selected range") -> None:
    label = METHODS[model]
    mae = rows[f"{model}_error"].mean()
    count = len(rows)
    panel(
        f'<div class="row"><div><strong>{escape(player)}</strong>'
        f'<div class="muted">{scope} &nbsp; · &nbsp; {count} {"game" if count == 1 else "games"}'
        f' &nbsp; · &nbsp; {mae:.2f} pts MAE</div></div>'
        f'<div class="legend"><span>Actual</span><span>{label}</span></div></div>'
    )
    data = rows[["game_date", "pts", model, f"{model}_error"]].assign(
        game_date=rows.game_date.dt.tz_localize("UTC"),
        date_label=rows.game_date.dt.strftime("%b %d, %Y"),
    )
    # UTC keeps calendar dates stable even when the visitor is west of Greenwich.
    base = alt.Chart(data).encode(
        x=alt.X("game_date:T", title=None, scale=alt.Scale(type="utc"),
                axis=alt.Axis(format="%b %d", tickCount=6, labelOverlap=True, grid=False))
    )
    actual = base.mark_line(color=TEAL, strokeWidth=2.3, point={"filled": True, "size": 28}).encode(
        y=alt.Y("pts:Q", title="Points", scale=alt.Scale(zero=True))
    )
    forecast = base.mark_line(color=ORANGE, strokeWidth=2.6, strokeDash=[7, 4],
                              point={"shape": "diamond", "size": 55} if count < 8 else False).encode(
        y=alt.Y(f"{model}:Q", title="Points")
    )
    hover = alt.selection_point(fields=["game_date"], nearest=True, on="pointerover",
                                clear="pointerout", empty=False)
    ruler = base.mark_rule(color=INK).encode(
        opacity=alt.condition(hover, alt.value(.35), alt.value(0)),
        tooltip=[alt.Tooltip("date_label:N", title="Game"),
                 alt.Tooltip("pts:Q", title="Actual"), alt.Tooltip(f"{model}:Q", title=label, format=".2f"),
                 alt.Tooltip(f"{model}_error:Q", title="Absolute error", format=".2f")],
    ).add_params(hover)
    chart = ((actual + forecast + ruler).properties(height=265)
             .configure_view(stroke=None)
             .configure_axis(gridColor="#e7edf1", labelColor="#52687b", titleColor=INK,
                             domain=False, ticks=False, titlePadding=10, labelPadding=7))
    st.altair_chart(chart, width="stretch", theme=None,
                    alt=f"{player} scored {rows.pts.min():.0f} to {rows.pts.max():.0f} points. "
                        f"{label} missed by {mae:.2f} points on average. See Error log for each game.")


def recent_five(games: pd.DataFrame) -> None:
    boxes = "".join(
        f'<div><span class="muted">{row.game_date:%b %d}</span><b>{row.pts:.0f}</b></div>'
        for row in games.tail(5).itertuples()
    )
    panel(f'<div class="five">{boxes}</div>')


def numbers(values: dict[str, str]) -> None:
    items = "".join(f'<div><span class="muted">{key}</span><strong>{val}</strong></div>'
                    for key, val in values.items())
    panel(f'<div class="result">{items}</div>')


def stat_tiles(values: dict[str, str]) -> None:
    """Labels and values are formatted numbers or fixed stat names."""
    tiles = "".join(f'<div class="tile"><span class="muted">{key}</span><b>{val}</b></div>'
                    for key, val in values.items())
    panel(f'<div class="tiles">{tiles}</div>')


def leader_boards(boards: dict[str, list[tuple[str, str, str]]]) -> None:
    """Each board lists (player, team, value). Names and teams are escaped here."""
    cards = []
    for title, rows in boards.items():
        items = "".join(f'<li><span class="nm">{escape(name)}</span><span class="tm">{escape(team)}</span>'
                        f"<strong>{value}</strong></li>"
                        for name, team, value in rows)
        cards.append(f'<div class="board"><h4>{escape(title)}</h4><ol>{items}</ol></div>')
    panel(f'<div class="leaders">{"".join(cards)}</div>')
