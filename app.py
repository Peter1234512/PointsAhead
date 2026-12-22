"""Run with streamlit run app.py. Training happens only in the command line pipeline."""

from functools import partial
from html import escape
from pathlib import Path
from zipfile import BadZipFile

import pandas as pd
import streamlit as st

from pointsahead import explorer
from pointsahead.artifacts import load_run, run_token
from pointsahead.public_season import PUBLIC_SEASON, load_public_season
from pointsahead.refresh_audit import comparisons
from pointsahead.snapshots import HOSTED_DEMO_BUNDLE, load_bundled_demo, selected_run
from pointsahead.ui import (METHODS, STYLE, leader_boards, numbers, overview, panel,
                            recent_five, stat_tiles, trend)


@st.cache_data(show_spinner=False, max_entries=3)
def saved_run(root: Path, token: str):
    """Invalidate the cache when any of the saved artifacts changes."""
    return load_run(root)


@st.cache_data(show_spinner=False, max_entries=1)
def bundled_demo(modified_ns: int):
    return load_bundled_demo(HOSTED_DEMO_BUNDLE)


@st.cache_data(show_spinner=False, max_entries=1)
def public_season(modified_ns: int):
    return load_public_season()


VIEWS = ("Player", "League stats")
PERCENT = ("FG%", "3P%", "FT%", "TS%")
BOARDS = {"Points": "PTS", "Rebounds": "REB", "Assists": "AST",
          "Steals": "STL", "Blocks": "BLK", "Three-pointers made": "3PM"}


@st.cache_data(show_spinner=False, max_entries=1)
def public_games(modified_ns: int):
    return explorer.season_games(public_season(modified_ns)["players"])


def long_date(day) -> str:
    day = pd.Timestamp(day)
    return f"{day:%B} {day.day}, {day.year}"


def percent(value) -> str:
    return "—" if pd.isna(value) else f"{value:.1f}"


def stat_config(per_game: bool = True) -> dict:
    """Averages to one decimal, totals as whole numbers, percentages on a 0–100 scale."""
    number = "%.1f" if per_game else "%.0f"
    config = {col: st.column_config.NumberColumn(format=number)
              for col in explorer.COLUMNS if col not in ("GP", *PERCENT)}
    config.update({col: st.column_config.NumberColumn(format="%.1f") for col in PERCENT})
    config["+/-"] = st.column_config.NumberColumn(format="%+.1f" if per_game else "%+.0f")
    return config


def open_player(labels: list[str]) -> None:
    """Runs before the next script pass, so it may set the picker and view."""
    rows = st.session_state["league_table"].selection.rows
    if rows:
        st.session_state["nba_player"] = labels[rows[0]]
        st.session_state["nba_view"] = "Player"


def player_view(season, games):
    test = season["test"]
    roster = explorer.roster(season["players"])
    names = list(roster)
    if st.session_state.get("nba_player") not in roster:
        st.session_state["nba_player"] = "Stephen Curry" if "Stephen Curry" in roster else names[0]
    pick, choose = st.columns([1.4, 1])
    selected = pick.selectbox("Player", names, key="nba_player")
    methods = {label: key for key, label in METHODS.items()}
    method = methods[choose.selectbox("Forecast method", list(methods), index=1, key="nba_method")]
    player = roster[selected]
    rows = games[games.player == selected].sort_values("game_date")
    line = explorer.stat_lines(rows, "player").iloc[0]
    totals = explorer.stat_lines(rows, "player", per_game=False).iloc[0]
    count = player["appearances"]
    panel(f'<div class="player"><h3>{escape(player["name"])}</h3><span class="muted">'
          f'{escape(player["team"])} &nbsp;·&nbsp; {count} {"game" if count == 1 else "games"} '
          f'&nbsp;·&nbsp; Last appearance {long_date(player["last_appearance"])}</span></div>')
    stat_tiles({"PTS": f"{line.PTS:.1f}", "REB": f"{line.REB:.1f}", "AST": f"{line.AST:.1f}",
                "STL": f"{line.STL:.1f}", "BLK": f"{line.BLK:.1f}", "MIN": f"{line.MIN:.1f}",
                "FG%": percent(line["FG%"]), "3P%": percent(line["3P%"]),
                "FT%": percent(line["FT%"]), "+/-": f"{line['+/-']:+.1f}"})
    st.caption(f"Per-game averages · Season totals: {totals.PTS:,.0f} points, {totals.REB:,.0f} rebounds, "
               f"{totals.AST:,.0f} assists, {totals.STL:,.0f} steals, {totals.BLK:,.0f} blocks, "
               f"{totals['3PM']:,.0f} three-pointers and {totals.MIN:,.0f} minutes.")

    with st.container(border=True):
        st.subheader("Splits")
        st.dataframe(explorer.splits(rows), hide_index=True, width="stretch",
                     column_config={"Split": st.column_config.TextColumn(pinned=True), **stat_config()})
        st.caption("Per-game averages. Shooting percentages divide total makes by total attempts. "
                   "TS% is true shooting: points ÷ (2 × (FGA + 0.44 × FTA)).")

    with st.container(border=True):
        st.subheader("Next appearance")
        if player["next"]:
            numbers({label: f"{player['next'][m]:.2f} pts" for m, label in METHODS.items()})
            st.caption("Estimated points if the player appears again this season, "
                       "using games completed through their last appearance.")
        else:
            st.info(f"This player has {count} of the five appearances needed for a "
                    "next-appearance forecast.")

    evaluated = rows.dropna(subset=list(METHODS)).assign(
        **{f"{m}_error": lambda d, m=m: (d.pts - d[m]).abs() for m in METHODS})
    with st.container(border=True, key="trend"):
        if evaluated.empty:
            st.info("Pregame forecasts start with the sixth appearance. "
                    "The game log below has every box score so far.")
        else:
            trend(evaluated, player["name"], method, "Season to date")
            st.caption(f"{len(evaluated)} evaluated appearances · Mean absolute error in points")
            numbers({label: f"{player['mae'][m]:.2f}" for m, label in METHODS.items()})

    with st.container(border=True):
        st.subheader("Game log")
        # Size the table to its rows so the whole season shows without an inner scrollbar.
        st.dataframe(explorer.game_log(rows), hide_index=True, width="stretch",
                     height=35 * (len(rows) + 1) + 3, column_config={
            "Game": st.column_config.DateColumn(format="YYYY-MM-DD", pinned=True),
            **{col: st.column_config.NumberColumn(format="%.1f") for col in PERCENT[:3]},
            "+/-": st.column_config.NumberColumn(format="%+d"),
            **{label: st.column_config.NumberColumn(format="%.2f") for label in METHODS.values()},
            "Box score": st.column_config.LinkColumn(display_text="NBA box score"),
        })
        st.caption("Most recent first. Forecasts are pregame estimates from the five earlier "
                   "appearances and start with the sixth game.")
    st.link_button("Official NBA game log",
                   f"https://www.nba.com/stats/player/{player['id']}/boxscores-traditional"
                   f"?Season={test['season']}&SeasonType=Regular+Season")


def league_view(season, games):
    test = season["test"]
    mode, search, team_pick, minimum = st.columns([0.9, 1.2, 1.2, 1.1])
    per_game = mode.radio("Show", ["Per game", "Totals"], horizontal=True, key="league_mode") == "Per game"
    query = search.text_input("Search players", key="league_query", placeholder="Any name")
    teams = team_pick.multiselect("Teams", sorted(games.team.unique()), key="league_teams",
                                  placeholder="All teams")
    most = int(games.groupby("player").size().max())
    floor = minimum.slider("Minimum games", 1, most, min(10, most), key="league_min")
    table = explorer.league_table(games, season["players"], per_game=per_game)
    table = table[table.GP.ge(floor) & (table.Team.isin(teams) if teams else True)]
    unit = "per game" if per_game else "season total"
    st.subheader(f"League leaders · {unit}")
    st.caption(f"Players with at least {floor} {'game' if floor == 1 else 'games'}"
               f"{' on ' + ', '.join(teams) if teams else ''}.")
    if table.empty:
        st.info("No player matches these filters. Lower the minimum games or clear the team filter.")
        return
    number = "{:.1f}" if per_game else "{:,.0f}"
    leader_boards({title: [(row.Player, row.Team, number.format(row[col]))
                           for _, row in explorer.leaders(table, col).iterrows()]
                   for title, col in BOARDS.items()})

    if query.strip():
        table = table[table.Player.str.contains(query.strip(), case=False, regex=False)]
    table = table.sort_values(["PTS", "Player"], ascending=[False, True]).reset_index(drop=True)
    st.subheader("All player stats")
    st.dataframe(table, hide_index=True, width="stretch", height=560, key="league_table",
                 on_select=partial(open_player, table.Player.tolist()), selection_mode="single-row",
                 column_config={"Player": st.column_config.TextColumn(pinned=True),
                                **stat_config(per_game),
                                "Next forecast": st.column_config.NumberColumn(format="%.1f"),
                                "Forecast MAE": st.column_config.NumberColumn(format="%.2f")})
    st.caption(f"{len(table):,} of {test['all_players']:,} players · Sorted by points. Select a column "
               "heading to re-sort, or a row to open that player. Team is the latest team. "
               "Next forecast and Forecast MAE use linear regression.")


def show_public_season(season):
    overview(season)
    test = season["test"]
    panel(f'<div class="fresh"><span><b>Season to date</b> · Completed games through '
          f'{long_date(test["end"])}</span><span>{test["games"]:,} games</span>'
          f'<span>{test["appearances"]:,} appearances</span><span>{test["all_players"]:,} players</span>'
          f'<span>Box scores from provider revision {escape(season["revision"][:7])}</span></div>')
    games = public_games(PUBLIC_SEASON.stat().st_mtime_ns)
    view = st.radio("View", VIEWS, horizontal=True, key="nba_view", label_visibility="collapsed")
    if view == "Player":
        player_view(season, games)
    else:
        league_view(season, games)
    st.caption(f"[Season data source](https://huggingface.co/datasets/cbratkovics/nba-game-logs/"
               f"blob/{season['revision']}/README.md) · Box scores as published by the provider. "
               "PointsAhead calculates averages, percentages, forecasts and errors from the saved run.")


def controls(history, predictions, bounds, mode):
    names = history.drop_duplicates("player_id", keep="last").set_index("player_id").player_name
    repeated = names.duplicated(keep=False)
    names = names.where(~repeated, names + " · " + names.index.astype(str)).sort_values()
    default = predictions.player_id.value_counts().index[0]
    if mode == "nba" and "Stephen Curry" in names.values:
        default = names[names == "Stephen Curry"].index[0]

    player_col, model_col, date_col = st.columns([1, 1, 1.2])
    name = player_col.selectbox("Player", names.tolist(), index=names.index.get_loc(default),
                                key="player")
    methods = {label: key for key, label in METHODS.items()}
    method = model_col.selectbox("Forecast method", list(methods), index=1, key="method")
    dates = date_col.date_input("Game dates", value=bounds, min_value=bounds[0], max_value=bounds[1],
                                key="range", format="YYYY-MM-DD")
    return name, names[names == name].index[0], methods[method], dates


def inspect_game(rows, games, method):
    options = rows.sort_values("game_date", ascending=False).reset_index(drop=True)
    labels = options.game_date.dt.strftime("%b %d, %Y") + "  ·  " + options.team
    chosen = st.selectbox("Game to inspect", labels.tolist(), key="inspect")
    row = options[labels == chosen].iloc[0]
    before = games[games.game_date < row.game_date].tail(5)
    if len(before) < 5 or abs(before.pts.mean() - row.baseline) > 1e-8:
        st.error("Game history and forecasts disagree. Rebuild the run before comparing scores.")
        return
    st.caption("Five previous appearances in this season, oldest first. These can precede the selected range.")
    recent_five(before)
    values = {"Five-game average": f"{row.baseline:.1f}"}
    if method != "baseline":
        values[METHODS[method]] = f"{row[method]:.2f}"
    values["Actual points"] = f"{row.pts:.0f}"
    values["Absolute error"] = f"{row[method + '_error']:.2f}"
    numbers(values)
    st.caption(f"Game ID {row.game_id} · Forecasts use only completed games. Errors use unrounded predictions.")


def next_appearance(games, bounds, cutoff, method):
    earliest = max(bounds[0], (pd.Timestamp(cutoff) + pd.Timedelta(days=1)).date())
    if earliest > bounds[1]:
        st.warning("No dates after the training cutoff are available in this season.")
        return
    chosen = st.date_input("As of the end of", min_value=earliest, max_value=bounds[1],
                           value=earliest + (bounds[1] - earliest) // 2, key="as_of",
                           format="YYYY-MM-DD", required=True)
    st.caption(f"Training cutoff {cutoff} · This date is independent of the chart range. "
               "The estimate assumes another appearance in this season. No upcoming game is confirmed.")
    completed = games[games.game_date <= pd.Timestamp(chosen)]
    if len(completed) < 5:
        st.info(f"Five completed appearances are required. This player has {len(completed)} through that date.")
        return
    latest = completed.iloc[-1]
    recent_five(completed)
    values = {METHODS[method]: f"{latest['next_' + method]:.2f} pts"}
    if method != "baseline":
        values["Five-game average"] = f"{latest.next_baseline:.1f} pts"
    numbers(values)
    st.caption(f"Most recent appearance on {latest.game_date:%b %d, %Y} · "
               f"{len(completed)} completed appearances through {chosen:%b %d, %Y}.")


def error_log(rows, method):
    error = f"{method}_error"
    log = rows.sort_values(error, ascending=False)[["game_date", error, "pts", method, "team"]]
    log = log.rename(columns={"game_date": "Game", "team": "Team", "pts": "Actual",
                              method: METHODS[method], error: "Absolute error"})
    st.caption(f"{METHODS[method]} · Largest misses first. Select a column heading to change the order.")
    st.dataframe(log, hide_index=True, width="stretch", column_config={
        "Game": st.column_config.DateColumn(format="YYYY-MM-DD", width=108),
        METHODS[method]: st.column_config.NumberColumn("Forecast", format="%.2f", width=92),
        "Absolute error": st.column_config.NumberColumn("Miss (pts)", format="%.2f", width=94),
        "Actual": st.column_config.NumberColumn(width=75),
    })


def refresh_details(report):
    summary = report["refresh"]
    pin = report["provenance"]["files"][-1]
    minutes = report["audit"]["seasons"][report["test"]["season"]]["minutes"]
    totals = minutes["as_supplied"]
    previous = summary["vs_previous"]
    change = previous["delta"]
    with st.expander(f"Refresh · {change['games']:+,} games and {change['appearances']:+,} appearances "
                     f"since the prior snapshot · {len(minutes['discrepancies'])} flagged team totals"):
        st.caption(f"Provider revision `{pin['revision']}` · Retrieved {pin['retrieved_at'][:10]} UTC")
        for label, comparison in comparisons(summary):
            delta = comparison["delta"]
            st.write(f"**{label}** · {comparison['cutoff']} · `{comparison['revision'][:10]}` · "
                     f"{delta['games']:+,} games · {delta['appearances']:+,} appearances · "
                     f"{delta['players']:+,} players · {delta['scored']:+,} scored appearances · "
                     f"{comparison['corrected_appearances']:,} corrections")
        st.caption(f"{totals['team_games_over_three_seconds']} of {totals['team_games']:,} team totals "
                   f"differ by over three seconds. Largest absolute difference {totals['max_seconds']:g}s. "
                   "A negative difference means fewer minutes than expected.")
        if minutes["discrepancies"]:
            st.dataframe(pd.DataFrame(minutes["discrepancies"]).rename(columns={
                "date": "Date", "game_id": "Game ID", "team": "Team", "actual_minutes": "Minutes",
                "expected_minutes": "Expected minutes", "difference_seconds": "Difference (s)",
            }), hide_index=True, width="stretch")


def main():
    st.set_page_config(page_title="PointsAhead · Scoring forecasts", layout="wide")
    st.html(STYLE)
    root = selected_run()
    if root is None:
        view = st.sidebar.radio("Dataset", ["NBA season", "Synthetic demo"], key="dataset")
        if view == "NBA season":
            try:
                season = public_season(PUBLIC_SEASON.stat().st_mtime_ns)
            except (OSError, EOFError, ValueError):
                st.error("The published NBA season could not be loaded.")
                return
            show_public_season(season)
            return
    try:
        if root is None:
            report, history, predictions = bundled_demo(HOSTED_DEMO_BUNDLE.stat().st_mtime_ns)
        else:
            report, history, predictions = saved_run(root, run_token(root))
    except (OSError, ValueError, BadZipFile) as exc:
        st.title("PointsAhead")
        st.error("The saved run is missing, unreadable or out of date.")
        st.text(str(exc))
        st.write("Rebuild the selected run in a terminal, then refresh this page. "
                 "For the default NBA run, use the following command.")
        st.code("python -m pointsahead nba", language="bash")
        st.write("For an offline synthetic demo, run both commands in a separate terminal.")
        st.code("python -m pointsahead demo\nPOINTSAHEAD_RUN=runs/demo streamlit run app.py", language="bash")
        return

    overview(report)
    if report["mode"] == "demo":
        st.info("Synthetic demo · All players, games and scores are invented.")
    demo_refresh = report.get("demo_refresh")
    if demo_refresh:
        cutoff = report["test"]["end"]
        st.caption(f"Fictional season-to-date snapshot through {cutoff}.")
        with st.expander(f"Demo refresh · +{demo_refresh['added_games']} fictional games"):
            st.write(f"From {demo_refresh['previous_cutoff']} through {cutoff}, the demo added "
                     f"{demo_refresh['added_appearances']} fictional player appearances.")
    elif report["provenance"].get("season_to_date"):
        st.info(f"Season-to-date snapshot · Completed games through {report['test']['end']}.")
    if "refresh" in report:
        refresh_details(report)
    panel("<h2>Player explorer</h2>")
    bounds = tuple(pd.Timestamp(report["test"][key]).date() for key in ("start", "end"))
    name, player, method, dates = controls(history, predictions, bounds, report["mode"])
    games = history[history.player_id == player].sort_values("game_date")
    if len(dates) != 2:
        st.info("Select an end date to complete the range.")
        return
    rows = predictions[(predictions.player_id == player) &
                       predictions.game_date.between(*map(pd.Timestamp, dates))].sort_values("game_date")
    if rows.empty:
        st.info("No evaluated appearances in this selection. Try another player or widen the date range. "
                "Each player needs five earlier appearances in the same season.")
    else:
        with st.container(border=True, key="trend"):
            trend(rows, name, method)

    with st.container(border=True, key="detail"):
        replay, future, errors = st.tabs(["Game replay", "Next appearance", "Error log"])
        with replay:
            if rows.empty:
                st.caption("No game in the selected range has a saved forecast.")
            else:
                inspect_game(rows, games, method)
        with future:
            next_appearance(games, bounds, report["training_cutoff"], method)
        with errors:
            if rows.empty:
                st.caption("No errors to display.")
            else:
                error_log(rows, method)
    st.caption("Historical replay · Predictions assume the player takes the court. "
               "Missed games do not count as zero points.")


if __name__ == "__main__":
    main()
