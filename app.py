import us
import math
import streamlit as st
from algorithms import *
from map_view import map_figure, render_zoomable_map

st.set_page_config(page_title="US Shortest Route", page_icon="🗽", layout="wide")

st.markdown(
    """<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700&display=swap');
html, body, .stApp, [data-testid="stSidebar"], input, button, textarea {
    font-family: Inter, 'Segoe UI', Arial, sans-serif;
}
.stApp [data-testid="stMarkdownContainer"], .stApp [data-testid="stMetric"],
.stApp [data-testid="stMetricValue"], .stApp h1, .stApp h2, .stApp h3,
.stApp [data-baseweb="select"] { font-family: Inter, 'Segoe UI', Arial, sans-serif; }
</style>""",
    unsafe_allow_html=True,
)


@st.cache_data
def dataset():
    cities, links = load_data()
    return cities, links, load_road_graph(cities, links)


try:
    cities, links, graph = dataset()
except (OSError, ValueError, KeyError, TypeError) as e:
    st.error(
        f"Driving data unavailable: {e}. Run python build_data.py, then python fetch_roads.py."
    )
    st.stop()

clat, clon = center(cities)
central, offset = nearest_city(cities, clat, clon)
st.title("US Shortest Route")
with st.sidebar:
    st.header("Route controls")
    ids = sorted(
        cities,
        key=lambda i: (
            us.states.lookup(cities[i]["state"]).name,
            cities[i]["name"].casefold(),
        ),
    )
    fmt = lambda i: cities[i]["name"]

    def endpoint(label, default, key):
        state = st.session_state
        saved_key = key + "_endpoint_location"
        previous = state.get(saved_key, {
            "mode": "City",
            "city": default,
            "lat": float(cities[default]["lat"]),
            "lon": float(cities[default]["lon"]),
        })
        mode = st.radio(
            f"{label} input",
            ["City", "Coordinates"] + (["Map center"] if key == "source" else []),
            index=0,
            key=key + "mode",
            horizontal=True,
        )
        # Restore the previous location before creating the new mode's widgets.
        # The snapshot is independent of Streamlit's temporary widget state.
        if mode != previous["mode"]:
            if mode == "City":
                state[key + "city"] = nearest_city(
                    cities, previous["lat"], previous["lon"]
                )[0]
            elif mode == "Coordinates":
                state[key + "lat"] = previous["lat"]
                state[key + "lon"] = previous["lon"]

        if mode == "Map center":
            i, lat, lon = central, float(clat), float(clon)
            st.caption(f"Center ({clat:.3f}, {clon:.3f}) → {fmt(central)}")
        elif mode == "City":
            if key + "city" not in state:
                state[key + "city"] = previous["city"]
            i = st.selectbox(label, ids, format_func=fmt, key=key + "city")
            lat, lon = float(cities[i]["lat"]), float(cities[i]["lon"])
        else:
            if key + "lat" not in state:
                state[key + "lat"] = previous["lat"]
            if key + "lon" not in state:
                state[key + "lon"] = previous["lon"]
            lat = st.number_input(
                f"{label} latitude", min_value=24.0, max_value=50.0,
                format="%.6f", key=key + "lat",
            )
            lon = st.number_input(
                f"{label} longitude", min_value=-125.0, max_value=-66.0,
                format="%.6f", key=key + "lon",
            )
            i, dist = nearest_city(cities, lat, lon)
            st.caption(f"Snapped to {fmt(i)} ({dist*MI_PER_KM:.1f} mi away)")
        state[saved_key] = {"mode": mode, "city": i, "lat": lat, "lon": lon}
        return i

    source = endpoint("Source", central, "source")
    target = endpoint(
        "Destination", "New York NY" if "New York NY" in cities else ids[-1], "target"
    )

full = dijkstra(graph, source)
d = dijkstra(graph, source, target)
a = astar(graph, cities, source, target)

cols = st.columns(2)
for col, label, result in zip(cols, ["Dijkstra", "A*"], [d, a]):
    with col.container(border=True):
        st.metric(
            label,
            (
                f"{result.distance * MI_PER_KM:,.1f} mi"
                if math.isfinite(result.distance)
                else "Unreachable"
            ),
        )
        st.caption(f"{len(result.order)} vertices explored")


mode = (
    st.segmented_control(
        "Visualization",
        [
            "Original graph",
            "Distance from source",
            "Dijkstra search",
            "A* search",
            "Driving distance",
        ],
        default="Distance from source",
        selection_mode="single",
        key="visualization_mode",
    )
    or "Distance from source"
)

distance_limit = None

if mode == "Driving distance":
    max_miles = max(full.distances[i] * MI_PER_KM for i in full.order)

    slider_max = max(50, math.ceil(max_miles / 50) * 50)

    distance_limit = st.slider(
        "Maximum driving distance (mi)",
        min_value=0,
        max_value=slider_max,
        value=min(500, slider_max),
        step=50,
    )

    reachable = [
        i for i in full.order if full.distances[i] * MI_PER_KM <= distance_limit
    ]

    farthest = max(reachable, key=lambda i: full.distances[i])

    c1, c2, c3 = st.columns(3)

    c1.metric("Cities within range", f"{len(reachable):,}")

    c2.metric("Coverage", f"{len(reachable) / len(cities):.2%}")

    c3.metric("Farthest city", cities[farthest]["name"])

    c3.caption(f"{full.distances[farthest] * MI_PER_KM:,.1f} mi")

render_zoomable_map(
    map_figure(
        cities,
        graph,
        links,
        source,
        target,
        full,
        d,
        a,
        mode,
        distance_limit=distance_limit,
    )
)


st.subheader("Vertices explored")
max_explored = max(len(d.order), len(a.order), 1)
for label, result, color in [("Dijkstra", d, "#345b7b"), ("A*", a, "#159c80")]:
    count = len(result.order)
    percent = 100 * count / max_explored
    st.markdown(
        f"""
    <div style="display:flex;align-items:center;gap:12px;margin:8px 0;">
        <span style="width:72px;flex-shrink:0;font-size:14px;">{label}</span>
        <div style="flex:1;height:12px;background:#e4ebf1;border-radius:8px;overflow:hidden;">
            <div style="width:{percent:.4f}%;height:100%;background:{color};border-radius:8px;"></div>
        </div>
        <span style="min-width:90px;text-align:right;font-size:13px;">{count:,}</span>
    </div>
    """,
        unsafe_allow_html=True,
    )


from itertools import groupby

st.subheader("Route itinerary")


def display_route(result):
    if not result.path:
        st.warning("No route available")
        return

    path = result.path
    cumulative = 0.0
    rows = []

    for j, i in enumerate(path):
        edge_distance = graph[path[j - 1]][i] * MI_PER_KM if j > 0 else 0.0

        cumulative += edge_distance

        rows.append(
            {
                "Stop": j + 1,
                "City": cities[i]["name"],
                "State": cities[i]["state"],
                "Leg (mi)": round(edge_distance, 1),
                "Total (mi)": round(cumulative, 1),
            }
        )

    states = list(dict.fromkeys(row["State"] for row in rows))

    c1, c2, c3 = st.columns(3)
    c1.metric("Total distance", f"{cumulative:,.1f} mi")
    c2.metric("Cities along route", f"{len(path):,}")
    c3.metric("States visited", len(states))

    st.markdown(f"**{cities[path[0]]['name']}**" f" → **{cities[path[-1]]['name']}**")

    st.caption(" → ".join(us.states.lookup(state).name for state in states))

    for state, group in groupby(rows, key=lambda row: row["State"]):
        stops = list(group)
        state_name = us.states.lookup(state).name
        mileage = sum(row["Leg (mi)"] for row in stops)

        with st.expander(f"{state_name} · {len(stops)} cities" f" · {mileage:,.1f} mi"):
            st.dataframe(
                [{k: v for k, v in row.items() if k != "State"} for row in stops],
                hide_index=True,
                use_container_width=True,
            )


if d.path and d.path == a.path:
    st.success("Dijkstra and A* found the same route.")
    display_route(d)
else:
    tab_d, tab_a = st.tabs(["Dijkstra", "A*"])

    with tab_d:
        display_route(d)

    with tab_a:
        display_route(a)
