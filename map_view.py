from algorithms import ROOT, inf, MI_PER_KM
from math import radians, log, tan, pi
import json
from functools import lru_cache

WORLD_WIDTH = 2 * pi * 6378.137
import plotly.graph_objects as go
from plotly.colors import sample_colorscale


def project(lat, lon):
    lat = max(-85.0511287798066, min(85.0511287798066, lat))
    return 6378.137 * radians(lon), 6378.137 * log(tan(pi / 4 + radians(lat) / 2))


@lru_cache(maxsize=1)
def projected_boundaries(version):
    bound = json.loads((ROOT / "data/boundaries.json").read_text())
    result = {}
    for kind, segments in bound.items():
        x, y = [], []
        for seg in segments:
            previous = None
            for lon, lat in seg:
                if previous is not None:
                    lon += 360 * round((previous - lon) / 360)
                previous = lon
                u, v = project(lat, lon)
                x.append(u); y.append(v)
            x.append(None); y.append(None)
        result[kind] = (x, y)
    return result


def map_figure(
    cities,
    graph,
    links,
    source,
    target,
    full,
    d,
    a,
    mode,
    units="mi",
    show_labels=False,
    distance_limit=None,
):
    factor = MI_PER_KM if units == "mi" else 1.0
    xy = {i: project(c["lat"], c["lon"]) for i, c in cities.items()}
    fig = go.Figure()
    bound = projected_boundaries((ROOT / "data/boundaries.json").stat().st_mtime_ns)

    def lines(pairs, color, width, name=None, dash="solid"):
        x = []
        y = []
        for u, v in pairs:
            x.extend([xy[u][0], xy[v][0], None])
            y.extend([xy[u][1], xy[v][1], None])
        if x:
            fig.add_trace(
                go.Scattergl(
                    x=x,
                    y=y,
                    mode="lines",
                    line=dict(color=color, width=width, dash=dash),
                    name=name,
                    showlegend=name is not None,
                    hoverinfo="skip",
                )
            )

    for kind, color, width in [
        ("states", "#c4cdd8", 0.8),
        ("countries", "#8291a1", 1.0),
        ("coast", "#8291a1", 1.1),
    ]:
        x, y = bound[kind]
        fig.add_trace(
            go.Scattergl(
                x=x,
                y=y,
                mode="lines",
                line=dict(color=color, width=width),
                hoverinfo="skip",
                showlegend=False,
            )
        )
    active_links = [
        e for e in links if e["b"] in graph[e["a"]] or e["a"] in graph[e["b"]]
    ]
    
    maxdist = max([full.distances[u] for u in full.order] + [1])
    scale = "Turbo"

    if mode == "Original graph":
        lines(
            [(e["a"], e["b"]) for e in active_links],
            "#6489B5",
            1.25,
            "City connections",
        )

    elif mode == "Driving distance":
        limit = float(
            distance_limit if distance_limit is not None else 500
        )

        reachable = {
            i for i in full.order
            if full.distances[i] * factor <= limit
        }

        green_edges = []
        gray_edges = []

        for e in active_links:
            u, v = e["a"], e["b"]

            if u in reachable and v in reachable:
                green_edges.append((u, v))
            else:
                gray_edges.append((u, v))

        lines(gray_edges, "#b7c1cc", 1.25)
        lines(green_edges, "#45A88B", 1.25)

    else:
        search = (
            full if mode == "Distance from source"
            else d if mode == "Dijkstra search"
            else a
        )

        explored = set(search.order)

        num_bins = 32
        bins = [[] for _ in range(num_bins)]
        gray_edges = []

        for e in active_links:
            u, v = e["a"], e["b"]

            if u not in explored or v not in explored:
                gray_edges.append((u, v))
                continue

            du = full.distances[u]
            dv = full.distances[v]

            distance = (du + dv) / 2
            normalized = min(1.0, distance / maxdist)
            index = min(num_bins - 1, int(normalized * num_bins))

            bins[index].append((u, v))

        lines(gray_edges, "#b7c1cc", 1.25)

        for k, pairs in enumerate(bins):
            color = sample_colorscale(
                scale, [(k + 0.5) / num_bins]
            )[0]

            lines(pairs, color, 1.25)
    mx = []
    my = []
    tips = []
    for e in active_links:
        u, v = e["a"], e["b"]
        mx.append((xy[u][0] + xy[v][0]) / 2)
        my.append((xy[u][1] + xy[v][1]) / 2)
        fmt = lambda w: "Unavailable" if w is None else f"{w*factor:,.1f} {units}"
        tips.append(
            f'{cities[u]["name"]} ↔ {cities[v]["name"]}<br>{e["corridor"]}<br>Forward: {fmt(graph[u].get(v))}<br>Reverse: {fmt(graph[v].get(u))}'
        )
    fig.add_trace(
        go.Scattergl(
            x=mx,
            y=my,
            mode="markers",
            marker=dict(size=9, color="rgba(0,0,0,0)"),
            text=tips,
            hovertemplate="%{text}<extra></extra>",
            showlegend=False,
        )
    )

    def gradient(pairs, width):
        for k in range(12):
            p = [
                (u, v)
                for u, v in pairs
                if min(11, int(12 * full.distances[v] / maxdist)) == k
            ]
            lines(p, sample_colorscale(scale, [(k + 0.5) / 12])[0], width)

    if mode == "Distance from source":
        gradient([(u, v) for v, u in full.predecessors.items()], 2.5)
    ids = list(cities)

    def nodes(sub, marker, name, search=None):
        if not sub:
            return
        tips = []
        order = {v: j + 1 for j, v in enumerate(search.order)} if search else {}
        for i in sub:
            text = f'{cities[i]["name"]}<br>Source distance: ' + (
                f"{full.distances[i]*factor:,.1f} {units}"
                if full.distances[i] < inf
                else "Unreachable"
            )
            if i in order:
                text += f"<br>Explored #{order[i]}"
            tips.append(text)
        fig.add_trace(
            go.Scattergl(
                x=[xy[i][0] for i in sub],
                y=[xy[i][1] for i in sub],
                mode="markers+text" if show_labels else "markers",
                text=[cities[i]["name"] if show_labels else "" for i in sub],
                textposition="top center",
                textfont=dict(size=9, color="#263747"),
                customdata=tips,
                hovertemplate="%{customdata}<extra></extra>",
                marker=marker,
                name=name,
            )
        )

    if mode in ["Distance from source", "Dijkstra search", "A* search"]:
        search = (
            full
            if mode == "Distance from source"
            else (d if mode == "Dijkstra search" else a)
        )
        active = search.order
        active_set = set(active)
        nodes(
            [i for i in ids if i not in active_set],
            dict(size=3, color="#b7c1cc"),
            "Unexplored / unreachable",
        )
        nodes(
            active,
            dict(
                size=4,
                color=[full.distances[i] * factor for i in active],
                colorscale=scale,
                cmin=0,
                cmax=maxdist * factor,
                colorbar=dict(title=f"Distance ({units})", thickness=13),
                showscale=True,
            ),
            "Explored cities",
            search,
        )
    elif mode == "Driving distance":
        limit = float(distance_limit if distance_limit is not None else 500)
        reachable = {i for i in full.order if full.distances[i] * factor <= limit}
        nodes([i for i in ids if i not in reachable], dict(size=3, color="#b7c1cc"), "Outside range / unreachable")
        nodes([i for i in full.order if i in reachable], dict(size=4, color="#159c80"), "Within driving distance")
    else:
        nodes(ids, dict(size=4, color="#285e80"), "Cities")
    result = a if mode == "A* search" else d
    route_name = "A* shortest path" if mode == "A* search" else "Dijkstra shortest path"
    if result.path and mode in ("Dijkstra search", "A* search"):
        route_x = [xy[i][0] for i in result.path]
        route_y = [xy[i][1] for i in result.path]
        fig.add_trace(go.Scattergl(
            x=route_x, y=route_y, mode="lines",
            line=dict(color="#ffffff", width=9),
            hoverinfo="skip", showlegend=False,
        ))
        fig.add_trace(go.Scattergl(
            x=route_x, y=route_y, mode="lines",
            line=dict(color="#151515", width=5),
            name=route_name,
            text=[f'{j + 1}. {cities[i]["name"]}' for j, i in enumerate(result.path)],
            hovertemplate="%{text}<extra></extra>",
        ))
        intermediate = result.path[1:-1]
        fig.add_trace(go.Scattergl(
            x=[xy[i][0] for i in intermediate],
            y=[xy[i][1] for i in intermediate],
            mode="markers",
            marker=dict(size=0, color="#151515", line=dict(width=0)),
            visible=False,
            text=[f'{j + 2}. {cities[i]["name"]}' for j, i in enumerate(intermediate)],
            hovertemplate="%{text}<extra></extra>",
            showlegend=False,
            name="Route vertices",
        ))
    
    for i, label, color, symbol in [
        (source, "Source", "#13966b", "diamond"),
        (target, "Destination", "#e4572e", "star"),
    ]:
        if mode == "Driving distance" and label == "Destination":
            continue

        fig.add_trace(
            go.Scatter(
                x=[xy[i][0]],
                y=[xy[i][1]],
                mode="markers",
                marker=dict(
                    size=0,
                    opacity=0,
                    color=color,
                    symbol=symbol,
                    line=dict(color="white", width=1.5),
                ),
                name=label,
                hovertemplate=f'{label}: {cities[i]["name"]}<extra></extra>',
            )
        )

        fig.add_annotation(
            x=xy[i][0],
            y=xy[i][1],
            xref="x",
            yref="y",
            text=cities[i]["name"],
            showarrow=False,
            xanchor="center",
            yanchor="bottom",
            yshift=12,
            font=dict(
                family="Inter, Segoe UI, Arial, sans-serif",
                size=14,
                color="#172a3a",
            ),
            bgcolor="rgba(0,0,0,0)",
            borderpad=0,
            captureevents=False,
        )


    fig.update_layout(
        height=600,
        margin=dict(l=4, r=4, t=8, b=20),
        plot_bgcolor="#f5f8fb",
        paper_bgcolor="#f5f8fb",
        font=dict(color="#25384b"),
        legend=dict(orientation="h", y=-0.03, x=0, font=dict(size=11)),
        xaxis=dict(visible=False, range=[min(x for x,y in xy.values())-100, max(x for x,y in xy.values())+100]),
        yaxis=dict(visible=False, range=[min(y for x,y in xy.values())-100, max(y for x,y in xy.values())+100], scaleanchor="x", scaleratio=1),
        hovermode="closest",
        dragmode="pan",
    )
    return fig


def render_zoomable_map(fig):
    """Render Plotly with client-side route marker visibility on zoom."""
    import streamlit.components.v1 as components

    script = r"""
    const gd = document.getElementById('{plot_id}');
    let idx = gd.data.map((t,i) => t.name === 'Route vertices' ? i : -1).filter(i => i >= 0);
    let endpoints = gd.data.map((t, i) => ['Source', 'Destination'].includes(t.name) ? i : -1).filter(i => i >= 0);
    let previous = -1;
    function updateMarkers() {
        idx = gd.data.map((t,i)=>t.name === 'Route vertices' ? i : -1).filter(i=>i>=0);
        endpoints = gd.data.map((t,i)=>['Source','Destination'].includes(t.name)?i:-1).filter(i=>i>=0);
        const range = gd._fullLayout.xaxis.range;
        const yr = gd._fullLayout.yaxis.range;
        const centerY = (yr[0] + yr[1]) / 2;
        const scale = 1 / Math.cosh(centerY / 6378.137);
        const miles = Math.abs(range[1] - range[0]) * scale * 0.621371;
        const level = miles > 500 ? 0 : miles > 150 ? 1 : 2;
        if (level === previous) return;
        previous = level;
        if (idx.length) {
            Plotly.restyle(gd, {'visible': level > 0, 'marker.size': [0, 7, 11][level]}, idx);
        }
        if (endpoints.length) {
            Plotly.restyle(gd, {'marker.size': [0, 12, 17][level], 'marker.opacity': level > 0 ? 1 : 0}, endpoints);
        }
    }
    const world = 2 * Math.PI * 6378.137;
    const originals = gd.data.slice();
    const annotations = (gd.layout.annotations || []).slice();
    const bounds = originals.map(t => {
        let lo = Infinity, hi = -Infinity;
        for (const x of t.x || []) if (x != null && Number.isFinite(x)) {
            lo = Math.min(lo,x); hi = Math.max(hi,x);
        }
        return [lo,hi];
    });
    let copies = [], signature = '', busy = false, pending = false;
    async function wrapWorld() {
        if (busy) { pending = true; return; }
        busy = true;
        try {
            const xr = gd._fullLayout.xaxis.range;
            const center = (xr[0]+xr[1])/2;
            const normalized = ((center+world/2)%world+world)%world-world/2;
            const width = Math.min(Math.abs(xr[1]-xr[0]),world*2);
            const lo = normalized-width/2, hi = normalized+width/2;
            if (Math.abs(center-normalized)>0.001 || Math.abs(xr[1]-xr[0])>world*2+0.001)
                await Plotly.relayout(gd, {'xaxis.range':[lo,hi]});
            const wanted = [];
            for (const shift of [-world,world]) for (let i=0;i<originals.length;i++) {
                if (bounds[i][1]+shift>=lo && bounds[i][0]+shift<=hi) wanted.push([i,shift]);
            }
            const key = JSON.stringify(wanted);
            if (key !== signature) {
                if (copies.length) await Plotly.deleteTraces(gd,copies);
                const extra = wanted.map(([i,shift]) => {
                    const t = originals[i];
                    return {...t, x:Array.from(t.x,x=>x==null?null:x+shift), showlegend:false,
                        marker:{...t.marker,showscale:false}};
                });
                copies = extra.map((_,i)=>originals.length+i);
                if (extra.length) await Plotly.addTraces(gd,extra);
                const labels = annotations.slice();
                for (const shift of [-world,world]) for (const a of annotations)
                    if (a.x+shift>=lo && a.x+shift<=hi) labels.push({...a,x:a.x+shift});
                await Plotly.relayout(gd,{annotations:labels});
                signature = key;
                previous = -1;
            }
            updateMarkers();
        } finally {
            busy = false;
            if (pending) { pending=false; wrapWorld(); }
        }
    }
    gd.on('plotly_relayout', wrapWorld);
    wrapWorld();
    updateMarkers();
    """
    html = fig.to_html(
        full_html=True, include_plotlyjs=True,
        config={"scrollZoom": True, "displaylogo": False, "responsive": True},
        post_script=script,
    )
    html = html.replace(
    "<head>",
    """<head>
    <style>
        @import url('https://fonts.googleapis.com/css2?family=Inter:wght@600&display=swap');
        body {
            margin: 0;
        }

        .annotation-text {
            paint-order: stroke fill;
            stroke: #ffffff;
            stroke-width: 2.0px;
            stroke-linejoin: round;
            stroke-linecap: round;
            font-weight: 600 !important;
            letter-spacing: 0.15px;
        }
    </style>
    """,
    1,
)
    components.html(html, height=620, scrolling=False)
