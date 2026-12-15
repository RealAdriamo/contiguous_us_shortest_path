import csv, io, json, zipfile
import requests
from algorithms import ROOT
import numpy as np
from scipy.spatial import cKDTree
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components, minimum_spanning_tree

STATES = set(
    "AL AZ AR CA CO CT DE DC FL GA ID IL IN IA KS KY LA ME MD MA MI MN MS MO MT NE NV NH NJ NM NY NC ND OH OK OR PA RI SC SD TN TX UT VT VA WA WV WI WY".split()
)

URL = "https://www2.census.gov/geo/docs/maps-data/data/gazetteer/2024_Gazetteer/2024_Gaz_place_national.zip"


def parse_places(raw):
    with zipfile.ZipFile(io.BytesIO(raw)) as z:
        rows = csv.DictReader(
            io.StringIO(z.read(z.namelist()[0]).decode("utf-8-sig")), delimiter="\t"
        )
        cities = {}
        for row in rows:
            r = {k.strip(): v.strip() for k, v in row.items()}
            if r["USPS"] not in STATES:
                continue
            name = r["NAME"]
            for suffix in (
                " city",
                " town",
                " CDP",
                " metro township",
                " municipality",
            ):
                if name.endswith(suffix):
                    name = name[: -len(suffix)]
                    break
            key = name + " " + r["USPS"]
            if key in cities:
                key += " " + r["GEOID"]
            cities[key] = dict(
                id=key,
                name=name + ", " + r["USPS"],
                lat=float(r["INTPTLAT"]),
                lon=float(r["INTPTLONG"]),
                state=r["USPS"],
            )
    if len(cities) < 20000:
        raise ValueError("Unexpectedly few US places")
    return dict(sorted(cities.items()))


def connections(cities):
    ids = list(cities)
    lat, lon = np.radians([[cities[u]["lat"], cities[u]["lon"]] for u in ids]).T
    xyz = np.column_stack(
        (np.cos(lat) * np.cos(lon), np.cos(lat) * np.sin(lon), np.sin(lat))
    )
    tree = cKDTree(xyz)
    k = min(5, len(ids))
    edges = set()
    while True:
        distances, neighbors = tree.query(xyz, k=k)
        if len(ids) < 2:
            return []
        pairs = {
            (min(i, int(j)), max(i, int(j)))
            for i, row in enumerate(neighbors)
            for j in row
            if i != j
        }
        if not edges:
            edges = pairs.copy()
        a, b = np.array(sorted(pairs)).T
        weights = np.maximum(np.linalg.norm(xyz[a] - xyz[b], axis=1), 1e-12)
        graph = coo_matrix((weights, (a, b)), shape=(len(ids), len(ids))).tocsr()
        if connected_components(graph, directed=False)[0] == 1:
            mst = minimum_spanning_tree(graph).tocoo()
            edges.update((int(i), int(j)) for i, j in zip(mst.row, mst.col))
            break
        k = min(len(ids), k * 2)
    return [
        dict(a=ids[u], b=ids[v], corridor="ORS driving connection")
        for u, v in sorted(edges)
    ]


def main():
    response = requests.get(URL, timeout=120)
    response.raise_for_status()
    cities = parse_places(response.content)
    links = connections(cities)
    data = ROOT / "data"
    # (data / "cities.json").write_text(json.dumps(list(cities.values()), indent=2))
    # (data / "corridors.json").write_text(json.dumps(links, indent=2))
    # (data / "road_distances.json").unlink(missing_ok=True)
    # (data / "road_progress.json").unlink(missing_ok=True)
    print(
        f"{len(cities)} US places, {len(links)} candidate connections. Run fetch_roads.py next."
    )


if __name__ == "__main__":
    main()
