from __future__ import annotations
from dataclasses import dataclass
from heapq import heappush, heappop
from math import radians, sin, cos, asin, sqrt, inf
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent
MI_PER_KM = 0.621371192237334


def haversine(lat1, lon1, lat2, lon2):
    a, b = radians(lat1), radians(lat2)
    d = b - a
    e = radians(lon2 - lon1)
    return (
        6371.0088
        * 2
        * asin(
            sqrt(min(1, max(0, sin(d / 2) ** 2 + cos(a) * cos(b) * sin(e / 2) ** 2)))
        )
    )


def load_data():
    return {
        c["id"]: c for c in json.loads((ROOT / "data/cities.json").read_text(encoding="utf-8"))
    }, json.loads((ROOT / "data/corridors.json").read_text(encoding="utf-8"))


def city_distance(cities, a, b):
    p, q = cities[a], cities[b]
    return haversine(p["lat"], p["lon"], q["lat"], q["lon"])


def make_graph(cities, links, road):
    graph = {n: {} for n in cities}
    for e in links:
        a, b = e["a"], e["b"]
        for u, v in [(a, b), (b, a)]:
            w = road.get(u, {}).get(v)
            if w is not None:
                w = float(w)
                if not 0 < w < inf:
                    raise ValueError(f"Invalid edge {u} → {v}")
                graph[u][v] = w
    return graph


def heuristic_scale(cities, graph):
    ratios = [
        w / d
        for u, adj in graph.items()
        for v, w in adj.items()
        if (d := city_distance(cities, u, v)) > 0
    ]
    return min(1.0, min(ratios, default=0.0)) * (1 - 1e-12)


class Node:
    def __init__(self, state, cost_from_start, parent=None):
        self.state = state
        self.parent = parent
        self.cost_from_start = cost_from_start


@dataclass
class SearchResult:
    distances: dict
    predecessors: dict
    order: list
    path: list
    distance: float
    relaxations: int
    pushes: int


def dijkstra(graph, source, target=None):
    heap = [[0.0, source, None]]
    visited = set()
    parent = {}
    dist = {v: inf for v in graph}
    order = []
    pushes = 1
    relaxations = 0

    while heap:
        cost, vertex, previous = heappop(heap)

        if vertex not in visited:
            visited.add(vertex)
            parent[vertex] = previous
            dist[vertex] = cost
            order.append(vertex)

            if vertex == target:
                break

            for child, weight in graph.get(vertex, {}).items():
                relaxations += 1
                if child not in visited:
                    heappush(heap, [cost + weight, child, vertex])
                    pushes += 1

    path = []
    if target is not None and target in parent:
        vertex = target
        while vertex is not None:
            path.append(vertex)
            vertex = parent[vertex]
        path.reverse()

    parent.pop(source, None)
    return SearchResult(
        dist,
        parent,
        order,
        path,
        dist[target] if target is not None else 0.0,
        relaxations,
        pushes,
    )


def astar(graph, cities, source, target, scale=None):
    if scale is None:
        scale = heuristic_scale(cities, graph)

    def heuristics(state):
        return scale * city_distance(cities, state, target)

    def priority(node):
        return node.cost_from_start + heuristics(node.state)

    fringe = []
    node = Node(source, 0.0, None)
    dist = {v: inf for v in graph}
    dist[source] = 0.0
    visited = set()
    parent = {}
    order = []
    path = []
    counter = 0
    pushes = 1
    relaxations = 0
    heappush(fringe, (priority(node), counter, node))

    while fringe:
        _, _, fringe_node = heappop(fringe)
        state = fringe_node.state

        if state in visited or fringe_node.cost_from_start != dist[state]:
            continue

        visited.add(state)
        order.append(state)

        if state == target:
            node = fringe_node
            while node is not None:
                path.append(node.state)
                node = node.parent
            path.reverse()
            break

        for next_state, weight in graph[state].items():
            relaxations += 1
            next_cost = fringe_node.cost_from_start + weight

            if next_state not in visited and next_cost < dist[next_state]:
                next_node = Node(next_state, next_cost, fringe_node)
                dist[next_state] = next_cost
                parent[next_state] = state
                counter += 1
                heappush(fringe, (priority(next_node), counter, next_node))
                pushes += 1

    return SearchResult(dist, parent, order, path, dist[target], relaxations, pushes)


def center(cities):
    return (
        (
            min(c["lat"] for c in cities.values())
            + max(c["lat"] for c in cities.values())
        )
        / 2,
        (
            min(c["lon"] for c in cities.values())
            + max(c["lon"] for c in cities.values())
        )
        / 2,
    )


def nearest_city(cities, lat, lon):
    distance, city = min(
        (haversine(lat, lon, c["lat"], c["lon"]), i) for i, c in cities.items()
    )
    return city, distance


def load_road_graph(cities, links):
    cache_path = ROOT / "data/road_distances.json"
    progress_path = ROOT / "data/road_progress.json"

    if progress_path.exists():
        progress = json.loads(progress_path.read_text(encoding="utf-8"))
        road = progress["road"]

    elif cache_path.exists():
        cache = json.loads(cache_path.read_text(encoding="utf-8"))

        if cache["unit"] != "km" or cache["profile"] != "driving-car":
            raise ValueError("Expected driving distances in kilometers")

        road = cache["distances"]

    else:
        raise ValueError("No driving distances downloaded yet")

    graph = make_graph(cities, links, road)

    if not any(graph.values()):
        raise ValueError("No driving distances available")

    return graph
