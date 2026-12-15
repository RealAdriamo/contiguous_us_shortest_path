import unittest
from algorithms import dijkstra, astar
from build_data import connections


class Tests(unittest.TestCase):
    def test_algorithms(self):
        cities = {v: dict(lat=40, lon=-112 + i * 0.01) for i, v in enumerate("ABC")}
        graph = {"A": {"B": 3, "C": 10}, "B": {"C": 4}, "C": {}}
        for result in (dijkstra(graph, "A", "C"), astar(graph, cities, "A", "C")):
            self.assertEqual(result.path, ["A", "B", "C"])
            self.assertEqual(result.distance, 7)
        self.assertEqual(dijkstra(graph, "C", "A").path, [])

    def test_connections(self):
        cities = {str(i): dict(lat=37 + i * 0.1, lon=-112) for i in range(10)}
        links = connections(cities)
        graph = {v: {} for v in cities}
        for e in links:
            a, b = e["a"], e["b"]
            graph[a][b] = graph[b][a] = 1
        self.assertEqual(len(dijkstra(graph, "0").order), 10)
