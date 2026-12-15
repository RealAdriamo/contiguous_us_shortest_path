import argparse, os, json, time, tomllib
from datetime import datetime, timezone
from email.utils import parsedate_to_datetime
import requests
from algorithms import load_data, ROOT, make_graph

URL = "https://api.heigit.org/openrouteservice/v2/matrix/driving-car"
CACHE = ROOT / "data/road_distances.json"
PROGRESS = ROOT / "data/road_progress.json"


def get_key():
    key = os.environ.get("ORS_API_KEY", "").strip()
    if not key:
        p = ROOT / ".streamlit/secrets.toml"
        if p.exists():
            key = str(tomllib.loads(p.read_text()).get("ORS_API_KEY", "")).strip()
    if not key:
        raise SystemExit(
            "Set ORS_API_KEY in .streamlit/secrets.toml or your environment first. See README.md."
        )
    return key


def batches(cities, links, road=None, missing=None, max_cells=3500):

    adj = {u: set() for u in cities}

    for e in links:
        adj[e["a"]].add(e["b"])
        adj[e["b"]].add(e["a"])

    for u, distances in (road or {}).items():
        adj[u].difference_update(distances)

    for u, v in missing or []:
        adj[u].discard(v)

    ids = sorted(
        (u for u in cities if adj[u]),
        key=lambda u: (round(cities[u]["lat"]), cities[u]["lon"]),
    )

    def make_batch(src, destinations):
        dest = sorted(destinations)
        loc = list(dict.fromkeys(src + dest))
        idx = {u: i for i, u in enumerate(loc)}

        body = {
            "locations": [[cities[u]["lon"], cities[u]["lat"]] for u in loc],
            "sources": [str(idx[u]) for u in src],
            "destinations": [str(idx[v]) for v in dest],
            "metrics": ["distance"],
            "units": "km",
        }

        return src, dest, adj, body

    src = []
    dest = set()

    for u in ids:
        new_dest = dest | adj[u]

        if src and ((len(src) + 1) * len(new_dest) > max_cells):
            yield make_batch(src, dest)
            src = []
            dest = set()

        src.append(u)
        dest.update(adj[u])

    if src:
        yield make_batch(src, dest)


def fetch(key, post=requests.post, sleep=time.sleep):
    cities, links = load_data()
    road = {u: {} for u in cities}
    missing = []

    if PROGRESS.exists():
        saved = json.loads(PROGRESS.read_text())
        road = saved["road"]
        missing = saved["missing"]

    jobs = list(batches(cities, links, road=road, missing=missing, max_cells=3500))

    for i, (src, dest, adj, body) in enumerate(jobs, 1):

        print(
            f"Fetching matrix {i}/{len(jobs)} ({len(src)} origins, {len(dest)} destinations)...",
            flush=True,
        )
        attempt = 0
        while True:
            try:
                response = post(
                    URL,
                    headers={"Authorization": key, "Content-Type": "application/json"},
                    json=body,
                    timeout=120,
                )
            except (requests.ConnectionError, requests.Timeout) as e:
                delay = min(900, 15 * 2 ** min(attempt, 6))
                reason = str(e)
            else:
                if response.ok:
                    break
                status = response.status_code
                if status not in (403, 429, 408, 500, 502, 503, 504):
                    save_progress(road, missing, i - 1)
                    raise RuntimeError(
                        f"ORS returned HTTP {status}: {response.text[:350]}"
                    )
                delay = (
                    min(3600, 60 * 2 ** min(attempt, 6))
                    if status in (403, 429)
                    else min(900, 15 * 2 ** min(attempt, 6))
                )
                retry = response.headers.get("Retry-After")
                if retry:
                    try:
                        delay = max(delay, float(retry))
                    except ValueError:
                        try:
                            delay = max(
                                delay,
                                (
                                    parsedate_to_datetime(retry)
                                    - datetime.now(timezone.utc)
                                ).total_seconds(),
                            )
                        except (ValueError, TypeError, OverflowError):
                            pass
                reason = f"HTTP {status}"
            save_progress(road, missing, i - 1)
            print(
                f"{reason}; waiting {delay:.0f} seconds before retrying matrix {i}...",
                flush=True,
            )
            sleep(delay)
            attempt += 1
        matrix = response.json().get("distances")
        if (
            not isinstance(matrix, list)
            or len(matrix) != len(src)
            or any(not isinstance(r, list) or len(r) != len(dest) for r in matrix)
        ):
            raise RuntimeError("Unexpected matrix response shape")
        for r, u in enumerate(src):
            for c, v in enumerate(dest):
                if v not in adj[u]:
                    continue
                val = matrix[r][c]
                if val is None or not isinstance(val, (int, float)) or val <= 0:
                    missing.append([u, v])
                    continue
                road[u][v] = val
        save_progress(road, missing, i)
        if i < len(jobs):
            sleep(2.5)
    if missing:
        print(f"WARNING: {len(missing)} directed links unavailable.")
    if not any(road.values()):
        raise RuntimeError("No valid driving distances returned")
    make_graph(cities, links, road)
    return {
        "provider": "OpenRouteService / OpenStreetMap contributors",
        "profile": "driving-car",
        "unit": "km",
        "fetched_at": datetime.now(timezone.utc).isoformat(),
        "missing": missing,
        "distances": road,
    }


def save_progress(road, missing, completed):
    temp = PROGRESS.with_suffix(".tmp")
    temp.write_text(json.dumps(dict(road=road, missing=missing, completed=completed)))
    temp.replace(PROGRESS)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--force", action="store_true")
    args = parser.parse_args()
    if CACHE.exists() and not args.force and not PROGRESS.exists():
        raise SystemExit(f"{CACHE.name} already exists; use --force to refresh.")
    if args.force:
        PROGRESS.unlink(missing_ok=True)
    try:
        result = fetch(get_key())
    except (requests.RequestException, RuntimeError, ValueError) as e:
        raise SystemExit(
            f"Download interrupted; rerun without --force to resume from the last checkpoint. {e}"
        ) from e
    temp = CACHE.with_suffix(".tmp")
    temp.write_text(json.dumps(result, indent=2))
    temp.replace(CACHE)
    PROGRESS.unlink(missing_ok=True)
    print(
        f'Saved {sum(len(v) for v in result["distances"].values())} directed road distances to {CACHE}. Restart the app.'
    )


if __name__ == "__main__":
    main()
