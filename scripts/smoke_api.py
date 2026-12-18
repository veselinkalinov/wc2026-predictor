"""Check the running API with a real locally trained model."""
import argparse
import json
from math import isclose, isfinite
from urllib.request import Request, urlopen


def post(port, route, payload):
    request = Request(
        f"http://127.0.0.1:{port}/api/{route}",
        data=json.dumps(payload).encode(),
        headers={"Content-Type": "application/json"},
    )
    with urlopen(request, timeout=60) as response:
        return json.load(response)


def check_distribution(probabilities):
    if not probabilities or not all(isfinite(p) and 0 <= p <= 1 for p in probabilities):
        raise SystemExit(f"Invalid probabilities: {probabilities}")
    if not isclose(sum(probabilities), 1.0, abs_tol=0.001):
        raise SystemExit(f"Expected probability sum of 1: {probabilities}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--port", type=int, default=5000)
    port = parser.parse_args().port
    prediction = post(port, "predict", {
        "home_team": "France", "away_team": "Brazil", "is_neutral": 1,
        "match_date": "2026-07-10",
    })
    outcomes = prediction["probabilities"]
    check_distribution([outcomes[label] for label in ("home_win", "draw", "away_win")])
    print("Match probabilities:", outcomes)

    simulation = post(port, "simulate", {"n_sims": 2})
    if simulation["simulations_run"] != 2:
        raise SystemExit("Incorrect simulation count.")
    check_distribution(list(simulation["win_probabilities"].values()))
    print("Two tournament simulations completed.")


if __name__ == "__main__":
    main()
