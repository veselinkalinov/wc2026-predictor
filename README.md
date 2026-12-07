# World Cup 2026 Match Outcome Predictor

A Python machine-learning project that estimates home win, draw and away win probabilities for international football. The Flask application also uses the model in a Monte Carlo tournament simulator.

## See it work

[Five-minute walkthrough and API example](docs/DEMO.md)

![Dashboard and tournament walkthrough](docs/assets/wc2026-predictor-demo.gif)

## How it works

The feature pipeline uses team ratings and recent form. The training code fits candidate classifiers, calibrates their probabilities, and evaluates on a later chronological holdout. The Elo heuristic provides a baseline. Log loss and Brier score assess probabilities alongside classification accuracy.

- [Training code](src/models/train.py)
- [Technical documentation](documentation/README.md)
- [CI workflow](.github/workflows/ci.yml)

## Run locally

From the repository root with Docker and Docker Compose installed:

```sh
docker compose up --build
```

Open [the local dashboard](http://localhost:5000/). Use [the demo guide](docs/DEMO.md) for a sample match and tournament simulation. The [technical documentation](documentation/README.md) has the repository layout and pipeline details.

[MIT License](LICENSE)
