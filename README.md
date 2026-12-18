# World Cup 2026 Match Outcome Predictor

A Python machine-learning project that estimates home win, draw and away win probabilities for international football. The Flask application also uses the model in a Monte Carlo tournament simulator.

## See it work

[Five-minute walkthrough and API example](docs/DEMO.md)

![Dashboard and tournament walkthrough](docs/assets/wc2026-predictor-demo.gif)

## How it works

The feature pipeline uses team ratings and recent form. The training code fits and calibrates candidate classifiers on early periods, then compares them on a later chronological window using log loss and Brier score. That window also determines the winner. The [fixed rolling benchmark](docs/TEMPORAL_BENCHMARK.md) reports a separate historical comparison against an Elo baseline.

- [Training code](src/models/train.py)
- [Technical documentation](documentation/README.md)
- [CI workflow](.github/workflows/ci.yml)

## Run locally

From the repository root with Docker Engine and Docker Compose 2.24 or newer running:

```sh
docker compose run --build --rm web python -m scripts.run_pipeline --demo
docker compose up web
```

Open [the local dashboard](http://localhost:5000/). Use [the demo guide](docs/DEMO.md) for a sample match and tournament simulation. The [technical documentation](documentation/README.md) has the repository layout and pipeline details.

The first command trains a short comparison of logistic regression and a Poisson model from the checked-in historical CSVs and saves the artifacts locally. Omit `--demo` for the full model search. No API key is needed. In a separate terminal, run `python -m scripts.smoke_api` to check a match prediction and two tournament simulations. For optional live updates, copy [.env.example](.env.example) to `.env`, add your keys locally and use `docker compose --profile live up web scheduler`.

If port 5000 is already in use, set the environment variable `PREDICTOR_PORT` before starting Compose and pass that number to `python -m scripts.smoke_api --port`. The app still listens on port 5000 inside the container.

[MIT License](LICENSE)
