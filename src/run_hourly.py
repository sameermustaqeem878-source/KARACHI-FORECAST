"""One hourly run: feature pipeline, then the four agents (same process, so the agents see the new rows at once).
Run:  python -m src.run_hourly"""
from src import feature_pipeline
from src.agents.graph import run_agents


def main():
    feats = feature_pipeline.run()          # None if all data sources were down this hour
    run_agents(fresh=feats)


if __name__ == "__main__":
    main()