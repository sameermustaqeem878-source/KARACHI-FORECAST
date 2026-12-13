"""Upload the champion models in your local models/ folder to the Hopsworks Model Registry and make them
the current champions there. Run it once on your PC (where models/ exists):

    python -m src.upload_models
"""
from src import registry, store


def main():
    champs = registry.load_champions()          # local models/champions.json (backend is still "local")
    if not champs:
        raise SystemExit("No local champions found (models/champions.json). Run: python -m src.train first")
    store.BACKEND = "hopsworks"                 # from here on: Model Registry + Feature Store
    registry.save_champions(champs)
    print(f"DONE: {len(champs)} champion entries are now in Hopsworks.")


if __name__ == "__main__":
    main()