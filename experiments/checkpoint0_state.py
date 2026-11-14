"""Checkpoint 0 demo: state survives a program restart.

Usage (from the project root):
    python -m experiments.checkpoint0_state Alice
    python -m experiments.checkpoint0_state Alice Bob
    python -m experiments.checkpoint0_state --show

Each run loads data/people_state.json, records a sighting for each name given,
saves, and prints the state. Run it twice and times_seen keeps climbing.
"""
import argparse
import json

from src.config import PEOPLE_STATE_PATH
from src.memory import load_people, now_iso, record_person, save_people


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("names", nargs="*", help="people to record as seen now")
    parser.add_argument("--show", action="store_true", help="only print state")
    args = parser.parse_args()

    people = load_people(PEOPLE_STATE_PATH)
    print(f"Loaded {len(people)} people from {PEOPLE_STATE_PATH.name}")

    if args.names and not args.show:
        ts = now_iso()
        for name in args.names:
            record_person(people, name, ts)
        save_people(people, PEOPLE_STATE_PATH)
        print(f"Recorded {', '.join(args.names)} at {ts} and saved.")

    print(json.dumps(people, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
