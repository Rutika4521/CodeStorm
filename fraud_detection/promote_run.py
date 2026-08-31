import argparse
from fraud_detection.run_registry import promote_run

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Promote one complete immutable experiment")
    parser.add_argument("run_id")
    args = parser.parse_args()
    print(f"Promoted official run: {promote_run(args.run_id)}")
