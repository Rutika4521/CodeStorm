import argparse
import sys
import os
import json
from fraud_sim.scenarios.presets import get_scenario, PRESETS
from fraud_sim.output.formatter import export_to_csv, export_to_jsonl
from fraud_sim.output.statistics import print_statistics
import fraud_sim.config as config
from fraud_detection.run_registry import atomic_write_json

def main():
    parser = argparse.ArgumentParser(description="GenAI Payment Fraud Attack Simulation Framework")
    parser.add_argument("--scenario", type=str, default="real_world", choices=list(PRESETS.keys()),
                        help="Which preset scenario to run")
    parser.add_argument("--output-csv", type=str, default="dataset.csv", help="Output path for CSV")
    parser.add_argument("--output-jsonl", type=str, help="Output path for JSONL")
    parser.add_argument("--seed", type=int, default=42, help="Random seed for reproducibility")
    
    args = parser.parse_args()
    
    print(f"Setting random seed to: {args.seed}")
    config.set_seed(args.seed)
    
    try:
        scenario = get_scenario(args.scenario)
        dataset = scenario.run()
        
        print_statistics(dataset)
        
        # Ensure output directory exists if provided
        os.makedirs(os.path.dirname(os.path.abspath(args.output_csv)), exist_ok=True)
        export_to_csv(dataset, args.output_csv)
        audit_path = args.output_csv + ".validation.json"
        atomic_write_json(audit_path, scenario.statistical_audit)
        print(f"Statistical validation report exported to {audit_path}")
        
        if args.output_jsonl:
            os.makedirs(os.path.dirname(os.path.abspath(args.output_jsonl)), exist_ok=True)
            export_to_jsonl(dataset, args.output_jsonl)
            
    except Exception as e:
        print(f"Error during simulation: {e}")
        sys.exit(1)

if __name__ == "__main__":
    main()
