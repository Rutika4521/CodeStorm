import json
import csv
import os
import tempfile
from pathlib import Path
from typing import List
from fraud_sim.generators.base import Transaction

def export_to_csv(transactions: List[Transaction], filepath: str):
    if not transactions:
        print("No transactions to export.")
        return
        
    print(f"Exporting {len(transactions)} transactions to {filepath}...")
    # Get headers from the first transaction's dict representation (excluding nested dicts like metadata initially if flat is needed)
    sample_dict = transactions[0].to_dict()
    # Serialize metadata to JSON string for CSV compatibility
    headers = list(sample_dict.keys())
    
    destination = Path(filepath)
    destination.parent.mkdir(parents=True, exist_ok=True)
    fd, temp_name = tempfile.mkstemp(prefix=f".{destination.name}.", suffix=".tmp",
                                     dir=destination.parent)
    try:
        with os.fdopen(fd, 'w', newline='', encoding='utf-8') as f:
            writer = csv.DictWriter(f, fieldnames=headers)
            writer.writeheader()
            for txn in transactions:
                writer.writerow(txn.to_dict())
            f.flush(); os.fsync(f.fileno())
        os.replace(temp_name, destination)
    except Exception:
        try: os.unlink(temp_name)
        except FileNotFoundError: pass
        raise
            
    print("Export complete.")

def export_to_jsonl(transactions: List[Transaction], filepath: str):
    if not transactions:
        return
        
    print(f"Exporting {len(transactions)} transactions to {filepath}...")
    destination = Path(filepath)
    destination.parent.mkdir(parents=True, exist_ok=True)
    fd, temp_name = tempfile.mkstemp(prefix=f".{destination.name}.", suffix=".tmp",
                                     dir=destination.parent)
    try:
        with os.fdopen(fd, 'w', encoding='utf-8') as f:
            for txn in transactions:
                f.write(json.dumps(txn.to_dict()) + '\n')
            f.flush(); os.fsync(f.fileno())
        os.replace(temp_name, destination)
    except Exception:
        try: os.unlink(temp_name)
        except FileNotFoundError: pass
        raise
            
    print("Export complete.")
