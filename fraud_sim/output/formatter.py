import json
import csv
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
    
    with open(filepath, 'w', newline='', encoding='utf-8') as f:
        writer = csv.DictWriter(f, fieldnames=headers)
        writer.writeheader()
        
        for txn in transactions:
            row = txn.to_dict()
            if 'metadata' in row:
                row['metadata'] = json.dumps(row['metadata'])
            writer.writerow(row)
            
    print("Export complete.")

def export_to_jsonl(transactions: List[Transaction], filepath: str):
    if not transactions:
        return
        
    print(f"Exporting {len(transactions)} transactions to {filepath}...")
    with open(filepath, 'w', encoding='utf-8') as f:
        for txn in transactions:
            f.write(json.dumps(txn.to_dict()) + '\n')
            
    print("Export complete.")
