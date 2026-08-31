from typing import List
from collections import Counter
from fraud_sim.generators.base import Transaction

def print_statistics(transactions: List[Transaction]):
    if not transactions:
        print("No transactions to analyze.")
        return
        
    total = len(transactions)
    fraud_txns = [t for t in transactions if t.is_fraud]
    legit_txns = [t for t in transactions if not t.is_fraud]
    
    num_fraud = len(fraud_txns)
    num_legit = len(legit_txns)
    
    total_val = sum(t.amount for t in transactions)
    fraud_val = sum(t.amount for t in fraud_txns)
    
    print("\n" + "="*50)
    print(" DATASET STATISTICS")
    print("="*50)
    print(f"Total transactions:   {total:,}")
    print(f"Legitimate:           {num_legit:,} ({num_legit/total*100:.1f}%)")
    print(f"Fraudulent:           {num_fraud:,} ({num_fraud/total*100:.1f}%)")
    print(f"\nTotal Value:          ${total_val:,.2f}")
    value_share = (fraud_val / total_val * 100) if total_val else 0.0
    print(f"Fraud Value:          ${fraud_val:,.2f} ({value_share:.1f}% of total value)")
    
    print("\n" + "-"*45)
    print(" Fraud By Type (Count):")
    fraud_types = Counter([t.fraud_type for t in fraud_txns if t.fraud_type])
    for ftype, count in fraud_types.most_common():
        val = sum(t.amount for t in fraud_txns if t.fraud_type == ftype)
        share = (count / num_fraud * 100) if num_fraud else 0.0
        print(f"  {ftype:<25} {count:>5,}\t({share:4.1f}%)\t${val:,.2f}")
        
    print("\n" + "-"*45)
    rails = Counter([t.payment_rail for t in transactions])
    print(" Transaction Rails:")
    for rail, count in rails.most_common():
        print(f"  {rail:<12} {count:>8,}")
        
    print("="*50 + "\n")
