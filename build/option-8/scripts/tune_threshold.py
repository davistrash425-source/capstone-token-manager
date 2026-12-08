from router8.data import load_rows, rows_in_split
from router8.features import build_table
from router8.policy import pick_tier
from router8.metrics import over_routing_rate, under_routing_rate
from pathlib import Path
import numpy as np
import joblib
import json

MODEL_PATH = Path(__file__).resolve().parent.parent / "models" / "ordinal_features.joblib"

def main():
    all_rows = load_rows()
    val_rows = rows_in_split( all_rows, "val" )
    thresholds = [0.2, 0.3, 0.35, 0.4, 0.45, 0.5, 0.55, 0.6]
    
    model = joblib.load( MODEL_PATH )
    
    X_val, y_val = build_table( val_rows )
    
    y_probs = model.predict_proba(np.array(X_val))
    
    y_tiers_per_threshold = []
    
    for threshold in thresholds:
        tiers = []
        for y in y_probs:
            tiers.append( pick_tier( y, threshold ) )
        y_tiers_per_threshold.append([threshold, tiers])
    
    for t in y_tiers_per_threshold:
        print( f"Threshold: {t[0]}, Over Rate: {over_routing_rate(y_val, t[1]):.3f}, Under Rate: {under_routing_rate(y_val, t[1]):.3f}" )
    
    

if __name__ == "__main__":
    main()
