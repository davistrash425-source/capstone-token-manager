from router8.data import load_rows, rows_in_split
from router8.features import build_table
from router8.policy import pick_tier
from router8.metrics import print_metrics
from pathlib import Path
import numpy as np
import joblib

MODEL_PATH = Path(__file__).resolve().parent.parent / "models" / "ordinal_features.joblib"

def main():
    all_rows = load_rows()
    val_rows = rows_in_split( all_rows, "val" )
    threshold = 0.5
    
    model = joblib.load( MODEL_PATH )
    
    X_val, y_val = build_table( val_rows )
    
    y_probs = model.predict_proba(np.array(X_val))
    
    y_tiers = []
    
    for y in y_probs:
        y_tiers.append( pick_tier( y, threshold ) )
        
    print_metrics( "Tune threshold", y_val, y_tiers )
    
    

if __name__ == "__main__":
    main()
