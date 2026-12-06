from router8.data import load_rows, rows_in_split, NVIDIA_PATH # functions to import the data
from router8.features import build_nvidia_table # build table ex: X = [[1,2,3],[2,3,4]], y = [1,3]
from router8.metrics import print_metrics, over_routing_rate, under_routing_rate # imports the metrics functions
from router8.policy import pick_tier
from pathlib import Path
import joblib
import mord
import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
MODEL_PATH = ROOT / "models" / "ordinal_nvidia_features.joblib"
    
def main():
    all_rows = load_rows(NVIDIA_PATH)
    train_rows = rows_in_split(all_rows, "train")
    val_rows = rows_in_split(all_rows, "val")
    
    X_train, y_train = build_nvidia_table(train_rows)
    X_val, y_val = build_nvidia_table(val_rows)
    
    X_train = np.array(X_train)
    y_train = np.array(y_train)
    X_val = np.array(X_val)
    y_val = np.array(y_val)
    
    model = mord.LogisticAT()
    model.fit(X_train, y_train)
    
    MODEL_PATH.parent.mkdir(exist_ok=True)
    joblib.dump(model, MODEL_PATH)
    
    print_metrics( "NVIDIA ordinal (predict)", y_val, model.predict(X_val) )
    
    probs = model.predict_proba(X_val)
    thresholds = [0.35, 0.4, 0.45, 0.5, 0.55]
    
    preds_per_threshold = []
    for t in thresholds:
        preds = []
        for p in probs:
            preds.append(pick_tier(p, t))
        preds_per_threshold.append([t, preds])
    
    print( "------------" )
    for t in preds_per_threshold:
        print( f"Threshold: {t[0]}, Under: {under_routing_rate(y_val,t[1]):.3f}, Over: {over_routing_rate(y_val, t[1]):.3f}" )
            
    
    
    
    
    
if __name__ == "__main__":
    main()