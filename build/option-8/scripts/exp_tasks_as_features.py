from router8.data import load_rows, rows_in_split
from router8.features import build_nv_class_table, build_table, build_nv_task_table
from router8.policy import pick_tier
from router8.metrics import print_metrics, under_routing_rate, over_routing_rate
from pathlib import Path
import numpy as np
import joblib
import mord

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
FILE_PATH = ROOT / "data" / "nvidia_features_and_task.jsonl"
MODEL_PATH = ROOT / "models" / "nv_features_task_hand.joblib"

# load rows for nv and hand -> make tables for nv features, hand features, nv task type -> fit model -> run metrics on val

def main():
    all_rows = load_rows(FILE_PATH)
    train_rows = rows_in_split(all_rows, "train")
    val_rows = rows_in_split(all_rows, "val")
    
    X_train_nv_class, y_train_true = build_nv_class_table(train_rows)
    X_train_nv_type, _ = build_nv_task_table(train_rows)
    X_train_hand, _ = build_table(train_rows)
    
    X_val_nv_class, y_val_true = build_nv_class_table(val_rows)
    X_val_nv_type, _ = build_nv_task_table(val_rows)
    X_val_hand, _ = build_table(val_rows)
    
    X_train = np.hstack( [X_train_nv_class, X_train_nv_type, X_train_hand] )
    X_val = np.hstack( [X_val_nv_class, X_val_nv_type, X_val_hand] )
    y_train_true = np.array(y_train_true)
    y_val_true = np.array(y_val_true)
    
    model = mord.LogisticAT()
    model.fit( X_train, y_train_true )
    
    MODEL_PATH.parent.mkdir(exist_ok=True)
    joblib.dump(model, MODEL_PATH)
    
    probs = model.predict_proba( X_val )
    preds = []
    for prob in probs:
        preds.append(pick_tier(prob, threshold=0.5))
    print_metrics("Combined task type + NV features + hand",y_val_true, preds)
    
    thresholds = [0.35, 0.4, 0.45, 0.5, 0.55]
    
    print("------------")
    for t in thresholds:
        preds = []
        for p in probs:
            preds.append(pick_tier(p, t))
        print( f"Threshold: {t}, Under-rate: {under_routing_rate(y_val_true, preds):.3f}, Over-rate: {over_routing_rate(y_val_true, preds):.3f}" )
    
if __name__ == "__main__":
    main()