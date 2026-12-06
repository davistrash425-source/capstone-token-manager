from router8.data import load_rows, rows_in_split, NVIDIA_PATH
from router8.features import build_nvidia_table, build_table
from router8.metrics import print_metrics, under_routing_rate, over_routing_rate
from router8.policy import pick_tier
from pathlib import Path
import numpy as np
import joblib
import mord

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
MODEL_PATH = ROOT / "models" / "ordinal_combined.joblib"

def main():    
    nv_rows_train = rows_in_split(load_rows(NVIDIA_PATH), "train")
    nv_rows_val = rows_in_split(load_rows(NVIDIA_PATH), "val")
    hand_rows_train = rows_in_split(load_rows(), "train")
    hand_rows_val = rows_in_split(load_rows(), "val")
    
    assert [r["id"] for r in nv_rows_train] == [r["id"] for r in hand_rows_train]
    assert [r["id"] for r in nv_rows_val] == [r["id"] for r in hand_rows_val]
    
    X_nv_train, y_nv_train = build_nvidia_table(nv_rows_train)
    X_nv_val, y_nv_val = build_nvidia_table(nv_rows_val)
    X_hand_train,_ = build_table(hand_rows_train)
    X_hand_val,_ = build_table(hand_rows_val)
    
    y_nv_val = np.array(y_nv_val)
    y_nv_train = np.array(y_nv_train)

    X_comb_train = np.hstack([X_nv_train, X_hand_train])
    X_comb_val = np.hstack([X_nv_val, X_hand_val])
    
    X_comb_train = np.array(X_comb_train)
    X_comb_val = np.array(X_comb_val)
    
    model = mord.LogisticAT()
    model.fit( X_comb_train, y_nv_train )
    
    MODEL_PATH.parent.mkdir(exist_ok=True)
    joblib.dump(model, MODEL_PATH)
    
    print_metrics( "Combined ordinal (predict)", y_nv_val, model.predict(X_comb_val) )
        
    probs = model.predict_proba(X_comb_val)
    thresholds = [0.35, 0.4, 0.45, 0.5, 0.55]
    
    print("------------")
    for t in thresholds:
        preds = []
        for p in probs:
            preds.append(pick_tier(p, t))
        print( f"Threshold: {t}, Under-rate: {under_routing_rate(y_nv_val, preds):.3f}, Over-rate: {over_routing_rate(y_nv_val, preds):.3f}" )
    
if __name__ == "__main__":
    main()