from router8.data import load_rows, rows_in_split, NVIDIA_PATH
from router8.features import build_nvidia_table, build_table
from router8.policy import pick_tier
from pathlib import Path
import joblib
import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
MODEL_PATH = ROOT / "models" / "ordinal_combined.joblib"

def main():
    nv_val_rows = rows_in_split( load_rows(NVIDIA_PATH), "val" )
    hand_val_rows = rows_in_split( load_rows(), "val" )
    
    assert [r["id"] for r in nv_val_rows] == [r["id"] for r in hand_val_rows]
    
    X_nv, y_nv = build_nvidia_table(nv_val_rows)
    X_hand, _ = build_table(hand_val_rows)
    
    X_comb = np.hstack([X_nv, X_hand])
    
    model = joblib.load( MODEL_PATH )
    probs = model.predict_proba(X_comb)
    preds = []
    confs = []
    for prob in probs:
        tier = pick_tier(prob, threshold=0.40)
        preds.append(tier)
        confs.append(prob[tier-1])
        
    print("------------")
    
    for i in range(3):
        print( f"Prediction: {preds[i]}, True: {y_nv[i]}, Confidence: {confs[i]:.3f}" )
    
    print("------------")
    
    n = 0
    total_conf = 0
    total_correct = 0
    for pred, conf, true in zip(preds, confs, y_nv):
        if conf >= 0.55:
            n += 1
            total_conf += conf
            if pred == true:
                total_correct +=1
    print( f"high:   n={n}   avg conf={(total_conf/n):.3f}   accuracy={(total_correct/n):.3f}" )
    
    n = 0
    total_conf = 0
    total_correct = 0
    for pred, conf, true in zip(preds, confs, y_nv):
        if 0.45 < conf < 0.55:
            n += 1
            total_conf += conf
            if pred == true:
                total_correct +=1
    print( f"med:   n={n}   avg conf={(total_conf/n):.3f}   accuracy={(total_correct/n):.3f}" )
    
    n = 0
    total_conf = 0
    total_correct = 0
    for pred, conf, true in zip(preds, confs, y_nv):
        if conf <= 0.45:
            n += 1
            total_conf += conf
            if pred == true:
                total_correct +=1
    print( f"low:   n={n}   avg conf={(total_conf/n):.3f}   accuracy={(total_correct/n):.3f}" )

    print("------------")
        
if __name__ == "__main__":
    main()