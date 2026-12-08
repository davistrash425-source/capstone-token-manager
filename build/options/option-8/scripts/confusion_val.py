from router8.data import load_rows, rows_in_split, NVIDIA_PATH
from router8.features import build_table, build_nv_class_table
from router8.policy import pick_tier
from router8.metrics import confusion_matrix
from pathlib import Path
import joblib
import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
MODEL_PATH = ROOT / "models" / "nv_features_task_hand.joblib"

def main():
    nv_val_rows = rows_in_split( load_rows(NVIDIA_PATH), "val" )
    hand_val_rows = rows_in_split( load_rows(), "val" )
    
    assert [r["id"] for r in nv_val_rows] == [r["id"] for r in hand_val_rows]
    
    X_nv, y_nv = build_nv_class_table(nv_val_rows)
    X_hand, _ = build_table(hand_val_rows)
    
    X_comb = np.hstack([X_nv, X_hand])
    
    model = joblib.load( MODEL_PATH )
    probs = model.predict_proba(X_comb)
    preds = []
    for prob in probs:
        preds.append(pick_tier(prob, threshold=0.40))
    con_matrix = confusion_matrix( y_nv, preds )
    for i, row in enumerate(con_matrix, start=1):
        print( f"true: {i}, row: {row}" )
    
    
if __name__ == "__main__":
    main()