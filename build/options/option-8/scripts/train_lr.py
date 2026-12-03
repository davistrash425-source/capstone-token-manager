from sklearn.linear_model import LogisticRegression
from router8.data import load_rows, rows_in_split
from router8.features import build_table
from router8.metrics import accuracy, mean_abs_error, under_routing_rate, over_routing_rate
import joblib
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
MODEL_PATH = ROOT / "models" / "lr_features.joblib"

def print_metrics( title: str, x, pred ):
    print(f"------{title}------")
    print(f"Accuracy: {accuracy(x, pred):.3f}")
    print(f"MAE: {mean_abs_error(x, pred):.3f}")
    print(f"Under rate: {under_routing_rate(x, pred):.3f}")
    print(f"Over rate: {over_routing_rate(x, pred):.3f}")
    

def main():
    train_rows = rows_in_split( load_rows(), "train" )
    val_rows = rows_in_split( load_rows(), "val" )
    
    X_train, y_train = build_table(train_rows)
    X_val, y_val = build_table(val_rows)
    
    model = LogisticRegression(max_iter=1000)
    model.fit( X_train, y_train )
    MODEL_PATH.parent.mkdir(exist_ok=True)
    joblib.dump(model, MODEL_PATH)
    y_pred_train = model.predict(X_train)
    y_pred = model.predict(X_val)
    y_pred_conf = model.predict_proba(X_val)
    y_baseline = [1] * len(y_pred)

    for i in range(5):
        row = val_rows[i]
        print("------")
        print( f"Message: {row["message"]}" )
        print( f"True: {y_val[i]}" )
        print( f"Predicted: {y_pred[i]}, Confidence: {max(y_pred_conf[i]):.3f}" )
    
    print_metrics( "Validation Score", y_val, y_pred )
    
    print_metrics( "Baseline Score", y_val, y_baseline )
    
    print_metrics( "Train Score", y_train, y_pred_train )
    
    


if __name__ == "__main__":
    main()