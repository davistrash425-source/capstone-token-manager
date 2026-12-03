from sklearn.linear_model import LogisticRegression # This is a logistic regression library
from router8.data import load_rows, rows_in_split # functions to import the data
from router8.features import build_table # build table ex: X = [[1,2,3],[2,3,4]]
                                         #                 y = [1,3]
from router8.metrics import accuracy, mean_abs_error, under_routing_rate, over_routing_rate # imports the metrics functions
import joblib
from pathlib import Path
import mord
import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
MODEL_PATH = ROOT / "models" / "ordinal_features.joblib"

def print_metrics( title: str, x, pred ):
    print(f"------{title}------")
    print(f"Accuracy: {accuracy(x, pred):.3f}")
    print(f"MAE: {mean_abs_error(x, pred):.3f}")
    print(f"Under rate: {under_routing_rate(x, pred):.3f}")
    print(f"Over rate: {over_routing_rate(x, pred):.3f}")
    

def main():
    train_rows = rows_in_split( load_rows(), "train" )
    val_rows = rows_in_split( load_rows(), "val" )
    
    # building the tables for training and validation
    X_train, y_train = build_table(train_rows)
    X_val, y_val = build_table(val_rows)
    
    X_train = np.array( X_train )
    y_train = np.array( y_train )
    X_val = np.array( X_val )
    y_val = np.array( y_val )
    
    # creates an lr model and fits it to the data
    model = mord.LogisticAT()
    model.fit( X_train, y_train )
    
    # creates a path to the file where the model will be stored and stores it there
    MODEL_PATH.parent.mkdir(exist_ok=True)
    joblib.dump(model, MODEL_PATH)
    
    y_pred_train = model.predict(X_train) # predicts y using training data training data
    y_pred = model.predict(X_val) # predicts y using validation data, not trained on
    y_pred_conf = model.predict_proba(X_val) # returns the four probabilities for each four option tiers
    y_baseline = [1] * len(y_pred) # creates a base line array where every value is [1]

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