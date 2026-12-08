from router8.data import load_rows, rows_in_split, NVIDIA_PATH
from router8.features import build_table, build_nvidia_table
from pathlib import Path

def test_build_table_one_row():
    rows = [
        {"message":"What is git?", "tier": 1}
    ]
    X, y = build_table(rows)
    
    assert X == [[3, 0, 1]]
    assert y == [1]
    
def test_build_table_train_rows():
    rows = load_rows()
    train_rows = rows_in_split(rows, "train")
    
    X, y = build_table(train_rows)
    
    assert len(X) == 549
    assert len(y) == 549
    
    for item in X:
        assert len(item) == 3
        
def test_nvidia_table_mine():
    rows = [{"id": "x", "split": "train", "tier": 2, "features": {"a": 1.0, "b": 2.0}}]
    X, y = build_nvidia_table(rows)
    assert X == [[1.0, 2.0]]
    assert y == [2]

def test_nvidia_table_real_train():
    rows = rows_in_split( load_rows(NVIDIA_PATH), "train" )
    
    X, y = build_nvidia_table(rows)
    
    assert len(X) == 549
    assert len(y) == 549
    
    for x in X:
        assert len(x) == 6
        