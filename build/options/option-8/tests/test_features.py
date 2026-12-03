from router8.data import load_rows, rows_in_split
from router8.features import build_table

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
        