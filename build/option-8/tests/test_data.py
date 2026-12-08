from router8.data import load_rows, rows_in_split

def test_data_lines():
    rows = load_rows()
    assert len(rows) == 773

def test_rows_per_split():
    rows = load_rows()
    train_rows = rows_in_split(rows, "train")
    test_rows = rows_in_split(rows, "test")
    val_rows = rows_in_split( rows, "val" )
    assert len(train_rows) == 549
    assert len(test_rows) == 112
    assert len(val_rows) == 112