from router8.metrics import accuracy, mean_abs_error, under_routing_rate, over_routing_rate, confusion_matrix
import pytest

def test_accuracy_is_valid():
    y_true = [1, 2, 3, 4]
    y_pred = [1, 2, 4, 4]
    result = accuracy(y_true, y_pred)
    assert result == pytest.approx(0.75)


def test_mean_abs_error():
    y_true = [1, 2, 3, 4]
    y_pred = [1, 2, 4, 4]
    result = mean_abs_error( y_true, y_pred )
    assert result == pytest.approx(0.25)
    
def test_accuracy_and_mean_abs_true():
    y_true = [1, 2, 3, 4]
    y_pred_perfect = [1, 2, 3, 4]
    result_accuracy = accuracy(y_true, y_pred_perfect)
    result_mae = mean_abs_error(y_true, y_pred_perfect)
    
    assert result_accuracy == 1
    assert result_mae == 0
    
def test_under_routing_rate():
    y_true = [1, 2, 3, 4]
    y_pred = [1, 1, 4, 3]
    assert under_routing_rate(y_true, y_pred) == pytest.approx(0.5)


def test_under_routing_none():
    y_true = [1, 2, 3, 4]
    y_pred = [1, 2, 4, 4]
    assert under_routing_rate(y_true, y_pred) == pytest.approx(0.0)
    
def test_over_routing_rate():
    y_true = [1, 2, 3, 4]
    y_pred = [1, 1, 4, 3]
    assert over_routing_rate(y_true, y_pred) == pytest.approx(0.25)
    
def test_confusion_matrix():
    y_true = [1, 2, 3, 4]
    y_pred = [1, 1, 4, 3]
    
    assert confusion_matrix(y_true, y_pred) == [
        [1, 0, 0, 0],
        [1, 0, 0, 0],
        [0, 0, 0, 1],
        [0, 0, 1, 0]
    ]
    
def test_confusion_matrix_six_messages():
    y_true = [1, 1, 2, 3, 4, 4]
    y_pred = [1, 2, 2, 2, 4, 3]
    
    assert confusion_matrix( y_true, y_pred ) == [
        [1, 1, 0, 0],
        [0, 1, 0, 0],
        [0, 1, 0, 0],
        [0, 0, 1, 1]
    ]