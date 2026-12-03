from router8.policy import pick_tier

def test_threshold_0_6():
    assert pick_tier([0.5, 0.3, 0.1, 0.1], 0.6) == 1
def test_threshold_0_4():
    assert pick_tier([0.5, 0.3, 0.1, 0.1], 0.4) == 2
def test_threshold_0_1_5():
    assert pick_tier([0.5, 0.3, 0.1, 0.1], 0.15) == 3
def test_threshold_0_0_5():
    assert pick_tier([0.5, 0.3, 0.1, 0.1], 0.05) == 4
def test_threshold_1_0():
    assert pick_tier([0.5, 0.3, 0.1, 0.1], 1.0) == 1