from router8.router import route, MODEL_NAMES
import pytest

def test_tier_is_valid():
    result = route("fix this typo")
    assert 1 <= result.tier <= 4
    
def test_confidence_is_valid():
    result = route("fix this typo")
    assert 0 <= result.confidence <= 1
    
def test_route_is_valid():
    result = route("fix this typo")
    assert result.model == MODEL_NAMES[result.tier]
    
def test_ord_thresh():
    assert route("fix this typo").confidence == pytest.approx(0.566, abs=0.001)
    assert route("add a login page to my app and connect it to the database with tests please").confidence == pytest.approx(0.327, abs=0.001)
    
def test_ord_tier():
    assert route("fix this typo").tier == 1
    assert route("add a login page to my app and connect it to the database with tests please").tier == 3