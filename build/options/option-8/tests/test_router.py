from router8.router import route, MODEL_NAMES

def test_tier_is_valid():
    result = route("fix this typo")
    assert 1 <= result.tier <= 4
    
def test_confidence_is_valid():
    result = route("fix this typo")
    assert 0 <= result.confidence <= 1
    
def test_route_is_valid():
    result = route("fix this typo")
    assert result.model == MODEL_NAMES[result.tier]