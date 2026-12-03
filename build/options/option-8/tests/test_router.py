from router8.router import route

def test_tier_is_valid():
    result = route("fix this typo")
    assert 1 <= result.tier <= 4
    
def test_confidence_is_valid():
    result = route("fix this typo")
    assert 0 <= result.confidence <= 1