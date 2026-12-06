import pytest
from router8.nvidia_features import nvidia_features

def test_feature_names():
    result = nvidia_features("fix the race condition")
    assert list(result.keys()) == [ "creativity_scope", "reasoning" , "contextual_knowledge" , "number_of_few_shots" , "domain_knowledge" , "constraint_ct" ]
    
def test_feature_values():
    result = nvidia_features("fix the race condition")
    expected = {'creativity_scope': 0.013879613019526005, 'reasoning': 0.012862639501690865, 'contextual_knowledge': 0.9437486529350281, 'number_of_few_shots': 0.017259569838643074, 'domain_knowledge': 0.7732800841331482, 'constraint_ct': 0.01668511889874935}
    for name, value in expected.items():
        assert result[name] == pytest.approx(value, abs=0.005)