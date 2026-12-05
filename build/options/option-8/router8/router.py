from dataclasses import dataclass
import joblib
from pathlib import Path
from router8.features import message_features
from router8.policy import pick_tier
import numpy as np

# tamara's computer test
# do we  like chiken?

HERE = Path( __file__ ).resolve().parent
ROOT = HERE.parent
MODEL_PATH = ROOT / "models" / "ordinal_features.joblib"
MODEL = joblib.load(MODEL_PATH)
THRESHOLD = 0.45

MODEL_NAMES = {
    1: "haiku",
    2: "sonnet", 
    3: "opus",
    4: "fable"
}

@dataclass
class RouteResult:
    tier: int
    model: str
    confidence: float
    
def route(message:str) -> RouteResult:
    
    features = message_features(message)
    table = [list(features.values())]
    
    conf_s = MODEL.predict_proba( np.array(table) )
    
    tier = pick_tier(conf_s[0], THRESHOLD)
    
    return RouteResult( tier, MODEL_NAMES[tier], float(conf_s[0][tier-1]) )
