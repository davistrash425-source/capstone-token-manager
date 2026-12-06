from router8.nvidia_features import nvidia_features
from router8.features import message_features
from router8.policy import pick_tier
from dataclasses import dataclass
from pathlib import Path
import numpy as np
import joblib

HERE = Path( __file__ ).resolve().parent
ROOT = HERE.parent
LR_MODEL_PATH = ROOT / "models" / "ordinal_combined.joblib"
LR_MODEL = joblib.load(LR_MODEL_PATH)
THRESHOLD = 0.40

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
    
    features =  list(nvidia_features(message).values()) + list(message_features(message).values())
    conf_s = LR_MODEL.predict_proba( np.array([features]) )
    tier = pick_tier(conf_s[0], THRESHOLD)
    
    return RouteResult( tier, MODEL_NAMES[tier], float(conf_s[0][tier-1]) )
