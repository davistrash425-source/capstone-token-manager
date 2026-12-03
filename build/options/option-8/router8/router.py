from dataclasses import dataclass
import joblib
from pathlib import Path
from router8.features import message_features

HERE = Path( __file__ ).resolve().parent
ROOT = HERE.parent
MODEL_PATH = ROOT / "models" / "lr_features.joblib"
MODEL = joblib.load(MODEL_PATH)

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
    
    pred = MODEL.predict ( table )
    conf = MODEL.predict_proba( table )
    
    return RouteResult( int(pred[0]), MODEL_NAMES[pred[0]], float(max(conf[0])) )