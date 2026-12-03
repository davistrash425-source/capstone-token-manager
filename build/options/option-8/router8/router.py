from dataclasses import dataclass

@dataclass
class RouteResult:
    tier: int
    model: str
    confidence: float
    
def route(message:str) -> RouteResult:
    return RouteResult( 2, "sonnet", 0.5 )