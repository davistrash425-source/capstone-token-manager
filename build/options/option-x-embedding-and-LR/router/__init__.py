"""Model router, Option 2: embedding model + logistic regression.

    from router import choose_model
    choose_model({"message": "Fix the typo in the README", "models": [...]})
"""

from .router import Router, choose_model

__all__ = ["Router", "choose_model"]
