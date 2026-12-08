import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from statsmodels.miscmodels.ordinal_model import OrderedModel

# res = OrderedModel(df["y"], df[["x"]], distr="logit").fit(method="bfgs")

x_grid = np.linspace(df["x"].min(), df["x"].max(), 200)
probs = np.asarray(res.predict(exog=pd.DataFrame({"x": x_grid})))  # shape (200, 4)

labels = ["Cat 1", "Cat 2", "Cat 3", "Cat 4"]
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11, 4))

# One curve per category
for k, lab in enumerate(labels):
    ax1.plot(x_grid, probs[:, k], label=lab)
ax1.set(xlabel="x", ylabel="P(Y = category)", title="Category probabilities")
ax1.legend()

# Stacked: the shares always add up to 1
ax2.stackplot(x_grid, probs.T, labels=labels, alpha=0.8)
ax2.set(xlabel="x", ylabel="Cumulative probability", title="Stacked")
plt.tight_layout()
plt.show()