import pandas as pd
import matplotlib.pyplot as plt
import ast
#svm + tfidf
df = pd.read_csv("training_validation_results.csv")

results = df[
    (df["Representation"] == "TF-IDF") &
    (df["Classifier"] == "SVM")
].copy()
#extract c
results["C"] = results["Parameters"].apply(
    lambda x: ast.literal_eval(x)["C"]
)
#sort c
results = results.sort_values("C").reset_index(drop=True)
#get gap 
results["Overfitting Gap"] = (
    results["Training Macro F1"] -
    results["Validation Macro F1"]
)
#highesr validation macro f1 
best_index = results["Validation Macro F1"].idxmax()
# to write in graph
best_c = results.loc[best_index, "C"]
best_score = results.loc[best_index, "Validation Macro F1"]
best_gap = results.loc[best_index, "Overfitting Gap"]

plt.figure(figsize=(12, 7))

plt.plot(
    results["C"],
    results["Training Macro F1"],
    marker="o",
    markersize=8,
    linewidth=2,
    label="Training Macro F1"
)

plt.plot(
    results["C"],
    results["Validation Macro F1"],
    marker="o",
    markersize=8,
    linewidth=2,
    label="Validation Macro F1"
)

plt.scatter(
    best_c,
    best_score,
    color="red",
    s=150,
    zorder=5,
    label="Best Configuration"
)

plt.annotate(
    f"Best C = {best_c}\nValidation F1 = {best_score:.3f}\nGap = {best_gap:.3f}",
    xy=(best_c, best_score),
    xytext=(15, -45),
    textcoords="offset points",
    arrowprops=dict(arrowstyle="->")
)

plt.title("Overfitting Analysis - TF-IDF + SVM", fontsize=15)
plt.xlabel("C Hyperparameter", fontsize=12)
plt.ylabel("Macro F1 Score", fontsize=12)

plt.xscale("log")
plt.xticks(results["C"], results["C"])
plt.ylim(0, 1.05)

plt.legend()
plt.grid(True, alpha=0.3)
plt.tight_layout()

plt.savefig("svm_overfitting_graph.png", dpi=300, bbox_inches="tight")
plt.show()

print("Best C:", best_c)
print("Best Validation Macro F1:", round(best_score, 4))
print("Training Macro F1:", round(results.loc[best_index, "Training Macro F1"], 4))
print("Overfitting Gap:", round(best_gap, 4))