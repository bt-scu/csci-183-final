import matplotlib.pyplot as plt
import numpy as np

#assume we take in dfs
def plot_actual_vs_predicted(y_test, y_pred, model_name):
  plt.figure(figsize=(7, 5))
  plt.scatter(y_pred, y_test, s=3, alpha=0.1)
  plt.plot([1, 4], [1, 4], color="red", label="Perfect prediction")
  plt.title(f"Predicted Post-Semester GPA vs Actual Post-Semester GPA | {model_name}")
  plt.xlabel("Predicted Post-Semester GPA")
  plt.ylabel("Actual Post-Semester GPA")
  plt.legend()
  plt.show()