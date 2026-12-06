from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score
from sklearn.dummy import DummyRegressor
from sklearn.inspection import permutation_importance
import math
import pandas as pd

def mean_baseline_metrics(X_train, y_train, X_test, y_test): 
  dummy_regr = DummyRegressor(strategy="mean")
  dummy_regr.fit(X_train, y_train)  
  y_pred = dummy_regr.predict(X_test)

  return(regression_metrics(y_test, y_pred))


#Use for XGboost and Linear regression
def regression_metrics(y, y_pred):
  mse=mean_squared_error(y, y_pred)
  return {
    "MSE": mse,
    "RMSE": math.sqrt(mse),
    "MAE": mean_absolute_error(y, y_pred),
    "R2": r2_score(y, y_pred)
  }
  

def get_permutation_importance(model, X_test, y_test, n_repeats=10, seed=42):
  result = permutation_importance(model, X_test, y_test, n_repeats=n_repeats, random_state=seed, scoring=["neg_mean_squared_error", "neg_root_mean_squared_error"])
  
  return (
    pd.DataFrame({
      "feature": X_test.columns,
      "mse_increase": result["neg_mean_squared_error"].importances_mean,
      "rmse_increase": result["neg_root_mean_squared_error"].importances_mean,
    }).sort_values("rmse_increase", ascending=False)
  )
  