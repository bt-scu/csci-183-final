from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score
from sklearn.dummy import DummyRegressor
import math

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
