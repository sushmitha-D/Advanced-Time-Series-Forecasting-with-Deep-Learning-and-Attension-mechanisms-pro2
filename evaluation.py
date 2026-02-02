
import numpy as np
from sklearn.metrics import mean_squared_error, mean_absolute_error

def metrics(y, yhat):
    rmse = mean_squared_error(y, yhat, squared=False)
    mae = mean_absolute_error(y, yhat)
    direction = np.mean(np.sign(np.diff(y)) == np.sign(np.diff(yhat)))
    return rmse, mae, direction
