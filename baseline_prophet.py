
from prophet import Prophet

def prophet_forecast(df, horizon):
    data = df.reset_index().rename(columns={"index":"ds","y":"y"})
    model = Prophet()
    model.fit(data)
    future = model.make_future_dataframe(periods=horizon, freq="H")
    forecast = model.predict(future)
    return forecast.tail(horizon)["yhat"].values
