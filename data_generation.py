
import numpy as np
import pandas as pd

def generate_dataset(n=2000, seed=42):
    np.random.seed(seed)
    t = np.arange(n)
    load = 50 + 10*np.sin(2*np.pi*t/24) + 5*np.sin(2*np.pi*t/168)
    temp = 25 + 8*np.sin(2*np.pi*t/365)
    noise = np.random.normal(0, 2, n)
    y = load + 0.3*temp + noise
    return pd.DataFrame({"load": load, "temp": temp, "y": y})
