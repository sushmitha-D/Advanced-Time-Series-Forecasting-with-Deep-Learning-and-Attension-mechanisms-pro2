
def rolling_origin(data, window, horizon, step):
    folds = []
    for i in range(window, len(data)-horizon, step):
        train = data[:i]
        test = data[i:i+horizon]
        folds.append((train, test))
    return folds
