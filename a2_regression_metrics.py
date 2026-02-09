
import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_squared_error, r2_score

def metrics(y_true, y_pred):
    mse = mean_squared_error(y_true, y_pred)
    rmse = np.sqrt(mse)
    mape = np.mean(np.abs((y_true - y_pred) / y_true)) * 100
    r2 = r2_score(y_true, y_pred)
    return mse, rmse, mape, r2

if __name__ == "__main__":
    df = pd.read_excel("data/Lab Session Data.xlsx")
    X = df.iloc[:, :-1]
    y = df.iloc[:, -1]

    Xtr, Xte, ytr, yte = train_test_split(X, y, test_size=0.2, random_state=42)

    model = LinearRegression()
    model.fit(Xtr, ytr)

    preds = model.predict(Xte)
    print(metrics(yte, preds))
