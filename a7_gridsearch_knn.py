
import pandas as pd
from sklearn.model_selection import train_test_split, GridSearchCV
from sklearn.neighbors import KNeighborsClassifier

df = pd.read_csv("data/TheMemeTeam_voice_features_full.csv")

X = df.iloc[:, :-1]
y = df.iloc[:, -1]

Xtr, Xte, ytr, yte = train_test_split(X, y, test_size=0.2, random_state=42)

params = {'n_neighbors': range(1,16)}
gs = GridSearchCV(KNeighborsClassifier(), params, cv=5)
gs.fit(Xtr, ytr)

print(gs.best_params_)
