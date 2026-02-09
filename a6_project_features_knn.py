
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.neighbors import KNeighborsClassifier

df = pd.read_csv("data/TheMemeTeam_voice_features_full.csv")

X = df.select_dtypes(include='number').iloc[:, :2]
y = df.iloc[:, -1]

Xtr, Xte, ytr, yte = train_test_split(X, y, test_size=0.2, random_state=42)

model = KNeighborsClassifier(n_neighbors=3)
model.fit(Xtr, ytr)

print(model.score(Xtr, ytr), model.score(Xte, yte))
