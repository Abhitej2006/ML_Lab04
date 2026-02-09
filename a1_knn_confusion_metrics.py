import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.neighbors import KNeighborsClassifier
from sklearn.metrics import confusion_matrix, precision_score, recall_score, f1_score
from sklearn.preprocessing import LabelEncoder
from sklearn.impute import SimpleImputer

def load_data(path):
    df = pd.read_csv(path)

    # select only numeric features
    X = df.select_dtypes(include='number')

    # handle missing values
    imputer = SimpleImputer(strategy='mean')
    X = imputer.fit_transform(X)

    # label column
    y = df.iloc[:, -1]
    if y.dtype == 'object':
        y = LabelEncoder().fit_transform(y)

    return X, y

def evaluate(model, X, y):
    preds = model.predict(X)
    return (
        confusion_matrix(y, preds),
        precision_score(y, preds, average='weighted'),
        recall_score(y, preds, average='weighted'),
        f1_score(y, preds, average='weighted')
    )

if __name__ == "__main__":
    X, y = load_data("data/TheMemeTeam_voice_features_full.csv")

    Xtr, Xte, ytr, yte = train_test_split(
        X, y, test_size=0.2, random_state=42
    )

    model = KNeighborsClassifier(n_neighbors=3)
    model.fit(Xtr, ytr)

    print("Train:", evaluate(model, Xtr, ytr))
    print("Test :", evaluate(model, Xte, yte))
