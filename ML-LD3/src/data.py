import numpy as np
from sklearn.datasets import load_wine
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import MinMaxScaler

def load_data():
    dataset = load_wine()
    X = dataset.data
    y = dataset.target

    print(f"[data] Duomenys įkelti: {X.shape[0]} pavyzdžių, {X.shape[1]} požymių, {len(np.unique(y))} klasių")

    return X, y, dataset

##  x' = 2 * (x - x_min) / (x_max - x_min) - 1
def normalize(X_train, X_test):
    scaler = MinMaxScaler(feature_range=(-1, 1))
    X_train_norm = scaler.fit_transform(X_train)
    X_test_norm = scaler.transform(X_test)

    print(f"[data] Duomenys normalizuoti: požymiai skalėje [0, 1]")
    return X_train_norm, X_test_norm, scaler

def split_data(X, y, test_size = 0.2, random_state = 42):
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size = test_size, random_state = random_state)
    print(f"[data] Duomenys padalinti: {X_train.shape[0]} mokymo, {X_test.shape[0]} testavimo pavyzdžių")
    return X_train, X_test, y_train, y_test

def prepare_data():
    X, y, dataset = load_data()
    X_train, X_test, y_train, y_test = split_data(X, y)
    X_train_norm, X_test_norm, scaler = normalize(X_train, X_test)

    return X_train_norm, X_test_norm, y_train.astype(int), y_test.astype(int), scaler, dataset