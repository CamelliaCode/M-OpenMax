import pickle
import numpy as np
from sklearn.model_selection import train_test_split

def data_pred():
    with open('../dataset1/datasets_25classes.pkl', 'rb') as f:
        train_data_dict = pickle.load(f)

    data = train_data_dict['data']
    labels = train_data_dict['label']
    X_train, X_test, y_train, y_test = train_test_split(data, labels, test_size=0.2, random_state=42,
                                                      stratify=labels)

    return X_train, X_test, y_train, y_test
def data_train():

    X_train, _, y_train, _ = data_pred()

    mask = y_train < 20
    X_train = X_train[mask]
    y_train = y_train[mask]

    # labels11, counts = np.unique(y_train, return_counts=True)
    # for label, count in zip(labels11, counts):
    #     print(f"Label {label}: {count} samples")

    X_train, X_val, y_train, y_val = train_test_split(X_train, y_train, test_size=0.2, random_state=42,
                                                      stratify=y_train)

    return X_train, X_val, y_train, y_val


def data_test():

    _, X_test,_, y_test = data_pred()
    # labels11, counts = np.unique(y_test, return_counts=True)
    # for label, count in zip(labels11, counts):
    #     print(f"Label {label}: {count} samples")

    return X_test, y_test

if __name__ == "__main__":
    X_train, X_val, y_train, y_val = data_train()
    X_test, y_test = data_test()
    print(X_train.shape)
    print(X_val.shape)
    print(X_test.shape)


