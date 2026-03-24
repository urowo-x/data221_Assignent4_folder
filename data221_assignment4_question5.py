import numpy as np
import matplotlib.pyplot as plt
import tensorflow as tf
from sklearn.datasets import load_breast_cancer
from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import confusion_matrix, accuracy_score, ConfusionMatrixDisplay
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Dense

np.random.seed(42)
tf.random.set_seed(42)
breast = load_breast_cancer()
X = breast.data
y = breast.target
target_names = breast.target_names
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)

model_tree = DecisionTreeClassifier(criterion="entropy", max_depth=5, min_samples_split=10, random_state=42)
model_tree.fit(X_train,y_train)
tree_pre = model_tree.predict(X_test)
tree_confusion_matrix = confusion_matrix(y_test, tree_pre)

print(tree_confusion_matrix)

scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)
nn_model = Sequential()
nn_model.add(Dense(16, activation="relu", input_shape=(X_train_scaled.shape[1],)))
nn_model.add(Dense(1, activation="sigmoid"))
nn_model.compile(optimizer="adam", loss="binary_crossentropy", metrics=["accuracy"])
nn_model.fit(X_train_scaled, y_train, epochs=30, batch_size=16, verbose=0)
nn_pre_prob = nn_model.predict(X_test_scaled, verbose=0)
nn_pre = (nn_pre_prob > 0.5).astype(int).flatten()
nn_confusion_matrix = confusion_matrix(y_test, nn_pre)

print(nn_confusion_matrix)

#tree : easier to explain and understand, it might overfit
#neural : able to learn harder relationships, it is harder to explain and understand
#i pick tree