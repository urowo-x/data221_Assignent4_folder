import pandas as pd
from sklearn.datasets import load_breast_cancer
from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeClassifier
from sklearn.metrics import accuracy_score

breast = load_breast_cancer()
X = breast.data
y = breast.target
feature_names = breast.feature_names

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)

model = DecisionTreeClassifier(criterion="entropy",max_depth=5, min_samples_split=10, random_state=42)
model.fit(X_train, y_train)

train_pre = model.predict(X_train)
test_pre = model.predict(X_test)
train_acc = accuracy_score(y_train, train_pre)
test_acc = accuracy_score(y_test, test_pre)
importance = model.feature_importances_
importance_df = pd.DataFrame({"feature": feature_names, "importance": importance}).sort_values(by="importance", ascending=False)

print(train_acc,test_acc)
print(importance_df.head(5).to_string(index=False))

#controlling model complexity can reduce overfitting
#feature importance tells which features are most useful for the model