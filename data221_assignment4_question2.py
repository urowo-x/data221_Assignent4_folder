from sklearn.datasets import load_breast_cancer
from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeClassifier
from sklearn.metrics import accuracy_score

breast = load_breast_cancer()
X = breast.data
y = breast.target

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)

model = DecisionTreeClassifier(criterion="entropy", random_state=42)
model.fit(X_train, y_train)

train_pre = model.predict(X_train)
test_pre = model.predict(X_test)
train_acc = accuracy_score(y_train, train_pre)
test_acc = accuracy_score(y_test, test_pre)

print("training accuracy:", train_acc)
print("test accuracy:", test_acc)

#high entropy means a node has many class, low entropy means the less class it has
#If training accuracy is much higher than test accuracy, the model may be overfitting