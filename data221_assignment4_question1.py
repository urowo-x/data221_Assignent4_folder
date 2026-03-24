from sklearn.datasets import load_breast_cancer

breast = load_breast_cancer()
X = breast.data
y = breast.target
target_name = breast.target_names
print({X.shape})
print({y.shape})

print(target_name[0], sum(y == 0))
print(target_name[1], sum(y == 1))

#dataset is not balanced, one sample has way more than the other one, is important because it effects accuracy