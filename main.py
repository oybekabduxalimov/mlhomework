import joblib

from sklearn.datasets import load_iris
from sklearn.linear_model import LogisticRegression

X = load_iris(as_frame = True).data
y = load_iris(as_frame = True).target
class_names = load_iris().target_names

model = LogisticRegression(max_iter = 200)
model.fit(X, y)

joblib.dump((model, class_names), 'iris_model.pkl')

print('Model has been saved')