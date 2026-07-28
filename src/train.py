from sklearn.datasets import load_iris
from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeClassifier
from sklearn.metrics import accuracy_score, confusion_matrix, ConfusionMatrixDisplay
import matplotlib.pyplot as plt
import joblib
import os

iris = load_iris()
X = iris.data  # shape (150, 4)
Y = iris.target  # shape (150,)
print(iris.feature_names, iris.target_names)

X_train, X_test, Y_train, Y_test = train_test_split(X, Y, test_size=0.2, random_state=42)

model = DecisionTreeClassifier(random_state=42)
model.fit(X_train, Y_train)
y_pred = model.predict(X_test)
print("Predictions:", y_pred[:5])  # Print first 5 predictions
print("True labels:", Y_test[:5])  # Print first 5 true labels

accuracy = accuracy_score(Y_test, y_pred)
print("Accuracy:", accuracy)

cm = confusion_matrix(Y_test, y_pred)
print("Confusion Matrix:")
print(cm)

os.makedirs('outputs', exist_ok=True)
joblib.dump(model, 'outputs/decision_tree_model.joblib')

disp = ConfusionMatrixDisplay(confusion_matrix=cm, display_labels=iris.target_names)
disp.plot(cmap=plt.cm.Blues)
plt.title("Confusion Matrix")
plt.savefig('outputs/confusion_matrix.png', dpi=300, bbox_inches='tight')
plt.close()

