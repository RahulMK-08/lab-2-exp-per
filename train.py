import mlflow
import mlflow.sklearn
from sklearn.datasets import load_iris
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score


X,y=load_iris(return_X_y=True)
x_train,x_test,y_train,y_test=train_test_split(X,y,test_size=0.2,random_state=42)

with mlflow.start_run():
    n=50
    model=RandomForestClassifier(n_estimators=n)
    model.fit(x_train,y_train)

    accuracy=accuracy_score(y_test,model.predict(x_test))

    mlflow.log_param("n_estimator",n)
    mlflow.log_metric("accuracy",accuracy)
    mlflow.sklearn.log_model(model,
                             name="model",
                             skops_trusted_types=["sklearn.tree._tree.Tree"])

    print(f"Accuracy:{accuracy:.4f}")


