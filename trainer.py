import pandas as pd

from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, r2_score, mean_absolute_error

from sklearn.linear_model import LogisticRegression, LinearRegression
from sklearn.tree import DecisionTreeClassifier, DecisionTreeRegressor
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor


def is_classification_problem(y):
    if y.dtype == "object":
        return True
    if y.nunique() <= 10:
        return True
    return False


def train_models(df, target_column):
    X = df.drop(columns=[target_column])
    y = df[target_column]

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42
    )

    results = []
    best_model_name = None
    best_score = -999
    best_model_object = None

    if is_classification_problem(y):
        problem_type = "Classification"

        models = {
            "Logistic Regression": LogisticRegression(max_iter=1000),
            "Decision Tree Classifier": DecisionTreeClassifier(),
            "Random Forest Classifier": RandomForestClassifier()
        }

        for name, model in models.items():
            model.fit(X_train, y_train)
            preds = model.predict(X_test)
            score = accuracy_score(y_test, preds)

            results.append({
                "Model": name,
                "Score": score,
                "Metric": "Accuracy"
            })

            if score > best_score:
                best_score = score
                best_model_name = name
                best_model_object = model

    else:
        problem_type = "Regression"

        models = {
            "Linear Regression": LinearRegression(),
            "Decision Tree Regressor": DecisionTreeRegressor(),
            "Random Forest Regressor": RandomForestRegressor()
        }

        for name, model in models.items():
            model.fit(X_train, y_train)
            preds = model.predict(X_test)

            score = r2_score(y_test, preds)
            mae = mean_absolute_error(y_test, preds)

            results.append({
                "Model": name,
                "Score": score,
                "MAE": mae,
                "Metric": "R2 Score"
            })

            if score > best_score:
                best_score = score
                best_model_name = name
                best_model_object = model

    results = sorted(results, key=lambda x: x["Score"], reverse=True)

    feature_importance = None

    if hasattr(best_model_object, "feature_importances_"):
        feature_importance = pd.DataFrame({
            "Feature": X.columns,
            "Importance": best_model_object.feature_importances_
        }).sort_values(by="Importance", ascending=False)

    return best_model_name, best_score, results, problem_type, feature_importance