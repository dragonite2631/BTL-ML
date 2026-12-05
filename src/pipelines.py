"""Classical models and preprocessing shared by the development experiments."""

from time import perf_counter

from sklearn.dummy import DummyClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.naive_bayes import GaussianNB
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from sklearn.tree import DecisionTreeClassifier
from xgboost import XGBClassifier


class TimedScaler(StandardScaler):
    def fit_transform(self, X, y=None, **params):
        start = perf_counter()
        result = super().fit_transform(X, y, **params)
        self.fit_transform_seconds_ = perf_counter() - start
        return result


def make_pipeline(name, params, n_classes, scale=None, seed=42):
    fixed = {
        "dummy": (DummyClassifier, dict(random_state=seed)),
        "lr": (LogisticRegression, dict(max_iter=5000)),
        "gnb": (GaussianNB, {}),
        "knn": (KNeighborsClassifier, dict(metric="euclidean", n_jobs=4)),
        "dt": (DecisionTreeClassifier, dict(random_state=seed)),
        "rf": (RandomForestClassifier, dict(n_estimators=200, max_features="sqrt", random_state=seed, n_jobs=4)),
        "svm": (SVC, dict(probability=False, random_state=seed)),
        "xgb": (XGBClassifier, dict(n_estimators=300, tree_method="hist", random_state=seed,
                                    subsample=0.8, colsample_bytree=1., reg_lambda=1., n_jobs=4,
                                    objective="binary:logistic" if n_classes == 2 else "multi:softprob")),
    }
    cls, defaults = fixed[name]
    use_scaler = name in {"knn", "svm", "lr"} if scale is None else scale
    return Pipeline([("scale", TimedScaler() if use_scaler else "passthrough"),
                     ("model", cls(**(defaults | params)))])
