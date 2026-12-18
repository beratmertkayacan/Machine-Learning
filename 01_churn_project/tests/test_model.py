import pytest
from sklearn.metrics import roc_auc_score

from src.data import load_data, split
from src.train import build_model


@pytest.fixture(scope="module")
def trained():
    X, y = load_data()
    X_train, X_test, y_train, y_test = split(X, y)
    return build_model(X).fit(X_train, y_train), X_test, y_test


def test_probabilities_are_valid(trained):
    model, X_test, _ = trained
    proba = model.predict_proba(X_test)[:, 1]
    assert len(proba) == len(X_test)
    assert ((proba >= 0) & (proba <= 1)).all()


def test_unseen_category_does_not_crash(trained):
    model, X_test, _ = trained
    row = X_test.head(1).assign(Contract="Three year")
    assert model.predict_proba(row).shape == (1, 2)


def test_model_is_better_than_chance(trained):
    model, X_test, y_test = trained
    assert roc_auc_score(y_test, model.predict_proba(X_test)[:, 1]) > 0.8
