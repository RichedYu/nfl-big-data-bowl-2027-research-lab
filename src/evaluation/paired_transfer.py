"""Grouped comparisons of nested motion representations on identical holdouts."""
import numpy as np
from sklearn.linear_model import Ridge
from sklearn.model_selection import KFold
from sklearn.preprocessing import StandardScaler


def folds(people, n, seed):
    """Assign stable folds once to unique person identifiers."""
    people = np.unique(people)
    return {people[i]: k for k, (_, test) in enumerate(
        KFold(n_splits=n, shuffle=True, random_state=seed).split(people)) for i in test}


def prediction(train, test, y, feature_sets, alpha, probability=False):
    out = {"M0": np.full(len(test), np.mean(y))}
    for name, columns in feature_sets.items():
        scaler = StandardScaler().fit(train[:, columns])
        ridge = Ridge(alpha=alpha).fit(scaler.transform(train[:, columns]), y)
        out[name] = ridge.predict(scaler.transform(test[:, columns]))
    return {name: np.clip(value, 0, 1) for name, value in out.items()} if probability else out


def oof(x, y, groups, feature_sets, alpha, probability=False):
    result = {name: np.full(len(y), np.nan) for name in ("M0", *feature_sets)}
    for fold in sorted(set(groups)):
        test = groups == fold
        train = ~test
        if train.sum() < 3:
            raise ValueError("Insufficient independent training observations")
        p = prediction(x[train], x[test], y[train], feature_sets, alpha, probability)
        for name, value in p.items():
            result[name][test] = value
    return result


def paired_squared_gain(y, simpler, richer):
    return (y - simpler) ** 2 - (y - richer) ** 2


def unknown_binary_gain_bounds(y, simpler, richer):
    zero = paired_squared_gain(0, simpler, richer)
    one = paired_squared_gain(1, simpler, richer)
    exact = paired_squared_gain(y, simpler, richer)
    return (np.where(np.isnan(y), np.minimum(zero, one), exact),
            np.where(np.isnan(y), np.maximum(zero, one), exact))
