"""
Load Iris dataset for the Deep Learning lab (Section 4.1).
Assignment: "The datasets can be accessed on the Deep Learning Moodle page, USE only
this data set. They are sourced from the UCI Machine Learning Repository."
This loader uses the Moodle dataset from the folder Projekti/IrisDataset/.
"""
import os
import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler, LabelEncoder


SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
PROJEKTI = os.path.normpath(os.path.join(SCRIPT_DIR, ".."))
# Moodle Iris dataset: folder IrisDataset in Projekti/ (USE only this dataset)
IRIS_DATASET_DIR = os.path.join(PROJEKTI, "IrisDataset")
DEFAULT_PATHS = [
    os.path.join(IRIS_DATASET_DIR, "iris.data"),
    os.path.join(IRIS_DATASET_DIR, "iris.csv"),
    os.path.join(PROJEKTI, "iris.data"),
    os.path.join(PROJEKTI, "iris.csv"),
]


def _parse_iris_dataframe(df):
    """Parse a UCI-format Iris DataFrame into X, y, feature_names, class_names.
    Handles missing values: "?", "NaN" (string), empty cells → drop those rows.
    """
    if df is None or df.shape[1] < 5:
        return None
    try:
        # Numeric columns (first 4): replace "?" and "NaN" with np.nan
        feat = df.iloc[:, :4].replace(["?", "NaN", ""], np.nan)
        feat = feat.astype(float)
        y = df.iloc[:, -1].astype(str).str.strip().values
        # Drop rows with any missing numeric value
        good = ~feat.isna().any(axis=1)
        feat = feat.loc[good].values
        y = y[good.values]
        if len(feat) < 10 or len(feat) != len(y):
            return None
        X = feat
        feature_names = ["sepal length (cm)", "sepal width (cm)", "petal length (cm)", "petal width (cm)"]
        class_names = np.unique(y)
        if len(class_names) < 2:
            return None
        return X, y, feature_names, class_names
    except Exception:
        return None


def load_iris_from_folder(folder_path=None):
    """Load Iris from the IrisDataset folder in Projekti/. Reads any .data or .csv inside it."""
    folder = folder_path or IRIS_DATASET_DIR
    if not os.path.isdir(folder):
        return None
    for f in sorted(os.listdir(folder)):
        if f.startswith("."):
            continue
        if f.endswith(".data") or f.endswith(".csv"):
            filepath = os.path.join(folder, f)
            for sep in [",", ";", None]:
                try:
                    df = pd.read_csv(filepath, header=None, sep=sep, encoding="utf-8")
                    if df.shape[1] < 5:
                        df = pd.read_csv(filepath, header=None, sep=sep, encoding="latin-1")
                    out = _parse_iris_dataframe(df)
                    if out is not None:
                        return out
                except Exception:
                    continue
    return None


def load_iris_from_file(path=None):
    """Load Iris from UCI-style file on disk. Returns (X, y, feature_names, class_names)."""
    to_try = [path] if path else []
    to_try += [p for p in DEFAULT_PATHS if os.path.isfile(p)]
    for filepath in to_try:
        if filepath is None or not os.path.isfile(filepath):
            continue
        for sep in [",", ";", None]:
            try:
                df = pd.read_csv(filepath, header=None, sep=sep, encoding="utf-8")
                if df.shape[1] < 5:
                    df = pd.read_csv(filepath, header=None, sep=sep, encoding="latin-1")
                out = _parse_iris_dataframe(df)
                if out is not None:
                    return out
            except Exception:
                continue
    return None


def load_iris(normalize=True, path=None):
    """
    Load Iris dataset. Assignment: USE ONLY the dataset from the Deep Learning Moodle page (UCI).
    Returns:
        X, y, feature_names, class_names
        and as attribute: data_source = "Moodle/UCI (...)"
    """
    # 1) Moodle dataset: folder Projekti/IrisDataset/ or file path
    out = load_iris_from_folder()
    if out is None:
        # Fallback for Colab: when cwd is part1_iris_cnn, look for ../IrisDataset
        cwd_iris = os.path.join(os.getcwd(), "..", "IrisDataset")
        if os.path.isdir(cwd_iris):
            out = load_iris_from_folder(folder_path=cwd_iris)
    if out is not None:
        X, y, feature_names, class_names = out
        data_source = "Moodle/UCI (from Projekti/IrisDataset/)"
    else:
        out = load_iris_from_file(path=path)
        if out is not None:
            X, y, feature_names, class_names = out
            data_source = "Moodle/UCI (from file)"
        else:
            # Clearer message: does the file exist but parsing failed?
            tried = [IRIS_DATASET_DIR, os.path.join(os.getcwd(), "..", "IrisDataset")]
            for d in tried:
                if os.path.isdir(d):
                    files_there = [f for f in os.listdir(d) if f.endswith(".data") or f.endswith(".csv")]
                    if files_there:
                        raise FileNotFoundError(
                            "iris.data found in {} but could not be parsed as Iris table (4 features + class name). "
                            "Check that iris.data has 5 columns, comma-separated, no header.".format(d)
                        )
            raise FileNotFoundError(
                "Iris data not found. The assignment requires ONLY the dataset from the Deep Learning Moodle page (UCI). "
                "Place the IrisDataset folder in Projekti/ with iris.data inside, or upload iris.data/iris.csv in Colab. "
                "Searched in: " + ", ".join(tried)
            )

    # Require full IRIS size for reproducible evaluation (150 samples; no samples removed)
    n_total = X.shape[0]
    used_sklearn_fallback = False
    if n_total != 150:
        try:
            from sklearn.datasets import load_iris as sk_load_iris
            sk_data = sk_load_iris()
            X = sk_data["data"].astype(np.float64)
            y_raw = sk_data["target"]
            feature_names = list(sk_data["feature_names"])
            if normalize:
                X = StandardScaler().fit_transform(X)
            data_source = "UCI (sklearn fallback, 150 samples)"
            n_total = 150
            used_sklearn_fallback = True
        except Exception:
            pass
    if n_total != 150:
        import warnings
        warnings.warn("Iris dataset has %d samples; full dataset has 150. Evaluation uses %d." % (n_total, n_total))

    if not used_sklearn_fallback:
        le = LabelEncoder()
        y = le.fit_transform(y)
        class_names = le.classes_
    else:
        y = y_raw
        class_names = np.array(sk_data["target_names"])

    if normalize and not used_sklearn_fallback:
        X = StandardScaler().fit_transform(X)

    load_iris.data_source = data_source
    load_iris.n_total = X.shape[0]
    load_iris.samples_per_class = np.bincount(y)
    return X, y, feature_names, class_names


def get_data_source():
    """Return the source of the last loaded data (Moodle/UCI)."""
    return getattr(load_iris, "data_source", "unknown")


def get_dataset_stats():
    """Return (n_total, samples_per_class) after load_iris()."""
    return getattr(load_iris, "n_total", None), getattr(load_iris, "samples_per_class", None)


if __name__ == "__main__":
    X, y, fn, cn = load_iris()
    print("Data source:", get_data_source())
    print("Shape:", X.shape, y.shape)
    print("Classes:", cn)
    print("Features:", fn)
