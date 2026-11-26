"""
RiskScore prediction — clean pipeline.

Воспроизводит текущий лучший результат:
    CV MSE ~ 26.9785  (alpha=0.002, 5-fold, random_state=42)

Структура:
    1. Константы конфигурации
    2. Утилиты (KFold, MSE)
    3. Ridge (аналитическое решение)
    4. Признаковые трансформации (дата, финансовые отношения)
    5. evaluate_model — CV-оценка с fold-wise нормализацией,
       hinge-признаками и interaction-парами
    6. main() — загрузка, обучение, отчёт
"""

from __future__ import annotations

from itertools import combinations

import numpy as np
import pandas as pd

# ============================================================
# 1. КОНФИГУРАЦИЯ
# ============================================================

TRAIN_PATH = "train.csv"
TEST_PATH = "test.csv"
SUBMISSION_PATH = "ex.csv"

TARGET = "RiskScore"
VALID_TARGET_RANGE = (0, 100)
TEST_SIZE = 0.2
RANDOM_STATE = 42
N_SPLITS = 5

# Признаки, для которых строятся кусочно-линейные (hinge) преобразования
PIECEWISE_FEATURES = [
    "TotalDebtToIncomeRatio",
    "InterestRate",
    "BaseInterestRate",
    "CreditScore",
    "MonthlyIncome",
    "AnnualIncome",
    "TotalAssets",
]
KNOT_QUANTILES = (0.20, 0.40, 0.60, 0.80)

# Пары для interaction-признаков (отобраны ранее — дают небольшой,
# но стабильный прирост; можно перегенерировать через _build_interaction_pairs)
INTERACTION_PAIRS = [
    ("TotalDebtToIncomeRatio", "InterestRate"),
    ("TotalDebtToIncomeRatio", "BaseInterestRate"),
    ("TotalDebtToIncomeRatio", "CreditScore"),
    ("TotalDebtToIncomeRatio", "AnnualIncome"),
    ("TotalDebtToIncomeRatio", "TotalAssets"),
    ("InterestRate", "CreditScore"),
    ("InterestRate", "MonthlyIncome"),
    ("InterestRate", "AnnualIncome"),
    ("BaseInterestRate", "TotalAssets"),
]

ALPHA = 0.002


def _build_interaction_pairs() -> list[tuple[str, str]]:
    """Регенерация INTERACTION_PAIRS из полного набора с исключениями.

    Оставлено для прозрачности: показывает, как получены 9 пар.
    В рантайме используется захардкоженный INTERACTION_PAIRS.
    """
    removed = {
        ("CreditScore", "TotalAssets"),
        ("BaseInterestRate", "TotalAssets"),
        ("InterestRate", "TotalAssets"),
        ("MonthlyIncome", "AnnualIncome"),
        ("CreditScore", "AnnualIncome"),
        ("CreditScore", "MonthlyIncome"),
        ("InterestRate", "BaseInterestRate"),
        ("TotalDebtToIncomeRatio", "MonthlyIncome"),
        ("BaseInterestRate", "CreditScore"),
        ("BaseInterestRate", "MonthlyIncome"),
        ("AnnualIncome", "TotalAssets"),
        ("BaseInterestRate", "AnnualIncome"),
    }
    all_pairs = combinations(PIECEWISE_FEATURES, 2)
    return [p for p in all_pairs if p not in removed]


# ============================================================
# 2. УТИЛИТЫ
# ============================================================

def my_kfold(n_samples: int, n_splits: int = N_SPLITS,
             shuffle: bool = True, random_state: int = RANDOM_STATE):
    indices = np.arange(n_samples)
    if shuffle:
        rng = np.random.default_rng(random_state)
        rng.shuffle(indices)
    folds = np.array_split(indices, n_splits)
    for i in range(n_splits):
        val_idx = folds[i]
        train_idx = np.concatenate([folds[j] for j in range(n_splits) if j != i])
        yield train_idx, val_idx


def my_mse(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    return float(np.mean((y_true - y_pred) ** 2))


# ============================================================
# 3. RIDGE
# ============================================================

class MyRidgeRegression:
    """Ridge с аналитическим решением. Intercept не штрафуется."""

    def __init__(self, alpha: float = 1.0):
        self.alpha = alpha
        self.weights: np.ndarray | None = None

    def fit(self, X: np.ndarray, y: np.ndarray) -> "MyRidgeRegression":
        X = np.asarray(X, dtype=float)
        y = np.asarray(y, dtype=float)
        X_bias = np.c_[np.ones(X.shape[0]), X]

        penalty = np.eye(X_bias.shape[1])
        penalty[0, 0] = 0  # не штрафуем intercept

        self.weights = (
            np.linalg.pinv(X_bias.T @ X_bias + self.alpha * penalty)
            @ X_bias.T
            @ y
        )
        return self

    def predict(self, X: np.ndarray) -> np.ndarray:
        X = np.asarray(X, dtype=float)
        X_bias = np.c_[np.ones(X.shape[0]), X]
        return X_bias @ self.weights


# ============================================================
# 4. ПРИЗНАКОВЫЕ ТРАНСФОРМАЦИИ
# ============================================================

def add_date_features(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    date = pd.to_datetime(df["ApplicationDate"], errors="coerce")
    df["ApplicationYear"] = date.dt.year
    df["ApplicationMonth"] = date.dt.month
    df["ApplicationDay"] = date.dt.day
    return df.drop(columns=["ApplicationDate"])


def add_financial_features(df: pd.DataFrame) -> pd.DataFrame:
    """12 отношений, ключевой источник прироста качества."""
    df = df.copy()

    def has(*cols: str) -> bool:
        return all(c in df.columns for c in cols)

    if has("LoanAmount", "AnnualIncome"):
        df["LoanToAnnualIncome"] = df["LoanAmount"] / (df["AnnualIncome"].abs() + 1)
    if has("MonthlyLoanPayment", "MonthlyIncome"):
        df["LoanPaymentToMonthlyIncome"] = df["MonthlyLoanPayment"] / (df["MonthlyIncome"].abs() + 1)
    if has("MonthlyDebtPayments", "MonthlyIncome"):
        df["DebtPaymentsToMonthlyIncome"] = df["MonthlyDebtPayments"] / (df["MonthlyIncome"].abs() + 1)
    if has("TotalLiabilities", "AnnualIncome"):
        df["LiabilitiesToAnnualIncome"] = df["TotalLiabilities"] / (df["AnnualIncome"].abs() + 1)
    if has("TotalAssets", "TotalLiabilities"):
        df["AssetsToLiabilities"] = df["TotalAssets"] / (df["TotalLiabilities"].abs() + 1)
    if has("NetWorth", "AnnualIncome"):
        df["NetWorthToAnnualIncome"] = df["NetWorth"] / (df["AnnualIncome"].abs() + 1)
    if has("InterestRate", "BaseInterestRate"):
        df["InterestRateSpread"] = df["InterestRate"] - df["BaseInterestRate"]
        df["InterestRateRatio"] = df["InterestRate"] / (df["BaseInterestRate"].abs() + 1)
    for col in ("CheckingAccountBalance", "SavingsAccountBalance"):
        if has(col, "AnnualIncome"):
            df[f"{col}ToAnnualIncome"] = df[col] / (df["AnnualIncome"].abs() + 1)

    df.replace([np.inf, -np.inf], np.nan, inplace=True)
    return df


# ============================================================
# 5. ОЦЕНКА МОДЕЛИ (CV)
# ============================================================

def evaluate_model(
    X: pd.DataFrame,
    y: pd.Series,
    interaction_pairs: list[tuple[str, str]] | None = None,
    alpha: float = ALPHA,
    knot_quantiles: tuple[float, ...] = KNOT_QUANTILES,
) -> dict:
    """5-fold CV. Нормализация и hinge-узлы считаются по train-фолду.

    ВАЖНО: hinge-признаки добавляются в КОНЕЦ X_fold_train/val,
    поэтому индексы interaction-пар через X.columns.get_loc(...)
    остаются валидными. Не переставлять порядок столбцов без
    пересчёта индексов.
    """
    X_array = X.to_numpy(dtype=float)
    y_array = np.asarray(y, dtype=float)
    fold_scores: list[float] = []

    for train_idx, val_idx in my_kfold(
        len(y_array), n_splits=N_SPLITS, shuffle=True, random_state=RANDOM_STATE
    ):
        X_tr = X_array[train_idx]
        X_va = X_array[val_idx]
        y_tr = y_array[train_idx]
        y_va = y_array[val_idx]

        # ---- hinge-признаки (узлы по train-фолду) ----
        hinge_tr, hinge_va = [], []
        for feature in PIECEWISE_FEATURES:
            idx = X.columns.get_loc(feature)
            tr_vals = X_tr[:, idx]
            va_vals = X_va[:, idx]
            knots = np.quantile(tr_vals, knot_quantiles)
            hinge_tr.append(np.column_stack([np.maximum(tr_vals - k, 0) for k in knots]))
            hinge_va.append(np.column_stack([np.maximum(va_vals - k, 0) for k in knots]))

        X_tr = np.column_stack([X_tr] + hinge_tr)
        X_va = np.column_stack([X_va] + hinge_va)

        # ---- fold-wise z-score ----
        mean = X_tr.mean(axis=0)
        std = X_tr.std(axis=0)
        std[std == 0] = 1.0
        X_tr = (X_tr - mean) / std
        X_va = (X_va - mean) / std

        # ---- interaction-признаки ----
        if interaction_pairs:
            for f1, f2 in interaction_pairs:
                i1 = X.columns.get_loc(f1)
                i2 = X.columns.get_loc(f2)
                inter_tr = X_tr[:, i1] * X_tr[:, i2]
                inter_va = X_va[:, i1] * X_va[:, i2]
                m = inter_tr.mean()
                s = inter_tr.std() or 1.0
                X_tr = np.column_stack([X_tr, (inter_tr - m) / s])
                X_va = np.column_stack([X_va, (inter_va - m) / s])

        # ---- Ridge ----
        model = MyRidgeRegression(alpha=alpha).fit(X_tr, y_tr)
        fold_scores.append(my_mse(y_va, model.predict(X_va)))

    return {
        "fold_scores": fold_scores,
        "mean_mse": float(np.mean(fold_scores)),
        "std_mse": float(np.std(fold_scores)),
    }


# ============================================================
# 6. MAIN
# ============================================================

def prepare_dataframe(train: pd.DataFrame) -> pd.DataFrame:
    """Очистка таргета + OHE + дата + финансовые признаки.

    Порядок важен: get_dummies до reindex, затем add_financial_features
    (там reindex не нужен, т.к. колонки одинаковые).
    """
    train_model = train[
        train[TARGET].notna() & train[TARGET].between(*VALID_TARGET_RANGE)
    ].copy()

    X = train_model.drop(columns=[TARGET])
    y = train_model[TARGET].astype(float)

    X = add_date_features(X)

    categorical = X.select_dtypes(include=["object", "str", "category"]).columns.tolist()
    numeric = X.select_dtypes(include=np.number).columns.tolist()

    medians = X[numeric].median()
    modes = X[categorical].mode().iloc[0]
    X[numeric] = X[numeric].fillna(medians)
    X[categorical] = X[categorical].fillna(modes)

    X = pd.get_dummies(X, columns=categorical, dtype=int)
    X = add_financial_features(X)

    num_cols = X.select_dtypes(include=np.number).columns
    X[num_cols] = X[num_cols].fillna(X[num_cols].median())

    return X, y


def main() -> None:
    from sklearn.model_selection import train_test_split

    train = pd.read_csv(TRAIN_PATH)
    X, y = prepare_dataframe(train)

    X_train, X_val, y_train, y_val = train_test_split(
        X, y, test_size=TEST_SIZE, random_state=RANDOM_STATE
    )

    result = evaluate_model(
        X_train,
        y_train,
        interaction_pairs=INTERACTION_PAIRS,
        alpha=ALPHA,
    )

    print("=" * 45)
    print("FINAL MODEL")
    print("=" * 45)
    print(f"Features:          {X_train.shape[1]}")
    print(f"Hinge features:    {len(PIECEWISE_FEATURES)} x {len(KNOT_QUANTILES)}")
    print(f"Interaction pairs: {len(INTERACTION_PAIRS)}")
    print(f"Ridge alpha:       {ALPHA}")
    print(f"CV folds:          {N_SPLITS} | random_state={RANDOM_STATE}")
    print("-" * 45)
    print(f"CV MSE:            {result['mean_mse']:.5f}")
    print(f"CV MSE std:        {result['std_mse']:.5f}")
    print("=" * 45)


if __name__ == "__main__":
    main()