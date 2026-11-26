import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns


from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score
from pathlib import Path
from sklearn.preprocessing import PowerTransformer

BASE_DIR = Path(__file__).resolve().parent
TRAIN_PATH = BASE_DIR / "train.csv"
TEST_PATH = BASE_DIR / "test.csv"
SUBMISSION_PATH = BASE_DIR / "ex.csv"
train = pd.read_csv(TRAIN_PATH)
test = pd.read_csv(TEST_PATH)
sample_submission = pd.read_csv(SUBMISSION_PATH)

train_model = train[
    train["RiskScore"].notna()
    & train["RiskScore"].between(0, 100)
].copy()

X = train_model.drop(columns=["RiskScore"])
y = train_model["RiskScore"].astype(float)

X_train, X_val, y_train, y_val = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# print("X_train:", X_train.shape)
# print("X_val:", X_val.shape)
# корреляция RiskScore с компонентами даты

def add_date_features(df):
    df = df.copy()
    date = pd.to_datetime(df["ApplicationDate"], errors="coerce")
    df["ApplicationYear"] = date.dt.year
    df["ApplicationMonth"] = date.dt.month
    df["ApplicationDay"] = date.dt.day
    return df.drop(columns=["ApplicationDate"])

X_train = add_date_features(X_train)
X_val = add_date_features(X_val)

categorical_features = X_train.select_dtypes(
    include=["object", "str", "category"]
).columns.tolist()

numeric_features = X_train.select_dtypes(
    include=np.number
).columns.tolist()

# print("Числовых признаков:", len(numeric_features))
# print("Категориальные признаки:", categorical_features)


numeric_medians = X_train[numeric_features].median()
categorical_modes = X_train[categorical_features].mode().iloc[0]

X_train[numeric_features] = X_train[numeric_features].fillna(numeric_medians)
X_val[numeric_features] = X_val[numeric_features].fillna(numeric_medians)

X_train[categorical_features] = X_train[categorical_features].fillna(categorical_modes)
X_val[categorical_features] = X_val[categorical_features].fillna(categorical_modes)

# print("Пропуски в X_train:", X_train.isna().sum().sum())
# print("Пропуски в X_val:", X_val.isna().sum().sum())


X_train = pd.get_dummies(X_train, columns=categorical_features, dtype=int)
X_val = pd.get_dummies(X_val, columns=categorical_features, dtype=int)

X_val = X_val.reindex(columns=X_train.columns, fill_value=0)

# print("Размер X_train:", X_train.shape)
# print("Размер X_val:", X_val.shape)


for frame in [X_train, X_val]:

    frame["Log_MonthlyIncome"] = np.log1p(
        frame["MonthlyIncome"].clip(lower=0)
    )
    frame["Log_MonthlyIncome_sq"] = frame["Log_MonthlyIncome"] ** 2

    frame["CreditScore_sq"] = frame["CreditScore"] ** 2

    frame["Log_TotalAssets"] = np.log1p(
        frame["TotalAssets"].clip(lower=0)
    )

    frame["BaseInterestRate_sq"] = (
        frame["BaseInterestRate"] ** 2
    )

    frame["Log_TotalDebtToIncomeRatio"] = np.log1p(
        frame["TotalDebtToIncomeRatio"].clip(lower=0)
    )

    frame["Log_AnnualIncome"] = np.log1p(
        frame["AnnualIncome"].clip(lower=0)
    )

    frame["InterestRate_sq"] = (
        frame["InterestRate"] ** 2
    )

    frame["TotalDebtToIncomeRatio_sq"] = (
        frame["TotalDebtToIncomeRatio"] ** 2
    )
    frame["MonthlyIncome_sq"] = frame["MonthlyIncome"] ** 2
    frame["Log_CreditScore"] = np.log1p(frame["CreditScore"].clip(lower=0))
    frame["Log_CreditScore_sq"] = frame["Log_CreditScore"] ** 2
    frame["Log_InterestRate"] = np.log1p(frame["InterestRate"].clip(lower=0))
    frame["Log_InterestRate_sq"] = frame["Log_InterestRate"] ** 2
    frame["TotalAssets_sq"] = frame["TotalAssets"] ** 2
    frame["BaseInterestRate_cube"] = frame["BaseInterestRate"] ** 3

# print("Количество признаков:", X_train.shape[1])
# print("Train:", X_train.shape)
# print("Validation:", X_val.shape)

def add_financial_features(df):
    df = df.copy()

    def has_cols(*cols):
        return all(col in df.columns for col in cols)

    created = []

    if has_cols("LoanAmount", "AnnualIncome"):
        df["LoanToAnnualIncome"] = df["LoanAmount"] / (df["AnnualIncome"].abs() + 1)
        created.append("LoanToAnnualIncome")

    if has_cols("MonthlyLoanPayment", "MonthlyIncome"):
        df["LoanPaymentToMonthlyIncome"] = df["MonthlyLoanPayment"] / (df["MonthlyIncome"].abs() + 1)
        created.append("LoanPaymentToMonthlyIncome")

    if has_cols("MonthlyDebtPayments", "MonthlyIncome"):
        df["DebtPaymentsToMonthlyIncome"] = df["MonthlyDebtPayments"] / (df["MonthlyIncome"].abs() + 1)
        created.append("DebtPaymentsToMonthlyIncome")


    if has_cols("NetWorth", "AnnualIncome"):
        df["NetWorthToAnnualIncome"] = df["NetWorth"] / (df["AnnualIncome"].abs() + 1)
        created.append("NetWorthToAnnualIncome")


    for col in ["CheckingAccountBalance", "SavingsAccountBalance"]:
        if has_cols(col, "AnnualIncome"):
            new_col = f"{col}ToAnnualIncome"
            df[new_col] = df[col] / (df["AnnualIncome"].abs() + 1)
            created.append(new_col)

    df.replace([np.inf, -np.inf], np.nan, inplace=True)
    return df, created

MAIN_THRESHOLDS = {
    "CreditScore": [600, 650, 700, 750],
    "DebtToIncomeRatio": [0.2, 0.3, 0.4, 0.5],
    "CreditCardUtilizationRate": [0.2, 0.4, 0.6],
    "LengthOfCreditHistory": [3, 7, 10],
    "AnnualIncome": [30_000, 50_000, 80_000, 120_000],
    "NetWorth": [50_000, 100_000, 250_000, 500_000],
}

EXTRA_THRESHOLDS = {
    "CreditScore": [500, 550, 800, 850],
    "MonthlyIncome": np.array([15, 20, 40, 75, 100, 150, 200, 300]) * 1000 / 12,
    "DebtToIncomeRatio": [0.35, 0.6],
    "TotalDebtToIncomeRatio": [0.1, 0.2, 0.3, 0.4, 0.5, 1, 2],
    "NetWorth": [10_000, 25_000, 200_000, 1_000_000],
    "Age": [25, 30, 35, 40, 45, 50, 55, 60, 65],
    "CreditCardUtilizationRate": [0.1, 0.3, 0.5, 0.7, 0.8, 0.9],
    "LengthOfCreditHistory": [5, 15, 20, 25],
}

def threshold_features(frame, grids):
    return pd.DataFrame(
        {
            f"{name}>={threshold}": frame[name].ge(threshold).astype(float)
            for name, thresholds in grids.items()
            for threshold in thresholds
        },
        index=frame.index,
    )

def add_threshold_features(df):
    """Add step features from MAIN_THRESHOLDS and EXTRA_THRESHOLDS."""
    df = df.copy()
    steps_main = threshold_features(df, MAIN_THRESHOLDS)
    steps_extra = threshold_features(df, EXTRA_THRESHOLDS)
    steps_extra = steps_extra.loc[
        :, ~steps_extra.columns.isin(steps_main.columns)
    ]
    return pd.concat([df, steps_main, steps_extra], axis=1)

X_train, new_features = add_financial_features(X_train)
X_val, _ = add_financial_features(X_val)

X_val = X_val.reindex(columns=X_train.columns, fill_value=0)
X_train = add_threshold_features(X_train)
X_val = add_threshold_features(X_val)
num_cols = X_train.select_dtypes(include=np.number).columns
med = X_train[num_cols].median()
X_train[num_cols] = X_train[num_cols].fillna(med)
X_val[num_cols]   = X_val[num_cols].fillna(med)

def my_kfold(n_samples, n_splits=5, shuffle=True, random_state=42):
    indices = np.arange(n_samples)

    if shuffle:
        rng = np.random.default_rng(random_state)
        rng.shuffle(indices)

    folds = np.array_split(indices, n_splits)

    for i in range(n_splits):
        val_indices = folds[i]
        train_indices = np.concatenate(
            [folds[j] for j in range(n_splits) if j != i]
        )

        yield train_indices, val_indices

def my_mse(y_true, y_pred):
    return np.mean((y_true - y_pred) ** 2)

class MyRidgeRegression:
    def __init__(self, alpha=1.0):
        self.alpha = alpha
        self.weights = None

    def fit(self, X, y):
        X = np.asarray(X, dtype=float)
        y = np.asarray(y, dtype=float)

        X_bias = np.c_[np.ones(X.shape[0]), X]

        penalty = np.eye(X_bias.shape[1])

        penalty[0, 0] = 0

        self.weights = np.linalg.pinv(
            X_bias.T @ X_bias + self.alpha * penalty
        ) @ X_bias.T @ y

        return self

    def predict(self, X):
        X = np.asarray(X, dtype=float)

        X_bias = np.c_[np.ones(X.shape[0]), X]

        return X_bias @ self.weights


def add_piecewise_features(X, knots=None):
    X = X.copy()

    piecewise_columns = [
        "TotalDebtToIncomeRatio",
        "InterestRate",
        "BaseInterestRate",
        "CreditScore",
        "MonthlyIncome",
        "AnnualIncome",
        "TotalAssets"
    ]

    if knots is None:
        knots = {}

        for column in piecewise_columns:
            knots[column] = np.quantile(
                X[column],
                [0.2, 0.4, 0.6, 0.8]
            )

    for column in piecewise_columns:
        for i, knot in enumerate(knots[column]):
            X[f"{column}_hinge_{i+1}"] = np.maximum(
                X[column] - knot, 0
            )

    return X, knots

# X_train_final, piecewise_knots = add_piecewise_features(X_train)

# X_val_final, _ = add_piecewise_features(
#     X_val,
#     knots=piecewise_knots
# )

# print("Исходное количество признаков:", X_train.shape[1])
# print("Количество признаков после преобразования:", X_train_final.shape[1])
# print("Добавлено кусочно-линейных признаков:", 
#       X_train_final.shape[1] - X_train.shape[1])

from itertools import combinations

BASE_PIECEWISE_FEATURES = [
    "TotalDebtToIncomeRatio",
       "InterestRate",
       "BaseInterestRate",
        "CreditScore",
        "MonthlyIncome",
        "AnnualIncome",
        "TotalAssets"
]
BASE_ALPHA = 0.001
BASE_RANDOM_STATE = 42
BASE_N_SPLITS = 5
# BASELINE_CV_MSE = 26.97515

FINAL_N_KNOTS = 4
FINAL_KNOT_QUANTILES = [0.20, 0.40, 0.60, 0.80]
FINAL_ALPHA = 0.001
FINAL_N_SPLITS = 5
FINAL_RANDOM_STATE = 42

interaction_features = [
    "TotalDebtToIncomeRatio",
    "InterestRate",
    "BaseInterestRate",
    "CreditScore",
    "MonthlyIncome",
    "AnnualIncome",
    "TotalAssets"
]
removed_pairs = [
    ("CreditScore", "TotalAssets"),
    ("BaseInterestRate", "TotalAssets"),
    ("InterestRate", "TotalAssets"),
    ("MonthlyIncome", "AnnualIncome"),
    ("CreditScore", "AnnualIncome"),
    ("CreditScore", "MonthlyIncome"),
    ("InterestRate", "BaseInterestRate")
]
all_pairs = list(combinations(interaction_features, 2))
best_interaction_pairs = [
    pair for pair in all_pairs
    if pair not in removed_pairs
]

pairs_to_remove_5 = [
    ("TotalDebtToIncomeRatio", "MonthlyIncome"),
    ("BaseInterestRate", "CreditScore"),
    ("BaseInterestRate", "MonthlyIncome"),
    ("AnnualIncome", "TotalAssets"),
    ("BaseInterestRate", "AnnualIncome")
]
pairs_9 = [
    pair for pair in best_interaction_pairs
    if pair not in pairs_to_remove_5
]

# Используем ранее отобранные 9 взаимодействий
FINAL_INTERACTION_PAIRS = pairs_9 
def evaluate_model(
    X,
    y,
    piecewise_features=BASE_PIECEWISE_FEATURES,
    interaction_pairs=None,
    alpha=BASE_ALPHA,
    categorical_data=None,
    target_encode_features=None,
    target_encode_alpha=10,
    knot_quantiles=(0.2, 0.4, 0.6, 0.8)
):
    """Evaluate the ridge pipeline with two soft-switched Ridge branches.
    Branch membership uses residuals from a base Ridge model (A3).
    The p model is iteratively refined on border cases (B4).
    Validation features are clipped to each training fold's feature ranges.
    """
    X_array = X.to_numpy(dtype=float)
    y_array = np.asarray(y, dtype=float)

    fold_scores = []

    if categorical_data is not None and target_encode_features is not None:
        categorical_array = (
            categorical_data[target_encode_features]
            .fillna("__MISSING__")
            .astype(str)
            .to_numpy()
        )
    else:
        categorical_array = None

    def fit_target_encoder(categories, targets):
        mappings = []

        global_mean = np.mean(targets)

        for j in range(categories.shape[1]):
            temp = pd.DataFrame({
                "category": categories[:, j],
                "target": targets
            })

            stats = temp.groupby("category")["target"].agg(
                ["mean", "count"]
            )

            smoothed = (
                stats["count"] * stats["mean"]
                + target_encode_alpha * global_mean
            ) / (
                stats["count"] + target_encode_alpha
            )

            mappings.append(smoothed.to_dict())

        return mappings, global_mean

    def apply_target_encoder(categories, mappings, global_mean):
        encoded = []

        for j, mapping in enumerate(mappings):
            values = pd.Series(categories[:, j]).map(mapping)
            values = values.fillna(global_mean)
            encoded.append(values.to_numpy(dtype=float))

        return np.column_stack(encoded)

    for fold_number, (train_idx, val_idx) in enumerate(
        my_kfold(
            len(y_array),
            n_splits=BASE_N_SPLITS,
            shuffle=True,
            random_state=BASE_RANDOM_STATE
        )
    ):

        X_fold_train = X_array[train_idx]
        X_fold_val = X_array[val_idx]

        y_fold_train = y_array[train_idx]
        y_fold_val = y_array[val_idx]

        if categorical_array is not None:

            cat_train = categorical_array[train_idx]
            cat_val = categorical_array[val_idx]

            encoded_train = np.zeros(
                (len(train_idx), cat_train.shape[1])
            )

            inner_splits = min(5, len(train_idx))

            for inner_train_idx, inner_val_idx in my_kfold(
                len(train_idx),
                n_splits=inner_splits,
                shuffle=True,
                random_state=BASE_RANDOM_STATE + fold_number + 1
            ):

                mappings, global_mean = fit_target_encoder(
                    cat_train[inner_train_idx],
                    y_fold_train[inner_train_idx]
                )

                encoded_train[inner_val_idx] = apply_target_encoder(
                    cat_train[inner_val_idx],
                    mappings,
                    global_mean
                )

            mappings, global_mean = fit_target_encoder(
                cat_train,
                y_fold_train
            )

            encoded_val = apply_target_encoder(
                cat_val,
                mappings,
                global_mean
            )

            X_fold_train = np.column_stack([
                X_fold_train,
                encoded_train
            ])

            X_fold_val = np.column_stack([
                X_fold_val,
                encoded_val
            ])

        train_hinges = []
        val_hinges = []

        for feature in piecewise_features:

            feature_idx = X.columns.get_loc(feature)

            train_values = X_fold_train[:, feature_idx]
            val_values = X_fold_val[:, feature_idx]

            knots = np.quantile(
                train_values,
                knot_quantiles
            )

            train_hinges.append(
                np.column_stack([
                    np.maximum(train_values - knot, 0)
                    for knot in knots
                ])
            )

            val_hinges.append(
                np.column_stack([
                    np.maximum(val_values - knot, 0)
                    for knot in knots
                ])
            )

        X_fold_train = np.column_stack(
            [X_fold_train] + train_hinges
        )

        X_fold_val = np.column_stack(
            [X_fold_val] + val_hinges
        )

# --- H6: Yeo-Johnson ---
        YJ_COLS = ["AnnualIncome", "MonthlyIncome", "TotalAssets",
                "TotalLiabilities", "NetWorth", "LoanAmount"]

        pt = PowerTransformer(method="yeo-johnson", standardize=False)
        # fit ТОЛЬКО на train-фолде
        train_vals = X_fold_train[:, [X.columns.get_loc(c) for c in YJ_COLS]]
        val_vals   = X_fold_val[:,   [X.columns.get_loc(c) for c in YJ_COLS]]

        pt.fit(train_vals)
        train_t = pt.transform(train_vals)
        val_t   = pt.transform(val_vals)

        # добавляем в конец (не заменяем исходные — Ridge сам разберётся)
        X_fold_train = np.column_stack([X_fold_train, train_t])
        X_fold_val   = np.column_stack([X_fold_val,   val_t])

        mean = X_fold_train.mean(axis=0)
        std = X_fold_train.std(axis=0)

        std[std == 0] = 1

        X_fold_train = (X_fold_train - mean) / std
        X_fold_val = (X_fold_val - mean) / std
        # Добавляем взаимодействия
        if interaction_pairs is not None:

            for feature_1, feature_2 in interaction_pairs:

                idx_1 = X.columns.get_loc(feature_1)
                idx_2 = X.columns.get_loc(feature_2)

                interaction_train = (
                    X_fold_train[:, idx_1]
                    * X_fold_train[:, idx_2]
                )

                interaction_val = (
                    X_fold_val[:, idx_1]
                    * X_fold_val[:, idx_2]
                )

                interaction_mean = interaction_train.mean()
                interaction_std = interaction_train.std()

                if interaction_std == 0:
                    interaction_std = 1

                interaction_train = (
                    interaction_train - interaction_mean
                ) / interaction_std

                interaction_val = (
                    interaction_val - interaction_mean
                ) / interaction_std

                X_fold_train = np.column_stack([
                    X_fold_train,
                    interaction_train
                ])

                X_fold_val = np.column_stack([
                    X_fold_val,
                    interaction_val
                ])

        # --- clip extra-признаков по train-диапазону ---
        # защита от выбросов на val-фолде
        train_min = X_fold_train.min(axis=0)
        train_max = X_fold_train.max(axis=0)
        X_fold_val = np.clip(X_fold_val, train_min, train_max)

        # --- 4a. Разметка веток по остаткам базовой Ridge (A3) ---
        base_model = MyRidgeRegression(alpha=alpha).fit(
            X_fold_train,
            y_fold_train
        )
        residuals = y_fold_train - base_model.predict(X_fold_train)
        upper = residuals > np.median(residuals)

        # защита от вырожденной разметки
        if upper.sum() == 0 or upper.sum() == len(upper):
            upper = residuals > 0.0

        # --- 4b. Вес p: Ridge + итеративное уточнение на пограничных ---
        p_model = MyRidgeRegression(alpha=alpha).fit(
            X_fold_train,
            upper.astype(float)
        )
        for _ in range(5):
            p_tr_raw = p_model.predict(X_fold_train)
            border = (p_tr_raw > 0.0) & (p_tr_raw < 1.0)
            if border.sum() < 100:
                break
            p_model = MyRidgeRegression(alpha=alpha).fit(
                X_fold_train[border],
                upper[border].astype(float)
            )
        p_va = np.clip(p_model.predict(X_fold_val), 0.0, 1.0)

        # --- 4c. Переобучить f_low / f_high на финальной разметке ---
        low_model = MyRidgeRegression(alpha=alpha).fit(
            X_fold_train[~upper],
            y_fold_train[~upper]
        )
        high_model = MyRidgeRegression(alpha=alpha).fit(
            X_fold_train[upper],
            y_fold_train[upper]
        )

        # --- 4d. Смешанный прогноз ---
        pred_va = (
            (1 - p_va) * low_model.predict(X_fold_val)
            + p_va * high_model.predict(X_fold_val)
        )
        fold_scores.append(my_mse(y_fold_val, pred_va))

    return {
        "fold_scores": fold_scores,
        "mean_mse": np.mean(fold_scores),
        "std_mse": np.std(fold_scores)
    }

# BEST_CV_MSE = 26.9751465121
# BEST_CV_STD = 1.6169927444

# BEST_ALPHA = 0.00225

# BEST_N_KNOTS = 4
# BEST_KNOT_QUANTILES = [0.20, 0.40, 0.60, 0.80]

# BEST_INTERACTION_PAIRS = pairs_9

# BEST_N_SPLITS = 5
# BEST_RANDOM_STATE = 42

# BEST_INTERACTION_FEATURES = [
#     "TotalDebtToIncomeRatio",
#     "InterestRate",
#     "BaseInterestRate",
#     "CreditScore",
#     "MonthlyIncome",
#     "AnnualIncome",
#     "TotalAssets"
# ]


final_fold_results = evaluate_model(
    X_train,
    y_train,
    interaction_pairs=FINAL_INTERACTION_PAIRS,
    alpha=FINAL_ALPHA,
    knot_quantiles=FINAL_KNOT_QUANTILES
)

final_mean_mse = final_fold_results["mean_mse"]
final_std_mse = final_fold_results["std_mse"]

print("-" * 45)
print(f"CV MSE: {final_mean_mse:.5f}")
previous = 25.55773
print(f"Previous MSE:{previous}")
print(f"Diference {previous - final_mean_mse}")
print("=" * 45)