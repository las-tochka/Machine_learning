import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns


from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score
from pathlib import Path
from sklearn.preprocessing import PowerTransformer
from sklearn.linear_model import LinearRegression
from sklearn.preprocessing import StandardScaler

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

# ===== ШАГ 1: общие константы и threshold_features =====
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


MAIN_THRESHOLD_FEATURE_NAMES = [
    f"{name}>={threshold}"
    for name, thresholds in MAIN_THRESHOLDS.items()
    for threshold in thresholds
]

EDUCATION_ORDER = {
    "High School": 0,
    "Associate": 1,
    "Bachelor": 2,
    "Master": 3,
    "Doctorate": 4,
}
CATEGORIES = [
    "MaritalStatus",
    "HomeOwnershipStatus",
    "LoanPurpose",
    "EmploymentStatus",
]


def threshold_features(frame, grids):
    return {
        f"{name}>={threshold}": frame[name].ge(threshold).astype(float)
        for name, thresholds in grids.items()
        for threshold in thresholds
    }


# ===== ШАГ 1: main_features =====
def main_features(frame):
    features = threshold_features(frame, MAIN_THRESHOLDS)
    features["Bankruptcy"] = frame.BankruptcyHistory.astype(float)
    features["PreviousDefaults"] = frame.PreviousLoanDefaults.astype(float)
    features["NotEmployed"] = frame.EmploymentStatus.ne("Employed").astype(float)
    return pd.DataFrame(features, index=frame.index)


# ===== ШАГ 1: extra_features (financial_ratios + sign-log) =====
def financial_ratios(x):
    income = x.AnnualIncome.replace(0, np.nan)
    monthly = x.MonthlyIncome.replace(0, np.nan)
    return pd.DataFrame({
        "IncomePerDependent": x.AnnualIncome / (x.NumberOfDependents + 1).replace(0, np.nan),
        "DebtBurden": x.MonthlyDebtPayments / monthly,
        "MonthlyIncomePerDebt": x.MonthlyIncome / (x.MonthlyDebtPayments + 1).replace(0, np.nan),
        "LoanToAnnualIncome": x.LoanAmount / income,
        "LoanPaymentToIncome": x.MonthlyLoanPayment / monthly,
        "AssetsToIncome": x.TotalAssets / income,
        "LiabilitiesToAssets": x.TotalLiabilities / x.TotalAssets.replace(0, np.nan),
        "NetWorthToIncome": x.NetWorth / income,
        "SavingsToIncome": x.SavingsAccountBalance / income,
        "CheckingToIncome": x.CheckingAccountBalance / income,
        "SavingsToDebt": x.SavingsAccountBalance / (12 * x.MonthlyDebtPayments).replace(0, np.nan),
        "LiquidAssetsToDebt": (x.SavingsAccountBalance + x.CheckingAccountBalance)
        / x.TotalLiabilities.replace(0, np.nan),
        "CreditHistoryPerAge": x.LengthOfCreditHistory / x.Age.replace(0, np.nan),
        "ExperiencePerAge": x.Experience / x.Age.replace(0, np.nan),
        "JobTenurePerExperience": x.JobTenure / x.Experience.replace(0, np.nan),
        "CreditLinesPerHistory": x.NumberOfOpenCreditLines / x.LengthOfCreditHistory.replace(0, np.nan),
        "InquiriesPerCreditLine": x.NumberOfCreditInquiries / (x.NumberOfOpenCreditLines + 1).replace(0, np.nan),
        "InterestRateRelative": x.InterestRate / x.BaseInterestRate.replace(0, np.nan),
        "CreditScorePerInquiry": x.CreditScore / (x.NumberOfCreditInquiries + 1).replace(0, np.nan),
    })


def extra_features(frame):
    steps = pd.DataFrame(
        threshold_features(frame, EXTRA_THRESHOLDS),
        index=frame.index,
    )
    ratios = financial_ratios(frame)
    signed_log = np.sign(ratios) * np.log1p(ratios.abs())
    return pd.concat([steps, signed_log], axis=1).replace(
        [np.inf, -np.inf],
        np.nan,
    ).fillna(0)


def branch_weight_features(frame):
    numeric = frame.select_dtypes(include=np.number).drop(
        columns=["ID", "AnnualIncome", "BaseInterestRate"],
        errors="ignore",
    ).astype(float)
    numeric["AgeSquared"] = frame.Age.astype(float) ** 2
    numeric["ApplicationMonth"] = pd.to_datetime(
        frame.ApplicationDate
    ).dt.month
    numeric["EducationOrder"] = frame.EducationLevel.map(EDUCATION_ORDER)
    categories = pd.get_dummies(
        frame[CATEGORIES],
        drop_first=True,
        dtype=float,
    )
    return pd.concat([numeric, categories], axis=1)


# ===== ШАГ 1: построение main/extra для train и test =====
train_model_features = train_model.drop(columns=["RiskScore"]).copy()
test_features = test.copy()

categorical_features = train_model_features.select_dtypes(
    include=["object", "str", "category"]
).columns.tolist()
numeric_features = train_model_features.select_dtypes(
    include=np.number
).columns.tolist()

numeric_medians = train_model_features[numeric_features].median()
categorical_modes = train_model_features[categorical_features].mode().iloc[0]

train_model_features[numeric_features] = train_model_features[
    numeric_features
].fillna(numeric_medians)
test_features[numeric_features] = test_features[numeric_features].fillna(
    numeric_medians
)
train_model_features[categorical_features] = train_model_features[
    categorical_features
].fillna(categorical_modes)
test_features[categorical_features] = test_features[categorical_features].fillna(
    categorical_modes
)

main_train = main_features(train_model_features)
extra_train = extra_features(train_model_features)
main_test = main_features(test_features)
extra_test = extra_features(test_features)
branch_weight_df = branch_weight_features(train_model_features)

# ===== Backward compatibility: restore the original X_train/X_val pipeline =====
def add_date_features(df):
    df = df.copy()
    date = pd.to_datetime(df["ApplicationDate"], errors="coerce")
    df["ApplicationYear"] = date.dt.year
    df["ApplicationMonth"] = date.dt.month
    df["ApplicationDay"] = date.dt.day
    return df.drop(columns=["ApplicationDate"])


X_train = add_date_features(X_train)
X_val = add_date_features(X_val)

legacy_categorical = X_train.select_dtypes(
    include=["object", "str", "category"]
).columns.tolist()
legacy_numeric = X_train.select_dtypes(include=np.number).columns.tolist()

legacy_numeric_medians = X_train[legacy_numeric].median()
legacy_categorical_modes = X_train[legacy_categorical].mode().iloc[0]

X_train[legacy_numeric] = X_train[legacy_numeric].fillna(
    legacy_numeric_medians
)
X_val[legacy_numeric] = X_val[legacy_numeric].fillna(
    legacy_numeric_medians
)
X_train[legacy_categorical] = X_train[legacy_categorical].fillna(
    legacy_categorical_modes
)
X_val[legacy_categorical] = X_val[legacy_categorical].fillna(
    legacy_categorical_modes
)

X_train = pd.get_dummies(
    X_train,
    columns=legacy_categorical,
    dtype=int,
)
X_val = pd.get_dummies(
    X_val,
    columns=legacy_categorical,
    dtype=int,
)
X_val = X_val.reindex(columns=X_train.columns, fill_value=0)

for frame in (X_train, X_val):
    frame["Log_MonthlyIncome"] = np.log1p(
        frame["MonthlyIncome"].clip(lower=0)
    )
    frame["Log_MonthlyIncome_sq"] = frame["Log_MonthlyIncome"] ** 2
    frame["CreditScore_sq"] = frame["CreditScore"] ** 2
    frame["Log_TotalAssets"] = np.log1p(
        frame["TotalAssets"].clip(lower=0)
    )
    frame["BaseInterestRate_sq"] = frame["BaseInterestRate"] ** 2
    frame["Log_TotalDebtToIncomeRatio"] = np.log1p(
        frame["TotalDebtToIncomeRatio"].clip(lower=0)
    )
    frame["Log_AnnualIncome"] = np.log1p(
        frame["AnnualIncome"].clip(lower=0)
    )
    frame["InterestRate_sq"] = frame["InterestRate"] ** 2
    frame["TotalDebtToIncomeRatio_sq"] = (
        frame["TotalDebtToIncomeRatio"] ** 2
    )
    frame["MonthlyIncome_sq"] = frame["MonthlyIncome"] ** 2
    frame["Log_CreditScore"] = np.log1p(
        frame["CreditScore"].clip(lower=0)
    )
    frame["Log_CreditScore_sq"] = frame["Log_CreditScore"] ** 2
    frame["Log_InterestRate"] = np.log1p(
        frame["InterestRate"].clip(lower=0)
    )
    frame["Log_InterestRate_sq"] = frame["Log_InterestRate"] ** 2
    frame["TotalAssets_sq"] = frame["TotalAssets"] ** 2
    frame["BaseInterestRate_cube"] = frame["BaseInterestRate"] ** 3


def add_financial_features(df):
    df = df.copy()

    def has_cols(*cols):
        return all(col in df.columns for col in cols)

    created = []
    if has_cols("LoanAmount", "AnnualIncome"):
        df["LoanToAnnualIncome"] = (
            df["LoanAmount"] / (df["AnnualIncome"].abs() + 1)
        )
        created.append("LoanToAnnualIncome")

    if has_cols("MonthlyLoanPayment", "MonthlyIncome"):
        df["LoanPaymentToMonthlyIncome"] = (
            df["MonthlyLoanPayment"] / (df["MonthlyIncome"].abs() + 1)
        )
        created.append("LoanPaymentToMonthlyIncome")

    if has_cols("MonthlyDebtPayments", "MonthlyIncome"):
        df["DebtPaymentsToMonthlyIncome"] = (
            df["MonthlyDebtPayments"] / (df["MonthlyIncome"].abs() + 1)
        )
        created.append("DebtPaymentsToMonthlyIncome")

    if has_cols("NetWorth", "AnnualIncome"):
        df["NetWorthToAnnualIncome"] = (
            df["NetWorth"] / (df["AnnualIncome"].abs() + 1)
        )
        created.append("NetWorthToAnnualIncome")

    for col in ("CheckingAccountBalance", "SavingsAccountBalance"):
        if has_cols(col, "AnnualIncome"):
            new_col = f"{col}ToAnnualIncome"
            df[new_col] = df[col] / (df["AnnualIncome"].abs() + 1)
            created.append(new_col)

    df.replace([np.inf, -np.inf], np.nan, inplace=True)
    return df, created


X_train, new_features = add_financial_features(X_train)
X_val, _ = add_financial_features(X_val)
X_val = X_val.reindex(columns=X_train.columns, fill_value=0)


def add_threshold_features(df):
    steps_main = pd.DataFrame(
        threshold_features(df, MAIN_THRESHOLDS),
        index=df.index,
    )
    steps_extra = pd.DataFrame(
        threshold_features(df, EXTRA_THRESHOLDS),
        index=df.index,
    )
    steps_extra = steps_extra.loc[
        :, ~steps_extra.columns.isin(steps_main.columns)
    ]
    return pd.concat([df, steps_main, steps_extra], axis=1)


X_train = add_threshold_features(X_train)
X_val = add_threshold_features(X_val)
num_cols = X_train.select_dtypes(include=np.number).columns
med = X_train[num_cols].median()
X_train[num_cols] = X_train[num_cols].fillna(med)
X_val[num_cols] = X_val[num_cols].fillna(med)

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


def assign_branches(steps_np, target_np, return_iterations=False):
    upper = target_np > np.median(target_np)

    if upper.sum() == 0 or upper.sum() == len(upper):
        raise ValueError("EM branch assignment needs two non-empty groups.")

    for iteration in range(1, 51):
        low = LinearRegression().fit(steps_np[~upper], target_np[~upper])
        high = LinearRegression().fit(steps_np[upper], target_np[upper])
        low_pred = low.predict(steps_np)
        high_pred = high.predict(steps_np)
        updated = np.abs(target_np - high_pred) < np.abs(target_np - low_pred)

        if np.array_equal(upper, updated):
            break
        if updated.sum() == 0 or updated.sum() == len(updated):
            break
        upper = updated

    result = upper if high_pred.mean() >= low_pred.mean() else ~upper
    if return_iterations:
        return result, iteration
    return result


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
    branch_weight_df,
    piecewise_features=BASE_PIECEWISE_FEATURES,
    interaction_pairs=None,
    alpha=BASE_ALPHA,
    categorical_data=None,
    target_encode_features=None,
    target_encode_alpha=10,
    knot_quantiles=(0.2, 0.4, 0.6, 0.8)
):
    """Evaluate the ridge pipeline with two soft-switched Ridge branches.
    Branch membership uses EM assignment from the main threshold features.
    The p model is iteratively refined on border cases (B4).
    Validation features are clipped to each training fold's feature ranges.
    """
    X_array = X.to_numpy(dtype=float)
    y_array = np.asarray(y, dtype=float)
    if len(branch_weight_df) != len(y_array):
        raise ValueError("branch_weight_df must align with X and y rows.")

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

    main_threshold_indices = X.columns.get_indexer(
        MAIN_THRESHOLD_FEATURE_NAMES
    )
    if np.any(main_threshold_indices < 0):
        raise ValueError("Legacy X is missing one or more MAIN threshold features.")
    bankruptcy_idx = X.columns.get_loc("BankruptcyHistory")
    defaults_idx = X.columns.get_loc("PreviousLoanDefaults")
    employed_idx = X.columns.get_loc("EmploymentStatus_Employed")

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

        # --- 4a. EM-разметка только по main_features ---
        main_steps_train = np.column_stack([
            X_fold_train[:, main_threshold_indices],
            X_fold_train[:, bankruptcy_idx],
            X_fold_train[:, defaults_idx],
            1.0 - X_fold_train[:, employed_idx],
        ])
        upper, em_iterations = assign_branches(
            main_steps_train,
            y_fold_train,
            return_iterations=True,
        )
        if upper.sum() == 0 or upper.sum() == len(upper):
            raise ValueError(
                f"EM produced an empty branch in fold {fold_number + 1}."
            )
        print(
            f"EM fold {fold_number + 1}: iterations={em_iterations}, "
            f"upper={int(upper.sum())}, lower={int((~upper).sum())}"
        )

        # --- 4b. Вес p: LinearRegression на branch_weight_features ---
        branch_weight_train = branch_weight_df.iloc[train_idx]
        branch_weight_val = branch_weight_df.iloc[val_idx]
        index_scaler = StandardScaler().fit(branch_weight_train)
        z_fold_train = index_scaler.transform(branch_weight_train)
        z_fold_val = index_scaler.transform(branch_weight_val)

        transition = np.ones(len(train_idx), dtype=bool)
        for transition_iteration in range(1, 7):
            weight_model = LinearRegression().fit(
                z_fold_train[transition],
                upper[transition].astype(float),
            )
            index_tr = weight_model.predict(z_fold_train)
            updated_transition = (index_tr > 0) & (index_tr < 1)
            if np.array_equal(transition, updated_transition):
                transition = updated_transition
                break
            if not updated_transition.any():
                break
            transition = updated_transition

        p_va = np.clip(weight_model.predict(z_fold_val), 0.0, 1.0)
        p_interior_share = np.mean((p_va > 0.0) & (p_va < 1.0))
        print(
            f"p fold {fold_number + 1}: iterations={transition_iteration}, "
            f"min={p_va.min():.6f}, max={p_va.max():.6f}, "
            f"mean={p_va.mean():.6f}, interior={p_interior_share:.3f}"
        )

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

# ===== (без изменений) evaluate_model, my_kfold, MyRidgeRegression, fit, to_csv =====
final_fold_results = evaluate_model(
    X_train,
    y_train,
    branch_weight_df=branch_weight_df.loc[X_train.index].reset_index(drop=True),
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

# ===== ШАГ 1: отладочные print'ы =====
print("main_train:", main_train.shape, "extra_train:", extra_train.shape)
print("main_test:", main_test.shape, "extra_test:", extra_test.shape)
print("branch_weight_features:", branch_weight_df.shape)
print("NaN в main_train:", int(main_train.isna().sum().sum()))
print("NaN в extra_train:", int(extra_train.isna().sum().sum()))
print("NaN в extra_test:", int(extra_test.isna().sum().sum()))