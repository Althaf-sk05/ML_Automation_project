
import pandas as pd


def clean_data(df, method="Mean"):

    df = df.copy()

    if method not in ["Mean", "Median"]:
        raise ValueError(
            "Method must be Mean or Median."
        )

    # 1. Remove duplicate records
    df = df.drop_duplicates()

    # 2. Handle completely empty columns
    empty_columns = df.columns[df.isnull().all()].tolist()

    if empty_columns:
        raise ValueError(
            f"These columns contain only missing values: {empty_columns}"
        )

    # 3. Numerical missing values
    numerical_columns = df.select_dtypes(
        include="number"
    ).columns

    for col in numerical_columns:

        if method == "Mean":
            fill_value = df[col].mean()

        else:
            fill_value = df[col].median()

        df[col] = df[col].fillna(fill_value)

    # 4. Categorical missing values
    categorical_columns = df.select_dtypes(
        exclude="number"
    ).columns

    for col in categorical_columns:

        mode_values = df[col].mode(dropna=True)

        if not mode_values.empty:
            df[col] = df[col].fillna(mode_values.iloc[0])

    return df
