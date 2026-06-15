import pandas as pd

def check_missing_values(df):
    return df.isnull().sum()

def check_duplicates(df):
    return df.duplicated().sum()

def get_categorical_columns(df):
    return df.select_dtypes(include=['object']).columns.tolist()

def generate_report(df):

    report = {
        "rows": df.shape[0],
        "columns": df.shape[1],
        "missing_values": check_missing_values(df).sum(),
        "duplicates": check_duplicates(df),
        "categorical_columns": get_categorical_columns(df)
    }

    return report