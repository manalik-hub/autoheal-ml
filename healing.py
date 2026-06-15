import pandas as pd
from  sklearn.preprocessing import LabelEncoder

def remove_duplicates(df):
    return df.drop_duplicates()

def fill_missing_values(df):

    for col in df.columns:

        if df[col].dtype == "object":
            df[col] = df[col].fillna(df[col].mode()[0])

        else:
            df[col] = df[col].fillna(df[col].median())

    return df

def encode_categorical(df):

    encoders = {}

    for col in df.select_dtypes(include=['object']).columns:

        le = LabelEncoder()

        df[col] = le.fit_transform(df[col])

        encoders[col] = le

    return df, encoders