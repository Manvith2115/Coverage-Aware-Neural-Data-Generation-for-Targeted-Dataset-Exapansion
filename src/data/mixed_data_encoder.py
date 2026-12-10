
import numpy as np
import pandas as pd

from sklearn.preprocessing import StandardScaler


class MixedTabularEncoder:

    def __init__(self, feature_types):
        self.numerical_features = feature_types["numerical_features"]
        self.categorical_features = feature_types["categorical_features"]

        self.scaler = None
        self.category_maps = {}
        self.categories = {}
        self.missing_tokens = {}

        self.categorical_cardinalities = []

        self.numerical_medians = {}
        self.fitted = False

    def fit(self, df):

        # Fit numerical preprocessing
        if self.numerical_features:

            numerical_df = df[self.numerical_features].apply(
                pd.to_numeric, errors="raise"
            )

            numerical_df = numerical_df.replace(
                [np.inf, -np.inf], np.nan
            )

            self.numerical_medians = numerical_df.median().to_dict()

            if numerical_df.isnull().all().any():
                raise ValueError(
                    "A numerical feature contains no valid values."
                )

            numerical_df = numerical_df.fillna(
                self.numerical_medians
            )

            self.scaler = StandardScaler()
            self.scaler.fit(numerical_df)

        # Fit categorical mappings
        for column in self.categorical_features:

            values = df[column].astype("object")

            # Choose a missing-value marker not already in the column
            existing_values = set(
                values.dropna().astype(str)
            )

            missing_token = "__MISSING__"

            while missing_token in existing_values:
                missing_token += "_"

            self.missing_tokens[column] = missing_token

            values = values.where(
                values.notna(), missing_token
            ).astype(str)

            categories = list(pd.unique(values))

            self.categories[column] = categories

            self.category_maps[column] = {
                category: index
                for index, category in enumerate(categories)
            }

            # Reserve one additional index for unseen categories
            self.categorical_cardinalities.append(
                len(categories) + 1
            )

        self.fitted = True
        return self

    def transform(self, df):

        if not self.fitted:
            raise RuntimeError("Encoder must be fitted first.")

        # Numerical transformation
        if self.numerical_features:

            numerical_df = df[self.numerical_features].apply(
                pd.to_numeric, errors="raise"
            )

            numerical_df = numerical_df.replace(
                [np.inf, -np.inf], np.nan
            )

            numerical_df = numerical_df.fillna(
                self.numerical_medians
            )

            X_num = self.scaler.transform(
                numerical_df
            ).astype(np.float32)

        else:
            X_num = np.empty(
                (len(df), 0), dtype=np.float32
            )

        # Categorical transformation
        if self.categorical_features:

            categorical_columns = []

            for column in self.categorical_features:

                values = df[column].astype("object")

                values = values.where(
                    values.notna(),
                    self.missing_tokens[column]
                ).astype(str)

                mapping = self.category_maps[column]

                unknown_index = len(mapping)

                encoded = values.map(mapping).fillna(
                    unknown_index
                ).astype(np.int64)

                categorical_columns.append(
                    encoded.to_numpy()
                )

            X_cat = np.column_stack(
                categorical_columns
            ).astype(np.int64)

        else:
            X_cat = np.empty(
                (len(df), 0), dtype=np.int64
            )

        return {
            "X_num": X_num,
            "X_cat": X_cat
        }

    def fit_transform(self, df):

        self.fit(df)
        return self.transform(df)

    def inverse_transform(self, X_num, X_cat):

        if not self.fitted:
            raise RuntimeError("Encoder must be fitted first.")

        result = {}

        # Convert numerical features back to original scale
        if self.numerical_features:

            numerical_values = self.scaler.inverse_transform(
                X_num
            )

            for index, column in enumerate(
                self.numerical_features
            ):
                result[column] = numerical_values[:, index]

        # Convert category indices back to original values
        for index, column in enumerate(
            self.categorical_features
        ):

            categories = self.categories[column]
            unknown_index = len(categories)

            decoded = []

            for category_index in X_cat[:, index]:

                if 0 <= category_index < len(categories):
                    decoded.append(
                        categories[category_index]
                    )
                elif category_index == unknown_index:
                    decoded.append("<UNKNOWN>")
                else:
                    raise ValueError(
                        f"Invalid category index for {column}"
                    )

            result[column] = decoded

        return pd.DataFrame(result)
