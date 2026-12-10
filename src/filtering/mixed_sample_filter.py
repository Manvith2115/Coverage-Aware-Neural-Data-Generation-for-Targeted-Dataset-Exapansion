
import numpy as np
import pandas as pd
from collections import Counter


def filter_mixed_samples(
    generated_df,
    reference_df,
    numerical_features,
    categorical_features,
    target_cluster=None,
    numeric_ranges=None,
    categorical_allowed=None,
    row_constraints=None
):
    """
    Filter generated mixed-tabular records.

    Checks:
        1. Missing values
        2. Numerical validity and explicitly supplied ranges
        3. Categorical validity
        4. Requested vs actual cluster membership
        5. Custom row-level relational constraints

    Parameters:
        generated_df: Generated candidate records.
        reference_df: Dataset used to validate required feature columns.
        numerical_features: Numerical feature names.
        categorical_features: Categorical feature names.
        target_cluster: Optional single target cluster.
        numeric_ranges: Example {"Age": (18, 67)}.
        categorical_allowed: Example {"City": {"Delhi", "Mumbai"}}.
        row_constraints: Dict of constraint names to functions.
            Each function receives a row and returns True if valid.

    Returns:
        accepted_df, rejected_df, summary
    """

    numeric_ranges = dict(numeric_ranges or {})
    categorical_allowed = dict(categorical_allowed or {})
    row_constraints = dict(row_constraints or {})

    feature_columns = numerical_features + categorical_features

    # --------------------------------------------------
    # 1. Validate required columns
    # --------------------------------------------------

    missing_generated = [
        col for col in feature_columns
        if col not in generated_df.columns
    ]

    if missing_generated:
        raise ValueError(
            f"Generated data is missing columns: {missing_generated}"
        )

    missing_reference = [
        col for col in feature_columns
        if col not in reference_df.columns
    ]

    if missing_reference:
        raise ValueError(
            f"Reference data is missing columns: {missing_reference}"
        )

    # --------------------------------------------------
    # 2. Validate cluster metadata
    # --------------------------------------------------

    has_requested = "requested_cluster" in generated_df.columns
    has_actual = "actual_cluster" in generated_df.columns

    if has_requested != has_actual:
        raise ValueError(
            "Both requested_cluster and actual_cluster "
            "must be present together."
        )

    if has_requested and target_cluster is not None:
        raise ValueError(
            "Use requested_cluster/actual_cluster validation "
            "or target_cluster, not both."
        )

    if target_cluster is not None and not has_actual:
        raise ValueError(
            "actual_cluster is required for target_cluster validation."
        )

    # --------------------------------------------------
    # 3. Validate explicitly supplied rules
    # --------------------------------------------------

    for column, limits in numeric_ranges.items():
        if column not in numerical_features:
            raise ValueError(
                f"Numeric range supplied for unknown numerical feature: {column}"
            )

        if len(limits) != 2:
            raise ValueError(
                f"Range for {column} must contain (minimum, maximum)."
            )

        minimum, maximum = limits

        if minimum > maximum:
            raise ValueError(
                f"Invalid range for {column}: minimum exceeds maximum."
            )

    for column in categorical_allowed:
        if column not in categorical_features:
            raise ValueError(
                f"Allowed categories supplied for unknown feature: {column}"
            )

    # --------------------------------------------------
    # 4. Filter records
    # --------------------------------------------------

    accepted = []
    rejected = []
    reason_counts = Counter()

    for _, row in generated_df.iterrows():

        reasons = []

        # Missing-value validation
        for column in feature_columns:
            if pd.isna(row[column]):
                reasons.append(f"Missing value: {column}")

        # Numerical validation
        for column in numerical_features:

            value = row[column]

            if pd.isna(value):
                continue

            try:
                value = float(value)

                if not np.isfinite(value):
                    reasons.append(
                        f"Non-finite numerical value: {column}"
                    )
                    continue

                # Apply range only when explicitly configured.
                if column in numeric_ranges:
                    minimum, maximum = numeric_ranges[column]

                    if not minimum <= value <= maximum:
                        reasons.append(
                            f"{column} outside allowed range "
                            f"({minimum}, {maximum})"
                        )

            except (TypeError, ValueError):
                reasons.append(
                    f"Invalid numerical value: {column}"
                )

        # Categorical validation
        for column in categorical_features:

            value = row[column]

            if pd.isna(value):
                continue

            if column in categorical_allowed:
                allowed = categorical_allowed[column]

                if str(value) not in allowed:
                    reasons.append(
                        f"Invalid category: {column}"
                    )

        # Cluster validation
        if has_requested:

            requested = row["requested_cluster"]
            actual = row["actual_cluster"]

            if pd.isna(requested) or pd.isna(actual):
                reasons.append("Missing cluster assignment")

            elif requested != actual:
                reasons.append("Wrong cluster membership")

        elif target_cluster is not None:

            actual = row["actual_cluster"]

            if pd.isna(actual):
                reasons.append("Missing actual cluster")

            elif actual != target_cluster:
                reasons.append("Wrong cluster membership")

        # Custom relational/domain constraints
        for constraint_name, constraint_function in row_constraints.items():

            try:
                # Skip evaluation if required row data is missing.
                if any(pd.isna(row[col]) for col in feature_columns):
                    continue

                if not bool(constraint_function(row)):
                    reasons.append(
                        f"Constraint violation: {constraint_name}"
                    )

            except Exception as exc:
                raise ValueError(
                    f"Error evaluating constraint "
                    f"'{constraint_name}': {exc}"
                ) from exc

        # Store result and rejection reasons
        record = row.to_dict()
        record["rejection_reasons"] = "; ".join(reasons)

        if reasons:
            rejected.append(record)

            for reason in set(reasons):
                reason_counts[reason] += 1

        else:
            accepted.append(record)

    output_columns = (
        list(generated_df.columns) + ["rejection_reasons"]
    )

    accepted_df = pd.DataFrame(
        accepted,
        columns=output_columns
    )

    rejected_df = pd.DataFrame(
        rejected,
        columns=output_columns
    )

    # --------------------------------------------------
    # 5. Summary
    # --------------------------------------------------

    total = len(generated_df)

    summary = {
        "total_candidates": total,
        "accepted": len(accepted_df),
        "rejected": len(rejected_df),
        "acceptance_rate": (
            len(accepted_df) / total * 100
            if total > 0 else 0
        ),
        "rejection_reason_counts": dict(reason_counts)
    }

    return accepted_df, rejected_df, summary
