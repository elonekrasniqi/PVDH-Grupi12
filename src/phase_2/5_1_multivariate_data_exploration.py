"""
Multivariate data exploration (how the attributes behave together)

Input:
  3A_OUTLIER_TREATED_DATASET.csv  - 8A data + confirmed outlier flags + *_capped columns

Methods
  numeric x numeric          - covariance matrix, Pearson and Spearman correlation,
                               overall and per class; checks at customer level and
                               within one currency
  categorical x categorical  - Cramer's V
  numeric x categorical      - correlation ratio (eta)
  several dimensions         - data cube: count, fraud rate and amount per combination
  projection                 - PCA to two components (for looking at the data only)
  visualisation              - heatmaps, scatter plot matrix, parallel coordinates

Continuous attributes use the *_capped columns of the outlier treatment where they
exist; the Pearson correlation of the original values is reported next to it.
All results describe association, not cause and effect.

Outputs:
  5A_COVARIANCE_MATRIX.csv       5G_ASSOCIATION_HEATMAP.png
  5B_CORRELATION_PAIRS.csv       5H_SCATTER_MATRIX.png
  5C_MIXED_ASSOCIATIONS.csv      5I_PARALLEL_COORDINATES.png
  5D_DATA_CUBE.csv               5J_DATA_CUBE_HEATMAPS.png
  5E_PCA_EXPLORATION.csv         5K_PCA_PROJECTION.png
  5F_CORRELATION_HEATMAPS.png
"""

from itertools import combinations
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.lines import Line2D
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler

ROOT = Path(__file__).resolve().parents[2]
PHASE_2 = ROOT / "dataset" / "phase_2"
INPUT = PHASE_2 / "3A_OUTLIER_TREATED_DATASET.csv"
OUTPUT_FOLDER = PHASE_2

TARGET = "is_fraud"
SEED = 42
MIN_CELL_ROWS = 30        # cube cells with fewer rows are not interpreted
MIN_CURRENCY_ROWS = 100   # smallest currency group used for within-currency correlation
PLOT_ROWS = 4000          # random rows drawn in the scatter plots
LINES_PER_CLASS = 250     # lines per class in the parallel coordinates

NUMERIC = [
    "amount_usd", "customer_avg_amount_usd", "customer_txn_count", "customer_away_share",
    "customer_night_share", "customers_per_device", "velocity_num_transactions",
    "velocity_total_amount", "velocity_unique_merchants", "velocity_unique_countries",
    "velocity_max_single_amount",
]
BINARY = ["distance_from_home", "card_present", "high_risk_merchant", TARGET]
LOCAL_CURRENCY = ("velocity_total_amount", "velocity_max_single_amount")
CUSTOMER_LEVEL = ("customer_avg_amount_usd", "customer_txn_count", "customer_away_share",
                  "customer_night_share")
LOG_FEATURES = ("amount_usd", "customer_avg_amount_usd", "velocity_total_amount",
                "velocity_max_single_amount")

CATEGORICAL = [
    TARGET, "merchant_category", "merchant_type", "country", "currency", "city_size",
    "card_type", "card_brand", "device", "channel", "card_present", "high_risk_merchant",
    "distance_from_home", "is_shared_device", "transaction_time_period",
]

# (row dimension, column dimension) of every two-dimensional view of the cube
CUBE_VIEWS = [
    ("country", "channel"),
    ("country", "distance_from_home"),
    ("merchant_category", "channel"),
    ("transaction_hour", "distance_from_home"),
    ("channel", "card_present"),
    ("transaction_amount_category", "distance_from_home"),
]
HEATMAP_VIEWS = CUBE_VIEWS[:4]

SCATTER_FEATURES = ["amount_usd", "customer_avg_amount_usd", "customer_txn_count",
                    "velocity_num_transactions", "customer_away_share"]
PARALLEL_FEATURES = ["amount_usd", "customer_avg_amount_usd", "customer_txn_count",
                     "velocity_num_transactions", "customer_away_share",
                     "customer_night_share", "customers_per_device"]

# colours: blue / orange for the classes, blue-grey-red for signed values
CLASS_STYLE = {0: ("#2a78d6", "non-fraud", "o"), 1: ("#eb6834", "fraud", "^")}
DIVERGING = LinearSegmentedColormap.from_list("div", ["#2a78d6", "#f0efec", "#e34948"])
SEQUENTIAL = LinearSegmentedColormap.from_list("seq", ["#f5f9fe", "#6da7ec", "#0d366b"])


def load(path):
    path = Path(path)
    with open(path, "rb") as file:
        if file.read(40).startswith(b"version https://git-lfs"):
            raise ValueError(f"{path.name} is a Git LFS pointer, not the data. Run: git lfs pull")
    return pd.read_csv(path, low_memory=False)


def fraud_flag(column):
    values = column.astype(str).str.strip().str.lower().map(
        {"true": 1, "false": 0, "1": 1, "0": 0, "1.0": 1, "0.0": 0})
    if values.isna().any():
        raise ValueError(f"{TARGET} has values other than True/False or 1/0")
    return values.astype(int)


def merge_case_variants(values):
    """'BRAZIL', 'brazil', 'Brazil' -> one value, written like its most common spelling."""
    text = values.astype(str).str.strip()
    key = text.str.casefold()
    common = text.groupby(key).agg(lambda spellings: spellings.value_counts().index[0])
    return key.map(common)


def prepare(df):
    """Target as 0/1, one spelling per category value."""
    df = df.copy()
    df[TARGET] = fraud_flag(df[TARGET])
    for column in set(CATEGORICAL + [d for view in CUBE_VIEWS for d in view]):
        if column not in df.columns or column == TARGET:
            continue
        if not pd.api.types.is_numeric_dtype(df[column]):
            df[column] = merge_case_variants(df[column].fillna("Missing"))
        elif pd.api.types.is_float_dtype(df[column]) and (df[column].dropna() % 1 == 0).all():
            df[column] = df[column].astype("Int64")     # flags are written 0 / 1, not 0.0 / 1.0
    return df


def numeric_frame(df, capped=True):
    """Numeric + binary attributes; capped values replace originals when available."""
    columns = {}
    for feature in NUMERIC + BINARY:
        if feature not in df.columns:
            continue
        source = feature + "_capped" if capped and feature + "_capped" in df.columns else feature
        columns[feature] = pd.to_numeric(df[source], errors="coerce")
    frame = pd.DataFrame(columns)
    return frame.loc[:, frame.nunique() > 1]      # a constant column has no correlation


# ---------------------------------------------------------------- numeric x numeric

def covariance_matrix(frame):
    return frame.cov()


def strength(value):
    size = abs(value)
    if size >= 0.7:
        return "strong"
    if size >= 0.4:
        return "moderate"
    if size >= 0.2:
        return "weak"
    return "negligible"


def within_group_correlation(frame, groups, a, b):
    """Pearson correlation inside every group, averaged with the group sizes as weights."""
    results, weights = [], []
    for _, part in frame[[a, b]].groupby(groups):
        if len(part) >= MIN_CURRENCY_ROWS and part[a].nunique() > 1 and part[b].nunique() > 1:
            results.append(part[a].corr(part[b]))
            weights.append(len(part))
    return np.average(results, weights=weights) if results else np.nan


def correlation_pairs(df):
    frame = numeric_frame(df)
    original = numeric_frame(df, capped=False)
    pearson, spearman = frame.corr(), frame.corr(method="spearman")
    pearson_original = original.corr()
    by_class = {label: frame[df[TARGET] == label].corr() for label in (0, 1)}

    customers = None
    if "customer_id" in df.columns:
        customers = frame.groupby(df["customer_id"]).first()

    rows = []
    for a, b in combinations(frame.columns, 2):
        row = {
            "feature_a": a, "feature_b": b,
            "pearson": pearson.loc[a, b],
            "spearman": spearman.loc[a, b],
            "pearson_original": pearson_original.loc[a, b],
            # a correlation with the target cannot exist inside one class
            "pearson_non_fraud": np.nan if TARGET in (a, b) else by_class[0].loc[a, b],
            "pearson_fraud": np.nan if TARGET in (a, b) else by_class[1].loc[a, b],
            "pearson_customer_level": np.nan,
            "pearson_within_currency": np.nan,
        }
        if customers is not None and a in CUSTOMER_LEVEL and b in CUSTOMER_LEVEL:
            row["pearson_customer_level"] = customers[a].corr(customers[b])
        if "currency" in df.columns and (a in LOCAL_CURRENCY or b in LOCAL_CURRENCY):
            row["pearson_within_currency"] = within_group_correlation(frame, df["currency"], a, b)
        strongest = max(abs(row["pearson"]), abs(row["spearman"]))
        row["strength"] = strength(strongest)
        row["note"] = ("monotonic but not linear (skew / extreme values)"
                       if abs(row["spearman"]) - abs(row["pearson"]) >= 0.2 else "")
        rows.append(row)
    result = pd.DataFrame(rows)
    order = result[["pearson", "spearman"]].abs().max(axis=1).sort_values(ascending=False).index
    return result.loc[order].reset_index(drop=True).round(4)


# ---------------------------------------------------------------- categorical attributes

def cramers_v(a, b):
    table = pd.crosstab(a, b).to_numpy(dtype=float)
    if table.shape[0] < 2 or table.shape[1] < 2:
        return np.nan
    total = table.sum()
    expected = table.sum(axis=1, keepdims=True) * table.sum(axis=0, keepdims=True) / total
    chi_squared = ((table - expected) ** 2 / expected).sum()
    return float(np.sqrt(chi_squared / (total * (min(table.shape) - 1))))


def correlation_ratio(categories, values):
    """eta in [0, 1]: how much of the spread of a numeric value the category explains."""
    values = pd.Series(values, dtype=float)
    total = ((values - values.mean()) ** 2).sum()
    if total == 0:
        return np.nan
    groups = values.groupby(np.asarray(categories))
    between = (groups.size() * (groups.mean() - values.mean()) ** 2).sum()
    return float(np.sqrt(min(between / total, 1.0)))


def mixed_associations(df):
    categorical = [c for c in CATEGORICAL if c in df.columns and df[c].nunique() > 1]
    frame = numeric_frame(df)
    numeric = [c for c in frame.columns if c in NUMERIC]
    rows = []
    for a, b in combinations(categorical, 2):
        rows.append({"feature_a": a, "feature_b": b, "metric": "cramers_v",
                     "association": cramers_v(df[a], df[b])})
    for category in categorical:
        for feature in numeric:
            rows.append({"feature_a": category, "feature_b": feature,
                         "metric": "correlation_ratio",
                         "association": correlation_ratio(df[category], frame[feature])})
    return (pd.DataFrame(rows).sort_values("association", ascending=False, kind="stable")
            .reset_index(drop=True).round(4))


# ---------------------------------------------------------------- data cube

def data_cube(df):
    """Every view with its roll-ups: 'ALL' means the dimension is aggregated away."""
    overall = df[TARGET].mean()
    tables = []
    for first, second in CUBE_VIEWS:
        if first not in df.columns or second not in df.columns:
            continue
        for dimensions in ((first, second), (first,), (second,), ()):
            keys = [df[d] for d in dimensions] or [pd.Series("ALL", index=df.index)]
            table = df.groupby(keys).agg(
                count=(TARGET, "size"), fraud_count=(TARGET, "sum"),
                mean_amount_usd=("amount_usd", "mean"),
                median_amount_usd=("amount_usd", "median"))
            table.index.names = list(dimensions) or ["all"]
            table = table.reset_index()
            values = {name: table[d].astype(str) if d in dimensions else "ALL"
                      for name, d in (("value_1", first), ("value_2", second))}
            table = table[["count", "fraud_count", "mean_amount_usd", "median_amount_usd"]]
            table.insert(0, "value_2", values["value_2"])
            table.insert(0, "value_1", values["value_1"])
            table.insert(0, "dimension_2", second)
            table.insert(0, "dimension_1", first)
            tables.append(table)
    cube = pd.concat(tables, ignore_index=True)
    cube["fraud_rate"] = cube["fraud_count"] / cube["count"]
    cube["fraud_lift"] = cube["fraud_rate"] / overall if overall > 0 else np.nan
    cube["low_support"] = (cube["count"] < MIN_CELL_ROWS).astype(int)
    return cube.round(4)


# ---------------------------------------------------------------- projection

def projection_frame(df):
    """Standardised numeric attributes (money on the log scale), target left out."""
    frame = numeric_frame(df).drop(columns=BINARY, errors="ignore")
    frame = frame.drop(columns=list(LOCAL_CURRENCY), errors="ignore")
    for feature in LOG_FEATURES:
        if feature in frame.columns:
            frame[feature] = np.log1p(frame[feature].clip(lower=0))
    return frame


def pca_exploration(df):
    frame = projection_frame(df)
    scaled = StandardScaler().fit_transform(frame.fillna(frame.median()))
    model = PCA(random_state=SEED).fit(scaled)
    loadings = pd.DataFrame(model.components_.T, index=frame.columns,
                            columns=[f"PC{i + 1}" for i in range(frame.shape[1])])
    ratio = pd.DataFrame([model.explained_variance_ratio_,
                          np.cumsum(model.explained_variance_ratio_)],
                         index=["explained_variance_ratio", "cumulative_variance_ratio"],
                         columns=loadings.columns)
    table = pd.concat([ratio, loadings])
    table.index.name = "row"
    return table.reset_index().round(4), model.transform(scaled)[:, :2]


# ---------------------------------------------------------------- plots

def heatmap(ax, matrix, cmap, vmin, vmax, title, annotate=True, fmt="{:.2f}"):
    values = matrix.to_numpy(dtype=float)
    image = ax.imshow(np.ma.masked_invalid(values), cmap=cmap, vmin=vmin, vmax=vmax, aspect="auto")
    ax.set_xticks(range(matrix.shape[1]), matrix.columns.astype(str), rotation=45, ha="right")
    ax.set_yticks(range(matrix.shape[0]), matrix.index.astype(str))
    ax.set_title(title)
    if annotate:
        for (row, column), value in np.ndenumerate(values):
            if np.isfinite(value):
                red, green, blue, _ = image.cmap(image.norm(value))
                dark = 0.299 * red + 0.587 * green + 0.114 * blue < 0.55
                ax.text(column, row, fmt.format(value), ha="center", va="center", fontsize=8,
                        color="white" if dark else "black")
    return image


def save(fig, path, dpi=100):
    fig.savefig(path, dpi=dpi, bbox_inches="tight")
    plt.close(fig)


def plot_correlations(df, path):
    frame = numeric_frame(df)
    fig, axes = plt.subplots(1, 2, figsize=(22, 9.5), layout="constrained")
    for ax, method in zip(axes, ("pearson", "spearman")):
        image = heatmap(ax, frame.corr(method=method), DIVERGING, -1, 1,
                        f"{method.title()} correlation")
    axes[1].set_yticklabels([])
    fig.colorbar(image, ax=axes, shrink=0.7, label="correlation")
    save(fig, path)


def plot_associations(associations, path):
    pairs = associations[associations["metric"] == "cramers_v"]
    features = [c for c in CATEGORICAL
                if c in set(pairs["feature_a"]) | set(pairs["feature_b"])]
    if not features:
        return
    matrix = pd.DataFrame(np.nan, index=features, columns=features)
    for row in pairs.itertuples():
        matrix.loc[row.feature_a, row.feature_b] = row.association
        matrix.loc[row.feature_b, row.feature_a] = row.association
    for feature in features:
        matrix.loc[feature, feature] = 1.0
    fig, ax = plt.subplots(figsize=(12, 10), layout="constrained")
    image = heatmap(ax, matrix, SEQUENTIAL, 0, 1, "Cramer's V between categorical attributes")
    fig.colorbar(image, ax=ax, shrink=0.7, label="Cramer's V")
    save(fig, path)


def class_legend(fig, **kwargs):
    handles = [Line2D([], [], color=color, marker=marker, linestyle="", markersize=8, label=name)
               for color, name, marker in CLASS_STYLE.values()]
    fig.legend(handles=handles, **kwargs)


def plot_scatter_matrix(df, path):
    frame = numeric_frame(df)
    features = [f for f in SCATTER_FEATURES if f in frame.columns]
    sample = frame.sample(min(PLOT_ROWS, len(frame)), random_state=SEED)
    labels = df.loc[sample.index, TARGET]
    for feature in LOG_FEATURES:
        if feature in features:
            sample[feature] = np.log10(sample[feature].clip(lower=0) + 1)
    names = [f"log10 {f}" if f in LOG_FEATURES else f for f in features]
    size = len(features)
    fig, axes = plt.subplots(size, size, figsize=(3.2 * size, 3 * size), squeeze=False,
                             layout="constrained")
    for i, y in enumerate(features):
        for j, x in enumerate(features):
            ax = axes[i][j]
            if i == j:
                bins = np.histogram_bin_edges(sample[x].dropna(), bins=30)
                for label, (color, _, _) in CLASS_STYLE.items():
                    part = sample.loc[labels == label, x].dropna()
                    if len(part):
                        ax.hist(part, bins=bins, density=True, histtype="step",
                                linewidth=1.6, color=color)
            else:
                for label, (color, _, marker) in CLASS_STYLE.items():
                    part = sample[labels == label]
                    ax.scatter(part[x], part[y], s=7, alpha=0.35, color=color,
                               marker=marker, linewidths=0)
            if i == size - 1:
                ax.set_xlabel(names[j], fontsize=9)
            if j == 0:
                ax.set_ylabel(names[i], fontsize=9)
    class_legend(fig, loc="outside upper center", ncols=2,
                 title=f"Scatter plot matrix ({len(sample):,} random rows; "
                       "diagonal: density per class)")
    save(fig, path, dpi=80)


def plot_parallel(df, path):
    frame = numeric_frame(df)
    features = [f for f in PARALLEL_FEATURES if f in frame.columns]
    # percentile ranks put every axis on the same 0-100 scale and resist skew
    ranks = frame[features].rank(pct=True) * 100
    x = np.arange(len(features))
    fig, axes = plt.subplots(1, 2, figsize=(18, 6.5), layout="constrained")
    for label, (color, name, marker) in CLASS_STYLE.items():
        part = ranks[df[TARGET] == label]
        if part.empty:
            continue
        lines = part.sample(min(LINES_PER_CLASS, len(part)), random_state=SEED)
        axes[0].plot(x, lines.to_numpy().T, color=color, alpha=0.08, linewidth=0.8)
        axes[1].plot(x, part.mean(), color=color, marker=marker, markersize=8, linewidth=2)
        axes[1].fill_between(x, part.quantile(0.25), part.quantile(0.75), color=color, alpha=0.12)
    axes[0].set_title(f"Single transactions ({LINES_PER_CLASS} random per class)")
    axes[1].set_title("Class mean (line) and middle 50% (band)")
    for ax in axes:
        ax.set_xticks(x, features, rotation=30, ha="right")
        ax.set_ylabel("percentile rank (all rows)")
        ax.set_ylim(0, 100)
        ax.grid(axis="x", color="#cccccc")
    class_legend(fig, loc="outside upper center", ncols=2)
    save(fig, path)


def plot_cube(cube, path):
    views = [v for v in HEATMAP_VIEWS
             if ((cube["dimension_1"] == v[0]) & (cube["dimension_2"] == v[1])).any()]
    if not views:
        return
    fig, axes = plt.subplots(2, 2, figsize=(17, 18), squeeze=False, layout="constrained",
                             gridspec_kw={"height_ratios": [1, 1.7]})
    # the long hour view goes to the lower row
    for ax, (first, second) in zip(axes.flat, views):
        part = cube[(cube["dimension_1"] == first) & (cube["dimension_2"] == second)
                    & (cube["value_1"] != "ALL") & (cube["value_2"] != "ALL")]
        rate = part[part["low_support"] == 0].pivot(index="value_1", columns="value_2",
                                                    values="fraud_rate")
        rate = rate.reindex(index=sorted(part["value_1"].unique(), key=natural_key),
                            columns=sorted(part["value_2"].unique(), key=natural_key))
        image = heatmap(ax, 100 * rate, SEQUENTIAL, 0, 100, f"{first} x {second}", fmt="{:.0f}")
        ax.set_xlabel(second)
    for ax in axes.flat[len(views):]:
        ax.remove()
    fig.colorbar(image, ax=axes, shrink=0.5, label="fraud rate (%)")
    fig.suptitle(f"Fraud rate (%) in two dimensions; blank = fewer than {MIN_CELL_ROWS} rows")
    save(fig, path)


def natural_key(value):
    try:
        return (0, float(value), "")
    except ValueError:
        return (1, 0.0, value)


def plot_projection(df, table, points, path):
    rng = np.random.default_rng(SEED)
    chosen = rng.choice(len(points), min(PLOT_ROWS, len(points)), replace=False)
    labels = df[TARGET].to_numpy()[chosen]
    table = table.set_index("row")
    explained = table.loc["explained_variance_ratio"]
    loadings = table.drop(["explained_variance_ratio", "cumulative_variance_ratio"])[["PC1", "PC2"]]

    fig, (left, right) = plt.subplots(1, 2, figsize=(18, 7.5), layout="constrained",
                                      gridspec_kw={"width_ratios": [1.4, 1]})
    for label, (color, name, marker) in CLASS_STYLE.items():
        part = points[chosen][labels == label]
        left.scatter(part[:, 0], part[:, 1], s=10, alpha=0.4, color=color, marker=marker,
                     linewidths=0)
    left.set_xlabel(f"PC1 ({explained['PC1']:.1%} of variance)")
    left.set_ylabel(f"PC2 ({explained['PC2']:.1%} of variance)")
    left.set_title(f"First two components ({len(chosen):,} random rows)")
    class_legend(left.figure, loc="outside upper left", ncols=2)
    heatmap(right, loadings, DIVERGING, -1, 1, "Loadings: what each component is made of")
    save(fig, path)


def main(input_path=INPUT, output_folder=OUTPUT_FOLDER):
    output_folder = Path(output_folder)
    output_folder.mkdir(parents=True, exist_ok=True)

    raw = load(input_path)
    missing_required = [c for c in (TARGET, "amount_usd") if c not in raw.columns]
    if missing_required:
        raise ValueError(f"Input is missing the columns: {', '.join(missing_required)}")
    df = prepare(raw)

    frame = numeric_frame(df)
    covariance = covariance_matrix(frame)
    pairs = correlation_pairs(df)
    associations = mixed_associations(df)
    cube = data_cube(df)
    pca, points = pca_exploration(df)

    covariance.to_csv(output_folder / "5A_COVARIANCE_MATRIX.csv", index_label="feature",
                      float_format="%.6g")
    pairs.to_csv(output_folder / "5B_CORRELATION_PAIRS.csv", index=False)
    associations.to_csv(output_folder / "5C_MIXED_ASSOCIATIONS.csv", index=False)
    cube.to_csv(output_folder / "5D_DATA_CUBE.csv", index=False)
    pca.to_csv(output_folder / "5E_PCA_EXPLORATION.csv", index=False)
    plot_correlations(df, output_folder / "5F_CORRELATION_HEATMAPS.png")
    plot_associations(associations, output_folder / "5G_ASSOCIATION_HEATMAP.png")
    plot_scatter_matrix(df, output_folder / "5H_SCATTER_MATRIX.png")
    plot_parallel(df, output_folder / "5I_PARALLEL_COORDINATES.png")
    plot_cube(cube, output_folder / "5J_DATA_CUBE_HEATMAPS.png")
    plot_projection(df, pca, points, output_folder / "5K_PCA_PROJECTION.png")

    print("MULTIVARIATE DATA EXPLORATION")
    print(f"Rows: {len(df):,} | fraud rate: {df[TARGET].mean():.2%}")
    constant = [c for c in NUMERIC + BINARY if c in df.columns and c not in frame.columns]
    if constant:
        print(f"Constant columns (left out): {', '.join(constant)}")
    print("\nStrongest numeric relationships")
    print(pairs.head(10)[["feature_a", "feature_b", "pearson", "spearman",
                          "strength"]].to_string(index=False))
    print("\nStrongest associations with categorical attributes")
    print(associations.head(10).to_string(index=False))
    return covariance, pairs, associations, cube, pca


if __name__ == "__main__":
    main()
