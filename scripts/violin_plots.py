from utils import *

pd.set_option('display.max_rows', 500)

tier = 'sancharas'
tipe = 'end'
features_path = 'data/features_final.csv'

df = pd.read_csv(features_path)

df.columns = [
    c.decode("utf-8") if isinstance(c, (bytes, bytearray)) else str(c)
    for c in df.columns
]
def latex_safe(s):
    if isinstance(s, (bytes, bytearray)):
        s = s.decode("utf-8")
    return s.replace("_", r"\_")


import matplotlib.pyplot as plt
import seaborn as sns
import pandas as pd
import matplotlib as mpl

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import matplotlib as mpl
import scienceplots  # noqa: F401

plt.style.use(["science", "grid"])
import matplotlib as mpl
mpl.rcParams["text.usetex"] = True

def plot_feature_violinplots_grid(
    df: pd.DataFrame,
    features: list,
    path: str,
    type_col: str = "type",
    order: tuple = ("random", "onset", "offset"),
    show_points: bool = False,
    show_n: bool = True,
    figsize_per_subplot: float = 3.0,
    cols_first_row: int = 4,
    cols_second_row: int = 3
):
    """
    Create a multi-panel violin plot figure in a grid with pastel academic colors.

    First row: cols_first_row, second row: cols_second_row.

    Parameters
    ----------
    df : pd.DataFrame
        DataFrame containing feature columns and a category column.
    features : list of str
        Feature names to plot.
    path : str
        Output file path.
    type_col : str, default 'type'
        Column defining categories.
    order : tuple, default ('fake', 'start', 'end')
        Category order.
    show_points : bool, default True
        Overlay raw data points.
    show_n : bool, default True
        Annotate sample size per category.
    figsize_per_subplot : float, default 3.0
        Figure height per subplot.
    cols_first_row : int, default 4
        Number of subplots in the first row.
    cols_second_row : int, default 3
        Number of subplots in the second row.
    """

    # LaTeX-safe
    mpl.rcParams["text.usetex"] = False
    plt.style.use(["science", "grid"])  # clean scientific style

    n_features = len(features)
    total_cols = max(cols_first_row, cols_second_row)
    
    # Determine layout
    n_rows = ceil(n_features / total_cols)
    
    fig, axes = plt.subplots(
        2,
        4,
        figsize=(12,4),#,(total_cols * figsize_per_subplot, n_rows * figsize_per_subplot),
        squeeze=False
    )

    axes_flat = axes.flatten()
    palette = sns.color_palette("pastel", len(order))
    
    for idx, feature in enumerate(features):
        ax = axes_flat[idx]

        clean_df = (
            df[[type_col, feature]]
            .replace([np.inf, -np.inf], np.nan)
            .dropna()
        )

        clean_df[feature].name = str(feature)
        
        max_val = clean_df[feature].quantile(0.8)  # 95th percentile
        min_val = clean_df[feature].quantile(0.2)  # 5th percentile
        
        clean_df = clean_df[(clean_df[feature] >= min_val) & (clean_df[feature] <= max_val)]

        # Violin plot with pastel fill
        sns.violinplot(
            data=clean_df,
            x=type_col,
            y=feature,
            order=order,
            ax=ax,
            inner="box",        # shows the boxplot inside the violin
            palette=palette,
            width=0.8
        )

        # Optionally overlay points
        if show_points:
            sns.stripplot(
                data=clean_df,
                x=type_col,
                y=feature,
                order=order,
                ax=ax,
                color="k",
                alpha=0.3,
                size=3,
                jitter=True
            )

        safe_feature = latex_safe(feature)
        
        if feature == "average_loudness":
            print_feature = 'Average change in loudness'
        elif feature == "std_loudness":
            print_feature = 'std change in loudness'
        elif feature == "average_spectral_flux":
            print_feature = 'Average spectral flux'
        elif feature == "std_spectral_flux":
            print_feature = 'std spectral flux'
        elif feature == "change_point_distance":
            print_feature = 'Distance to stationary point'
        elif feature == "stability_distance":
            print_feature = 'Distance to stable region'
        elif feature == "silence_distance":
            print_feature = 'Distance to silent region'

        ax.set_title(print_feature, fontsize=11, fontweight="bold")
        ax.set_ylabel("")
        ax.set_xlabel("")
        ax.grid(True, axis="y", linestyle="--", alpha=0.6)
        ax.grid(False, axis="x")

    # Remove unused axes
    for j in range(n_features, len(axes_flat)):
        axes_flat[j].axis("off")

    # Set xlabel only for bottom row
    for ax in axes[-1, :]:
        ax.set_xlabel(type_col)

    plt.tight_layout()
    plt.savefig(path, dpi=300)
    plt.close()



import pandas as pd

def balance_dataframe(df: pd.DataFrame, type_col: str = "type", random_state: int = 42):
    """
    Balance a DataFrame so that each category in `type_col` has the same number of samples.
    Uses downsampling to the smallest group size.

    Parameters
    ----------
    df : pd.DataFrame
        Input DataFrame.
    type_col : str, default 'type'
        Column name defining categories.
    random_state : int, default 42
        Random seed for reproducibility.

    Returns
    -------
    pd.DataFrame
        Balanced DataFrame with equal counts per category.
    """
    categories = df[type_col].unique()
    # Find the smallest group size
    min_count = df[type_col].value_counts().min()

    balanced_dfs = []
    for cat in categories:
        df_cat = df[df[type_col] == cat].sample(n=min_count, random_state=random_state)
        balanced_dfs.append(df_cat)

    balanced_df = pd.concat(balanced_dfs).reset_index(drop=True)
    return balanced_df


path = 'test.png'
features = ['average_loudness', 'std_loudness', 'average_spectral_flux', 'std_spectral_flux', 'change_point_distance', 'stability_distance', 'silence_distance']

print('Normalising distance columns')
all_zcols = []
for feature in features:
    z_col = feature + '_znorm'
    all_zcols.append(z_col)
    df[z_col] = df.groupby('track')[feature].transform(
        lambda x: (x - x.mean()) / x.std(ddof=0))

df['type'] = df['type'].apply(lambda y: {'fake':'random','start':'onset','end':'offset'}[y])

print("Plotting")
#for raga in df['raga'].unique():
#    this_df = df[df['raga']==raga]
#    this_path = f'results/violin_plots/{raga}.png'
#    plot_feature_violinplots_grid(balance_dataframe(this_df), features, this_path)

plot_feature_violinplots_grid(balance_dataframe(df), features, 'results/violin_plots/all_ragas.png')