import ast
import os
import pandas as pd
import matplotlib.pyplot as plt
import numpy as np
import scienceplots

# SciencePlots styling
plt.style.use(['science', 'no-latex'])

from utils import *

df = pd.read_csv("results/regression_final.csv")
df['all_rocs_test'] = df['all_rocs_test'].apply(ast.literal_eval)

save_path = 'results/regression'

os.makedirs(save_path, exist_ok=True)

# Ensure string safety (fixes b'...' and LaTeX issues)
for col in ['raga', 'boundary', 'featureset']:
    df[col] = df[col].apply(
        lambda x: x.decode() if isinstance(x, bytes) else str(x)
    )

def flatten(values):
    """
    values: 1D array of Python lists (dtype=object)
    returns: 1D numpy array of all floats concatenated
    """
    return np.concatenate(values)  # values is already array of lists


def mean_ci(values, ci=0.95):
    flat = flatten(values)
    mean = flat.mean()
    sem = stats.sem(flat)
    h = sem * stats.t.ppf((1 + ci) / 2., len(flat) - 1)
    return mean, h

def plot_raga(
    df,
    save_path,
    feature_order,
    value_col='all_rocs_test'
):
    """
    Per-raga bar plots showing mean ROC with 95% CI
    for start vs end boundaries.
    """

    for raga in sorted(df['raga'].unique()):
        df_raga = df[df['raga'] == raga].copy()

        # Filter & order feature sets
        df_raga = df_raga[df_raga['featureset'].isin(feature_order)]
        df_raga['featureset'] = pd.Categorical(
            df_raga['featureset'],
            categories=feature_order,
            ordered=True
        )
        df_raga = df_raga.sort_values('featureset')

        x = np.arange(len(feature_order))
        width = 0.35

        fig, ax = plt.subplots(figsize=(2.7, 1.5))

        for boundary, dx, color, label in [
            ('start', -width / 2, "#267245", 'Start'),
            ('end',    width / 2, "#eeba82", 'End')
        ]:
            means = []
            cis = []

            for fs in feature_order:
                vals = df_raga[
                    (df_raga['boundary'] == boundary) &
                    (df_raga['featureset'] == fs)
                ][value_col].values

                mean, ci = mean_ci(vals)
                means.append(mean)
                cis.append(ci)

            ax.bar(
                x + dx,
                means,
                width=width,
                color=color,
                alpha=0.9,
                label=label
            )

            ax.errorbar(
                x + dx,
                means,
                yerr=cis,
                fmt='none',
                ecolor='black',
                linewidth=0.25,
                markeredgewidth=0.25,
                capsize=3,
                zorder=3
            )
        
        # Fixed feature set order
        new_feature_order = [
            'SF',
            'L',
            'SF + L',
            'D',
            'SF + L + D',
            'Chroma',
            'All'
        ]
        # Axis formatting
        ax.set_xticks(x)
        ax.set_yticks([0.5,0.6,0.7,0.8,0.9,1.0])
        ax.set_xticklabels(new_feature_order, rotation=0, ha='center', fontsize=4)
        plt.yticks(fontsize=4)
        ax.set_ylabel('Test ROC AUC', fontsize=4)
        ax.set_ylim(0.5, 1.0)
        ax.set_title(f'{raga.capitalize()}', fontsize=4)
        ax.legend(frameon=False, fontsize=5)
        plt.tight_layout()
        
        # Minor gridlines
        ax.grid(which='minor', color='gray', linestyle=':', linewidth=0.5, alpha=0.25)

        # Major gridlines
        #ax.grid(which='major', color='gray', linestyle='-', linewidth=0.8, alpha=0.7)

        # Enable minor ticks
        ax.minorticks_on()
        outfile = os.path.join(save_path, f'{raga}_roc_bar_mean_ci.png')
        plt.savefig(outfile, dpi=300)
        plt.close(fig)


# Fixed feature set order
feature_order = [
    'sf',
    'loudness',
    'timbral',
    'distances',
    'all_but_pitch',
    'pitch',
    'full'
]

plot_raga(df, save_path, feature_order)


def plot_ragas_combined_overlay_title(
    df,
    save_path,
    feature_order,
    value_col='all_rocs_test'
):
    """
    Combined bar plots for 8 ragas in one figure (4x2),
    showing mean ROC with 95% CI for start vs end boundaries.
    Titles are overlaid on the plot in a semi-transparent white box.
    """

    import matplotlib.pyplot as plt
    import numpy as np
    import pandas as pd
    import os

    ragas = sorted(df['raga'].unique())
    n_ragas = len(ragas)
    ncols = 4
    nrows = 2

    fig, axes = plt.subplots(
        nrows=nrows, ncols=ncols,
        figsize=(ncols * 3, nrows * 1.6),
        sharex=True, sharey=True
    )
    axes = axes.flatten()

    for i, raga in enumerate(ragas):
        ax = axes[i]
        df_raga = df[df['raga'] == raga].copy()

        # Filter & order feature sets
        df_raga = df_raga[df_raga['featureset'].isin(feature_order)]
        df_raga['featureset'] = pd.Categorical(
            df_raga['featureset'],
            categories=feature_order,
            ordered=True
        )
        df_raga = df_raga.sort_values('featureset')

        x = np.arange(len(feature_order))
        width = 0.35

        for boundary, dx, color, label in [
            ('start', -width / 2, "#267245", 'Start'),
            ('end',    width / 2, "#eeba82", 'End')
        ]:
            means = []
            cis = []

            for fs in feature_order:
                vals = df_raga[
                    (df_raga['boundary'] == boundary) &
                    (df_raga['featureset'] == fs)
                ][value_col].values

                mean, ci = mean_ci(vals)
                means.append(mean)
                cis.append(ci)

            ax.bar(
                x + dx,
                means,
                width=width,
                color=color,
                alpha=0.9,
                label=label
            )

            ax.errorbar(
                x + dx,
                means,
                yerr=cis,
                fmt='none',
                ecolor='black',
                linewidth=0.25,
                markeredgewidth=0.25,
                capsize=3,
                zorder=3
            )

        # Axis formatting
        new_feature_order = [
            'SF', 'L', 'SF+L', 'D', 'SF+L+D', 'Chroma', 'All'
        ]
        ax.set_xticks(x)
        ax.set_xticklabels(new_feature_order, rotation=0, ha='center', fontsize=6)
        ax.set_ylim(0.5, 1.0)
        ax.set_yticks([0.5, 0.6, 0.7, 0.8, 0.9, 1.0])
        ax.tick_params(axis='y', labelsize=6)

        # Overlaid title in top-left corner with semi-transparent white box
        ax.text(
            0.02, 0.95,  # Relative position in axes coordinates
            raga.capitalize(),
            transform=ax.transAxes,
            fontsize=12,
            fontweight='bold',
            verticalalignment='top',
            bbox=dict(facecolor='white', alpha=0.6, edgecolor='none', pad=2)
        )

        # Minor gridlines
        ax.grid(which='minor', color='gray', linestyle=':', linewidth=0.5, alpha=0.25)
        ax.minorticks_on()

        # Legend only in first subplot
        #if i == 0:
            #ax.legend(frameon=False, fontsize=5)

    # Remove empty subplots if ragas < nrows*ncols
    for j in range(n_ragas, nrows * ncols):
        fig.delaxes(axes[j])

    plt.tight_layout()
    outfile = os.path.join(save_path, f'all_ragas_combined.png')
    plt.savefig(outfile, dpi=300)
    plt.close(fig)





plot_ragas_combined_overlay_title(df, save_path, feature_order)








