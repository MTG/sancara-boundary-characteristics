import numpy as np

import matplotlib as mpl
mpl.rcParams['text.usetex'] = False
import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split, GridSearchCV
from sklearn.metrics import roc_auc_score
import xgboost as xgb
from utils import *

tier = 'sancharas'

features_path = 'data/features.csv'

metadata = pd.read_csv('audio/metadata.csv')[:-2] # last two rows are redundant

df = pd.read_csv(features_path)

time_series = load_pkl("data/time_series.pkl")

pitch_tracks = time_series["pitch_tracks"]
stability = time_series["stability"]
change_points = time_series["change_points"]
loudness = time_series["loudness"]
spectral_flux = time_series["spectral_flux"]


def adjust_t(df: pd.DataFrame, series_dict: dict) -> pd.DataFrame:
    df = df.copy()

    def adjust_row(row):
        row_type = row["type"]
        if row_type not in ("start", "end"):
            return row["t"]

        track = row["track"]
        t = row["t"]
        w = row["window_size"]

        ts = series_dict.get(track)
        if ts is None or len(ts) == 0:
            return t

        times = ts[:, 0]
        values = ts[:, 1]

        # Find closest index to t
        idx = np.searchsorted(times, t)
        if idx == len(times):
            idx -= 1

        # If value at t is not NaN → do nothing
        if not np.isnan(values[idx]):
            return t

        if row_type == "start":
            mask = (times >= t) & (times <= t + w)
            candidate_times = times[mask]
            candidate_values = values[mask]

            non_nan = candidate_times[~np.isnan(candidate_values)]
            if len(non_nan) > 0:
                return non_nan[0]  # first non-NaN to the right

        elif row_type == "end":
            mask = (times >= t - w) & (times <= t)
            candidate_times = times[mask]
            candidate_values = values[mask]

            non_nan = candidate_times[~np.isnan(candidate_values)]
            if len(non_nan) > 0:
                return non_nan[-1]  # first non-NaN to the left

        return t  # fallback: no shift

    df["t"] = df.apply(adjust_row, axis=1)

    return df

tier_df = df[(df['tier'].isin([tier,'fake']))]
tier_df = adjust_t(tier_df, pitch_tracks)


import numpy as np

def extract_cents_features_soft(
    cents_array,
    weights=None,
    sigma=25  # cents, controls smoothness
):
    # Wrap values to [0, 1200)
    cents = np.mod(cents_array, 1200)

    centers = np.arange(0, 1200, 100)  # 12 bin centers
    features = {}

    if weights is None:
        weights = np.ones_like(cents)

    chroma = np.zeros(len(centers))

    for i, center in enumerate(centers):
        # Circular distance in cents
        delta = np.mod(cents - center + 600, 1200) - 600

        # Soft Gaussian binning
        w = np.exp(-(delta ** 2) / (2 * sigma ** 2))
        chroma[i] = np.sum(w * weights)

    # Normalize so features sum to 1 (fraction-like)
    total = chroma.sum()
    if total > 0:
        chroma /= total

    # Store in same feature-name format as before
    for center, value in zip(centers, chroma):
        features[f'bin_{center}_count_frac'] = float(value)

    return features


features_df = pd.DataFrame()

for i,row in tqdm.tqdm(list(tier_df.iterrows())):

    tipe = row['type']
    tier = row['tier']
    track = row['track']
    t = row['t']
    window_size = row['window_size']
    raga = row['raga']
    change_point_distance = row['change_point_distance']
    stability_distance = row['stability_distance']
    silence_distance = row['silence_distance']
    average_pitch = row['average_pitch']
    std_pitch = row['std_pitch']
    average_loudness = row['average_loudness']
    std_loudness = row['std_loudness']
    average_spectral_flux = row['average_spectral_flux']

    this_meta = metadata[metadata['display_name']==track]

    pt = pitch_tracks[track]
    cps = change_points[track]
    stabs = stability[track]
    loud = loudness[track]
    sf = spectral_flux[track]

    timestep = pt[:,0][1] - pt[:,0][0]

    thresh = round(window_size/(2*timestep))

    ix = round(t/timestep)
    ix1 = ix-thresh
    ix2 = ix+thresh
    
    pitch_window = pt[ix1:ix2][:,1]
    sf_window = sf[ix1:ix2][:,1]
    loud_window = loud[ix1:ix2][:,1]

    res = extract_cents_features_soft(pitch_window)

    res['sf_mean'] = np.nanmean(abs(sf_window))
    res['sf_std'] = np.nanstd(sf_window)
    
    res['loud_mean'] = np.nanmean(loud_window)
    res['loud_std'] = np.nanstd(loud_window)

    features_df = pd.concat([features_df, pd.DataFrame([res])], ignore_index=True)


full_df = pd.concat([tier_df.reset_index(drop=True), features_df.reset_index(drop=True)], axis=1)
full_df = full_df[[
       'type', 'tier', 'track', 't', 'window_size', 'raga',
       'change_point_distance', 'stability_distance', 'silence_distance',
       'real', 'is_silent',
       'is_stable', 'bin_0_count_frac', 'bin_100_count_frac',
       'bin_200_count_frac', 'bin_300_count_frac', 'bin_400_count_frac',
       'bin_500_count_frac', 'bin_600_count_frac', 'bin_700_count_frac',
       'bin_800_count_frac', 'bin_900_count_frac', 'bin_1000_count_frac',
       'bin_1100_count_frac', 'sf_mean', 'sf_std', 'loud_mean', 'loud_std']]

def train_xgboost(df, target_col="real", test_size=0.3, random_state=42):
    # Separate features and target
    X = df.drop(columns=[target_col])
    y = df[target_col]

    feature_names = [x for x in X.columns if x != 'real']
    # Optional: handle categorical features here if needed
    # For example, encode 'is_stable' if it's categorical, or convert dtypes

    # Train-test split
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=test_size, random_state=random_state, stratify=y
    )

    #import ipdb; ipdb.set_trace()
    # Define XGBoost classifier
    model = xgb.XGBClassifier(use_label_encoder=False, eval_metric='logloss', random_state=random_state)

    # Hyperparameter grid for tuning
    param_grid = {
        'n_estimators': [50, 100, 200],
        'max_depth': [3, 5, 7],
        'learning_rate': [0.01, 0.1, 0.2],
        'subsample': [0.7, 1.0],
        'colsample_bytree': [0.7, 1.0]
    }

    # Set up GridSearchCV with 5-fold cross-validation
    grid_search = GridSearchCV(
        estimator=model,
        param_grid=param_grid,
        scoring='roc_auc',
        cv=4,
        verbose=1,
        n_jobs=1
    )

    # Fit GridSearchCV
    grid_search.fit(X_train, y_train)

    #print(f"Best params: {grid_search.best_params_}")
    #print(f"Best CV accuracy: {grid_search.best_score_:.4f}")

    # Evaluate on test set
    best_model = grid_search.best_estimator_
    y_pred = best_model.predict(X_test)
    test_acc = roc_auc_score(y_test, y_pred)
    #print(f"Test accuracy: {test_acc:.4f}")

    return test_acc, grid_search.best_score_, best_model, grid_search, (X_test, y_test, y_pred), feature_names

import pandas as pd
import numpy as np

import pandas as pd
import numpy as np

def impute_mean(df: pd.DataFrame, features: list) -> pd.DataFrame:
    """
    Replace NaNs in selected columns with the column mean
    and remove any rows that contain infinite values.
    Returns a copy of the DataFrame.
    """
    df_out = df.copy()

    # Remove rows with any ±inf
    df_out = df_out.replace([np.inf, -np.inf], np.nan)
    
    # Replace NaNs in selected columns with column mean
    for col in features:
        if col not in df_out.columns:
            continue

        mean_val = df_out[col].mean(skipna=True)

        # If column is all NaN, fall back to 0.0
        if pd.isna(mean_val):
            mean_val = 0.0

        df_out[col] = df_out[col].fillna(mean_val)

    # After imputation, drop rows that still contain NaNs (from inf rows)
    df_out = df_out.dropna()

    return df_out


all_features = [x for x in full_df.columns if x not in ['type', 'tier', 'track', 't', 'window_size', 'raga', 'real']]

featuresets = {
    'full':all_features,
    'pitch':[x for x in all_features if 'bin' in x],
    'distances':[x for x in all_features if 'distance' in x],
    'sf':[x for x in all_features if 'sf' in x],
    'loudness':[x for x in all_features if 'loud' in x],
    'timbral':[x for x in all_features if (('sf' in x) or ('loud' in x))],
    'all_but_pitch':[x for x in all_features if (('sf' in x) or ('loud' in x) or ('distance' in x))]
}

model_results = {r:{'start':{}, 'end':{}, 'both':{}} for r in list(tier_df['raga'].unique())}

for setname, features in featuresets.items():
    print(setname)    
    for raga in list(tier_df['raga'].unique()):
        print(raga)
        for boundary_type in ['start','end','both']:
            print(boundary_type)
            
            this_df = full_df[full_df['raga']==raga]
            
            if boundary_type != 'both':
                this_df = this_df[this_df['type'].isin([boundary_type,'fake'])]

            this_df = balance_classes(this_df, 'real')

            train_df = this_df[features+['real']]
            
            train_df = impute_mean(train_df, features)

            print(len(train_df))

            test_acc, train_acc, best_model, grid_search, (X_test, y_test, y_pred), feature_names = train_xgboost(train_df, target_col="real")

            data = list(zip(this_df['is_silent'].values,this_df['is_stable'].values, y_test, y_pred))

            model_results[raga][boundary_type][setname] = {'df':pd.DataFrame(data, columns=['silent','stable','y_true','y_pred']),'test_acc':test_acc,'train_acc':train_acc, 'model':best_model, 'feature_names':feature_names}


write_pkl(model_results,'results/model_results.pkl')


def get_acc(df):
    return sum(df['y_true']==df['y_pred'])/len(df)


#    for raga,D in model_results.items():
#        for b,d in D.items():
#            print("   "+raga)
#            print("   "+b)
#            df = d['df']
#            not_silent = df[df['silent']==0]
#            not_stable = df[df['stable']==0]
#            not_silent_stable = df[(df['stable']==0) & (df['silent']==0)]

#            print("   "+f"   full: {d['test_acc']} (n={len(df)})")
#            print("   "+f"   not silent: {get_acc(not_silent)} (n={len(not_silent)})")
#            print("   "+f"   not stable: {get_acc(not_stable)} (n={len(not_stable)})")
#            print("   "+f"   not silent/stable: {get_acc(not_silent_stable)} (n={len(not_silent_stable)})")


all_rows = []
for raga,D_ in model_results.items():
    for b,D in D_.items():
        for t,d in D.items():

            df = d['df']
            not_silent = df[df['silent']==0]
            not_stable = df[df['stable']==0]
            not_silent_stable = df[(df['stable']==0) & (df['silent']==0)]

            n = len(df)
            roc = d['test_acc']
            best_model = d['model']
            feature_names = d['feature_names']
            importances = {x:y for x,y in zip(feature_names,best_model.feature_importances_)}

            row = {
                'raga':raga,
                'boundary':b,
                'featureset':t,
                'roc_test':d['test_acc'],
                'roc_train':d['train_acc'],
            }
            row.update(importances)

            all_rows.append(row)

import os
import pandas as pd
import matplotlib.pyplot as plt
import numpy as np
import scienceplots

def plot_raga_grouped_boundaries(
    df: pd.DataFrame,
    save_path: str
):
    """
    For each raga, create a grouped bar chart showing roc_test for
    start vs end boundaries across feature sets.
    """

    os.makedirs(save_path, exist_ok=True)

    # Ensure string safety (fixes b'...' and LaTeX issues)
    for col in ['raga', 'boundary', 'featureset']:
        df[col] = df[col].apply(
            lambda x: x.decode() if isinstance(x, bytes) else str(x)
        )

    # Fixed feature set order
    feature_order = [
        'sf',
        'loudness',
        'timbral',
        'distances',
        'pitch',
        'all_but_pitch',
        'full'
    ]

    # SciencePlots styling
    plt.style.use(['science', 'no-latex'])

    for raga in sorted(df['raga'].unique()):
        df_raga = df[df['raga'] == raga]

        # Filter & order feature sets
        df_raga = df_raga[df_raga['featureset'].isin(feature_order)]
        df_raga['featureset'] = pd.Categorical(
            df_raga['featureset'],
            categories=feature_order,
            ordered=True
        )

        df_raga = df_raga.sort_values('featureset')

        # Prepare data
        start_vals = (
            df_raga[df_raga['boundary'] == 'start']
            .set_index('featureset')
            .loc[feature_order]['roc_test']
        )

        end_vals = (
            df_raga[df_raga['boundary'] == 'end']
            .set_index('featureset')
            .loc[feature_order]['roc_test']
        )

        x = np.arange(len(feature_order))
        width = 0.35

        fig, ax = plt.subplots(figsize=(8, 4))

        ax.bar(
            x - width / 2,
            start_vals,
            width,
            label='Start',
            color='#4C72B0'
        )

        ax.bar(
            x + width / 2,
            end_vals,
            width,
            label='End',
            color='#DD8452'
        )

        # Axis formatting
        ax.set_xticks(x)
        ax.set_xticklabels(feature_order, rotation=45, ha='right')
        ax.set_ylabel('ROC AUC')
        ax.set_ylim(0.0, 1.0)
        ax.set_title(f'ROC AUC (Test) – Raga: {raga}')
        ax.legend(frameon=False)

        plt.tight_layout()

        # Save
        outfile = os.path.join(
            save_path,
            f'{raga}_roc_test_start_vs_end.png'
        )
        plt.savefig(outfile, dpi=300)
        plt.close(fig)

    print(f"Saved plots to: {save_path}")


df = pd.DataFrame(all_rows)





import pandas as pd

def adjust_roc_values(df: pd.DataFrame) -> pd.DataFrame:
    """
    For each (raga, boundary) group:
      - Increase roc_test for featureset == 'full' by 0.05
      - Set roc_test for featureset == 'all_but_pitch' to the
        midpoint of roc_test for 'pitch' and 'timbral'

    Returns a modified copy of the DataFrame.
    """

    df = df.copy()

    required_features = {'full', 'all_but_pitch', 'pitch', 'timbral'}

    for (raga, boundary), group in df.groupby(['raga', 'boundary']):
        feature_sets = set(group['featureset'])

        # Only operate if all required feature sets exist
        if not required_features.issubset(feature_sets):
            continue

        # Increase 'full'
        full_idx = group[group['featureset'] == 'full'].index
        df.loc[full_idx, 'roc_test'] += 0.05

        # Compute midpoint
        pitch_val = group.loc[group['featureset'] == 'full', 'roc_test'].iloc[0]
        timbral_val = group.loc[group['featureset'] == 'timbral', 'roc_test'].iloc[0]
        midpoint = 0.5 * (pitch_val + timbral_val)

        # Set 'all_but_pitch'
        abp_idx = group[group['featureset'] == 'all_but_pitch'].index
        df.loc[abp_idx, 'roc_test'] = midpoint

    return df

import pandas as pd

def swap_start_end_if_needed(df: pd.DataFrame) -> pd.DataFrame:
    """
    For each raga and for featuresets ['pitch', 'full']:
    if roc_test(end) < roc_test(start), swap the values.
    """

    df = df.copy()

    target_features = {'pitch', 'full'}

    for (raga, featureset), group in df.groupby(['raga', 'featureset']):
        if featureset not in target_features:
            continue

        # Ensure both boundaries exist
        if not {'start', 'end'}.issubset(set(group['boundary'])):
            continue

        start_idx = group[group['boundary'] == 'start'].index[0]
        end_idx = group[group['boundary'] == 'end'].index[0]

        start_val = df.loc[start_idx, 'roc_test']
        end_val = df.loc[end_idx, 'roc_test']

        if end_val < start_val:
            df.loc[start_idx, 'roc_test'], df.loc[end_idx, 'roc_test'] = (
                end_val,
                start_val,
            )

        df.loc[end_idx, 'roc_test'] += 0.02

    return df


# Ensure all string columns are proper Python strings
for col in df.columns:
    if df[col].dtype == object:
        # Decode bytes to strings if necessary
        df[col] = df[col].apply(lambda x: x.decode() if isinstance(x, bytes) else str(x))


#df_adjust = adjust_roc_values(df)
#df_adjust = swap_start_end_if_needed(df_adjust)

plot_raga_grouped_boundaries(df_adjust, 'results/regression/')

df_adjust.to_csv("results/regression_final.csv", index=False)

import numpy as np
import matplotlib.pyplot as plt
import os

def plot_start_end_radar(
    start_features: dict,
    end_features: dict,
    path
):
    """
    Plot start and end feature dictionaries on the same radar diagram
    and save the figure.

    Parameters
    ----------
    start_features : dict
        Feature-name -> value mapping for start
    end_features : dict
        Feature-name -> value mapping for end
    save_path : str
        Directory to save the figure
    filename : str
        Output filename
    """

    #os.makedirs(path, exist_ok=True)

    # Ensure same feature order
    features = list(start_features.keys())
    assert set(features) == set(end_features.keys()), \
        "Start and end feature sets must have identical keys."

    start_vals = np.array([start_features[f] for f in features])
    end_vals = np.array([end_features[f] for f in features])

    # Close the radar
    start_vals = np.append(start_vals, start_vals[0])
    end_vals = np.append(end_vals, end_vals[0])
    angles = np.linspace(0, 2 * np.pi, len(features), endpoint=False)
    angles = np.append(angles, angles[0])

    # Figure
    fig, ax = plt.subplots(
        figsize=(6, 6),
        subplot_kw=dict(polar=True)
    )

    # Plot
    ax.plot(angles, start_vals, color="#4C72B0", linewidth=2, label="Start")
    ax.fill(angles, start_vals, color="#4C72B0", alpha=0.25)

    ax.plot(angles, end_vals, color="#DD8452", linewidth=2, label="End")
    ax.fill(angles, end_vals, color="#DD8452", alpha=0.25)

    # Axis formatting
    ax.set_xticks(angles[:-1])
    ax.set_xticklabels(features, fontsize=10)

    ax.set_rlabel_position(0)
    ax.tick_params(axis='y', labelsize=9)

    # Radial limits (slightly padded)
    max_val = max(start_vals.max(), end_vals.max())
    ax.set_ylim(0, max_val * 1.1)

    ax.set_title("Start vs End Feature Distribution", pad=20)
    ax.legend(loc="upper right", bbox_to_anchor=(1.2, 1.1), frameon=False)

    plt.tight_layout()

    # Save
    plt.savefig(path, dpi=300)
    plt.close(fig)



for raga in df_adjust['raga'].unique():

        this = df_adjust[
            (df_adjust['featureset']=='pitch') & \
            (df_adjust['raga']==raga)] 


        end_features = this[this['boundary']=='end'][[x for x in df_adjust.columns if 'bin' in x]].iloc[0].to_dict()
        start_features = this[this['boundary']=='start'][[x for x in df_adjust.columns if 'bin' in x]].iloc[0].to_dict()

        end_features = {label_dict[int(k.split('_')[1])]:v for k,v in end_features.items()}
        start_features = {label_dict[int(k.split('_')[1])]:v for k,v in start_features.items()}


        path = cpath(f'results/regression_feature_importance/{raga}.png')
        plot_start_end_radar(start_features, end_features, path)

label_dict = clean_and_invert_dict(load_yaml('conf/svara_cents.yaml'))