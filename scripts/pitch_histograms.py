import tqdm
from scipy.stats import mannwhitneyu

from utils import *

import numpy as np
import pandas as pd

_window_size = 0.2

def extract_values_in_windows(df, ts_dict):
    """
    Parameters
    ----------
    df : pandas.DataFrame
        Columns: ['track', 't', 'window_size']
    ts_dict : dict
        {track: np.ndarray of shape (N, 2) -> [time, value]}

    Returns
    -------
    dict
        {track: np.ndarray of values within windows (no duplicates)}
    """

    result = {}

    for track, group in df.groupby("track"):
        if track not in ts_dict:
            continue

        start = group["type"] == "start"
        end = group["type"] == "end"

        intervals = np.column_stack((
            np.where(start,
                     group["t"],
                     group["t"] - _window_size),
            np.where(start,
                     group["t"] + _window_size,
                     group["t"])
        ))

        # Sort intervals by start time
        intervals = intervals[np.argsort(intervals[:, 0])]

        # Merge overlapping intervals
        merged = []
        for start, end in intervals:
            if not merged or start > merged[-1][1]:
                merged.append([start, end])
            else:
                merged[-1][1] = max(merged[-1][1], end)

        merged = np.array(merged)

        # Extract time series
        ts = ts_dict[track]
        ts = ts[np.argsort(ts[:, 0])]  # ensure sorted
        times = ts[:, 0]
        values = ts[:, 1]

        mask = np.zeros(len(times), dtype=bool)

        for start, end in merged:
            mask |= (times >= start) & (times <= end)

        result[track] = values[mask]

    return result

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

bw = 0.09

features_path = 'data/features.csv'
time_series = load_pkl("data/time_series_raw.pkl")
pitch_tracks = time_series["pitch_tracks"]
metadata = pd.read_csv('audio/metadata.csv')[:-2] # last two rows are redundant

df1 = pd.read_csv(features_path)
df1 = df1[df1['type']!='fake']
df = adjust_t(df1, pitch_tracks)



for tier in ['sancharas']:
    for tipe in ['end', 'start','both']:
        
        out_dir = f'results/pitch_histograms/'

        tier_df = df[(df['tier']==tier)]
        
        if tipe != 'both':
            tier_df = df[df['type']==tipe]

        color1='#CC5500'
        color2='darkgreen'
        
        if tipe == 'end':
            color2='darkgreen'
            color1='hotpink'

        print(f'Tier: {tier}, n_obs={len(tier_df)}')

        ragas = [x for x in metadata['Raga'].unique() if x==x]

        label_dict = load_yaml('conf/svara_cents.yaml')
        raga_dict = load_yaml('conf/svara_raga.yaml')

        #if raga in raga_dict:
        #    svaras = list(raga_dict[raga].values())
        #    unique_svaras = set(svaras[0]).union(svaras[1])
        #    label_dict = {k:v for k,v in label_dict.items() if any([s in k for s in unique_svaras])}
        
        label_dict = clean_and_invert_dict(label_dict)

        non_silence = {}
        for track,pt in pitch_tracks.items():
            non_silence[track] = np.where(~np.isnan(pt[:,1]))[0]

        print("Histograms")
        for raga in ragas:
            print(f'Raga: {raga}')
            
            this_df = tier_df[tier_df['raga']==raga]

            if len(this_df)==0:
                continue

            raga_vals = np.concatenate([v[:,1] for k,v in pitch_tracks.items() if k in this_df['track'].unique()])
            raga_vals = raga_vals[~np.isnan(raga_vals)]

            boundary_vals = extract_values_in_windows(this_df, pitch_tracks)
            boundary_vals = np.concatenate([x for x in boundary_vals.values()])
            boundary_vals = boundary_vals[~np.isnan(boundary_vals)]            

            print(f"   -> n_raga={len(raga_vals)}")
            print(f"   -> n_boundary={len(boundary_vals)}")

            path = cpath(out_dir, f'{raga}_{tipe}.png')
            path_hist = cpath(out_dir, f'{raga}_{tipe}_hist.png')

            #raga_vals = raga_vals%1200
            #boundary_vals = boundary_vals%1200

            plot_real_fake_pitch(
                real_values=boundary_vals, 
                fake_values=raga_vals, 
                path=path, 
                raga=raga, 
                tipe=tipe,
                xlim=None, 
                label_dict=label_dict, 
                bw_scale=bw, 
                color1=color1,
                color2=color2,
                bw_method='pooled')



#####
import numpy as np
import pandas as pd

def mark_rows_by_feature_range(
    df,
    ts_dict,
    feature_range,
    new_col="in_range"
):
    """
    Parameters
    ----------
    df : pd.DataFrame
        Columns: ['track', 't', 'window_size']
    ts_dict : dict
        {track: np.ndarray of shape (N, 2) -> [time, feature]}
    feature_range : tuple
        (x, y) feature value range (inclusive)
    new_col : str
        Name of the new column to add

    Returns
    -------
    pd.DataFrame
        Copy of df with new_col = 0 or 1
    """
    x, y = feature_range
    out = df.copy()
    out[new_col] = 0

    for idx, row in out.iterrows():
        track = row["track"]
        if track not in ts_dict:
            continue

        t0 = row["t"] - row["window_size"]
        t1 = row["t"] + row["window_size"]

        ts = ts_dict[track]
        times = ts[:, 0]
        values = ts[:, 1]%1200

        # Select values in time window
        mask_time = (times >= t0) & (times <= t1)
        if not mask_time.any():
            continue

        # Check if ANY value falls in feature range
        in_range = np.any(
            (values[mask_time] >= x) & (values[mask_time] <= y)
        )

        out.at[idx, new_col] = int(in_range)

    return out


raga = 'shankarabharanam'

tier_df = df[
    (df['tier']=='sancharas') & \
    (df['raga']==raga) & \
    (df['type']=='end')]



new_df = mark_rows_by_feature_range(tier_df, pitch_tracks, (150,250), 'R2')



new_df = new_df[['type', 'tier', 'track', 't', 'raga', 'R2']]