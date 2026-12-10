# histograms
import numpy as np

def wrap_to_one_octave(pitch_array):
    """
    Wrap pitch values in cents into [0, 1200) range, preserving np.nan.
    
    Parameters:
        pitch_array (np.ndarray): 1D or ND array of pitch values in cents
    
    Returns:
        np.ndarray: Wrapped pitch values with np.nan preserved
    """
    wrapped = np.where(np.isnan(pitch_array), np.nan, np.mod(pitch_array, 1200))
    return wrapped



def compute_pitch_histograms(pitch_curve, segmentation_points, bin_size=25, sigma=10):
    """
    Compute both raw and Gaussian-weighted pitch histograms.

    Parameters:
        pitch_curve (np.ndarray): Pitch values in cents (np.nan for silence)
        segmentation_points (list or np.ndarray): Indices of segmentation points
        bin_size (int): Bin width in cents
        sigma (float): Std dev of Gaussian weighting (in frames)
        pitch_range (tuple): Min and max pitch in cents for histogram bins

    Returns:
        bins (np.ndarray): Bin edges
        raw_hist (np.ndarray): Raw pitch histogram
        weighted_hist (np.ndarray): Weighted histogram
    """
    # Remove NaNs
    valid_mask = ~np.isnan(pitch_curve)
    pitches = pitch_curve[valid_mask]
    pitches = wrap_to_one_octave(pitches)

    # Bin setup
    bins = np.arange(0, 1200 + bin_size, bin_size)

    # Raw histogram
    raw_hist, _ = np.histogram(pitches, bins=bins)

    # Compute Gaussian weights
    weights = np.zeros_like(pitch_curve, dtype=float)
    x = np.arange(len(pitch_curve))
    for seg in segmentation_points:
        if 0 <= seg < len(pitch_curve):
            weights += np.exp(-0.5 * ((x - seg) / sigma) ** 2)

    weights *= valid_mask  # zero out weights for NaN regions
    weighted_pitches = pitch_curve[valid_mask]
    weighted_values = weights[valid_mask]

    # Weighted histogram
    weighted_hist, _ = np.histogram(weighted_pitches, bins=bins, weights=weighted_values)

    return bins[:-1], raw_hist, weighted_hist


import matplotlib.pyplot as plt
import numpy as np
from scipy.stats import gaussian_kde

def plot_pitch_histograms(
    bins,
    raw_hist,
    weighted_hist,
    path,
    normalize=True,
    title="Pitch Histogram",
    kde=True,
    kde_bw=10,
):
    """
    Plot raw and weighted pitch histograms, with optional KDE smoothing.

    Parameters:
        bins (np.ndarray): Bin edges or centers (assumed left edges if from histogram)
        raw_hist (np.ndarray): Raw histogram counts
        weighted_hist (np.ndarray): Weighted histogram counts
        normalize (bool): Normalize histograms to sum to 1
        title (str): Plot title
        kde (bool): If True, apply KDE to both histograms
        kde_bw (float): Bandwidth (in cents) for KDE smoothing
    """
    x = bins  # horizontal axis values

    if normalize:
        raw_sum = raw_hist.sum()
        weighted_sum = weighted_hist.sum()
        if raw_sum > 0:
            raw_hist = raw_hist / raw_sum
        if weighted_sum > 0:
            weighted_hist = weighted_hist / weighted_sum

    plt.figure(figsize=(10, 5))

    if kde:
        # Use KDE with bin centers as "samples" and histogram counts as weights
        bin_centers = bins + (bins[1] - bins[0]) / 2
        kde_x = np.linspace(bins[0], bins[-1], 500)

        # Raw KDE
        raw_kde = gaussian_kde(bin_centers, weights=raw_hist, bw_method=kde_bw / np.std(bin_centers))
        plt.plot(kde_x, raw_kde(kde_x), label="Full Histogram (KDE)", linewidth=1)

        # Weighted KDE
        weighted_kde = gaussian_kde(bin_centers, weights=weighted_hist, bw_method=kde_bw / np.std(bin_centers))
        plt.plot(kde_x, weighted_kde(kde_x), label="Weighted Histogram (KDE)", linewidth=1)

    else:
        # Use step plot style
        plt.plot(x, raw_hist, label="Raw Histogram", drawstyle="steps-mid", linewidth=1)
        plt.plot(x, weighted_hist, label="Weighted Histogram", drawstyle="steps-mid", linewidth=1)

    plt.xlabel("Pitch (cents)")
    plt.ylabel("Count" if not normalize else "Probability")
    plt.title(title)
    plt.legend()
    plt.grid(True)
    plt.tight_layout()
    plt.savefig(path)
    plt.close('all')





ragas = metadata['Raga'].unique()
ragas = [x for x in ragas if x == x]

tier = 'sancharas'

for raga in ragas:
    
    print(f'{raga}')
    tracks = metadata[metadata['Raga']==raga]['display_name'].values

    all_raw_hist = []
    all_weighted_hist = []
    
    for t in tracks:

        if not t in pitch_tracks:
            continue

        pt = pitch_tracks[t][:,1]

        this_df = annotations_df[annotations_df['track'].str.contains(t)]
        
        if len(this_df)==0:
            continue

        #this_df = this_df[this_df['tier']==tier]

        start_times = this_df['start_time'].apply(lambda y: round(y/timestep)).values
        end_times = this_df['end_time'].apply(lambda y: round(y/timestep)).values

        segmentation_points = set(start_times)

        bins, raw_hist, weighted_hist = compute_pitch_histograms(pt, segmentation_points)

        if len(all_raw_hist) == 0:
            all_raw_hist = raw_hist
        else:
            all_raw_hist += raw_hist
        
        if len(all_weighted_hist) == 0:
            all_weighted_hist = weighted_hist
        else:
            all_weighted_hist += weighted_hist

    if len(all_raw_hist) == 0:
        print(f'no info for {raga}')
    else:
        path = cpath(f'plots/pitch_histograms/{raga}.png')
        plot_pitch_histograms(bins, all_raw_hist, all_weighted_hist, path)





## Tests
import numpy as np
from scipy.stats import ks_2samp

def compare_many_pitch_distributions(pitch_curves, segmentation_lists, window_size=15):
    """
    Compare local vs global pitch distributions for multiple pitch curves.

    Parameters:
        pitch_curves (List[np.ndarray]): List of pitch arrays (cents, may contain np.nan)
        segmentation_lists (List[List[int]]): List of segmentation indices for each curve
        window_size (int): Number of frames around each segment point

    Returns:
        List[dict]: One dict per curve with KS stat, p-value, sizes of local/global
    """
    results = []

    for pitch_curve, seg_points in zip(pitch_curves, segmentation_lists):
        pitch_curve = np.asarray(pitch_curve)
        global_pitches = pitch_curve[~np.isnan(pitch_curve)]

        # Gather local pitches
        local_indices = []
        for idx in seg_points:
            start = max(0, idx - window_size)
            end = min(len(pitch_curve), idx + window_size + 1)
            local_indices.extend(range(start, end))
        local_indices = np.unique(local_indices)

        local_pitches = pitch_curve[local_indices]
        local_pitches = local_pitches[~np.isnan(local_pitches)]

        # Run KS test
        if len(local_pitches) > 0 and len(global_pitches) > 0:
            stat, p_value = ks_2samp(local_pitches, global_pitches)
        else:
            stat, p_value = np.nan, np.nan

        results.append({
            "ks_stat": stat,
            "p_value": p_value,
            "n_local": len(local_pitches),
            "n_global": len(global_pitches)
        })

    return results


stats = {}
for raga in ragas:
    
    print(f'{raga}')
    tracks = metadata[metadata['Raga']==raga]['display_name'].values

    all_raw_hist = []
    all_weighted_hist = []
    
    pitch_curves = []
    segmentation_lists = []
    for t in tracks:

        if not t in pitch_tracks:
            continue

        pitch_curves.append(pitch_tracks[t][:,1])
        segmentation_lists.append(set(start_times))

    stats[raga] = compare_many_pitch_distributions(pitch_curves, segmentation_lists, window_size=70)


# plot violins
