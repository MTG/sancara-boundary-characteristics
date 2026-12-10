import tqdm
import math
import pandas as pd
import numpy as np
import os
import yaml
import numpy as np
import matplotlib.pyplot as plt
import scienceplots
plt.style.use('science')
import numpy as np
import pickle
import sklearn
import numpy as np
from scipy.signal import savgol_filter
import csv
from datetime import timedelta
import pympi
from scipy.interpolate import UnivariateSpline
from scipy.signal import find_peaks
from kneed import KneeLocator
import unicodedata
import librosa
from scipy.stats import ttest_ind, chi2_contingency
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from scipy.stats import entropy, ks_2samp, gaussian_kde
from scipy.stats import wilcoxon

def load_yaml(file_path):
    with open(file_path, 'r') as file:
        return yaml.safe_load(file)

def load_svl(file_path):
    with open(file_path, 'r', encoding='utf-8') as file:
        return xmltodict.parse(file.read())

class PreserveListLoader(yaml.SafeLoader):
    pass

def construct_mapping(loader, node, deep=False):
    # Returns a list of (key, value) pairs instead of a dict
    return [(loader.construct_scalar(key), loader.construct_object(value)) for key, value in node.value]

PreserveListLoader.add_constructor(
    yaml.resolver.BaseResolver.DEFAULT_MAPPING_TAG,
    construct_mapping
)

def load_ordered_yaml(path):
    """Load a YAML file preserving order and duplicate keys."""
    with open(path, 'r') as f:
        return yaml.load(f, Loader=PreserveListLoader)


def flatten_list(nested_list):
    result = []
    for item in nested_list:
        if isinstance(item, list):
            result.extend(flatten_list(item))  # recursive flatten
        else:
            result.append(item)
    return result



def flatten_notation_sections(notation_dict):
    """Flattens nested structure into [(section, cycle_notation)]"""
    flat = []
    for section, content in notation_dict.items():
        if section in {'title', 'mbid', 'moorchanas'}:
            continue
        for cycle in content:
            flat.append((section, cycle))
    return flat



def write_annotations_to_csv(annotations, sample_rate, path):
    """
    Writes annotations to a CSV with the following columns:
    Tier, Begin time, End time, Duration, Annotation

    Parameters:
    annotations (list of tuples): Each tuple contains (sample_number, annotation_string)
    sample_rate (int): The sample rate of the audio
    path (str): The path to save the CSV
    """

    def format_time(seconds):
        return str(timedelta(seconds=seconds))[:-3].zfill(12)

    with open(path, mode='w', newline='', encoding='utf-8') as csvfile:
        writer = csv.writer(csvfile, delimiter='\t')
        writer.writerow(["Tier", "Begin time", "End time", "Duration", "Annotation"])

        for i in range(len(annotations)):
            sample1, sample2, annotation = annotations[i]
            begin_sample = int(sample1)
            end_sample = int(sample2)
            begin_time = begin_sample / sample_rate
            end_time = end_sample / sample_rate

            duration = end_time - begin_time

            writer.writerow([
                "annotation",
                format_time(begin_time),
                format_time(end_time),
                f"{duration:.3f}",
                annotation
            ])

def chunker(seq, size):
    return (seq[pos:pos + size] for pos in range(0, len(seq), size))


def split_annotations(annotations_list, sample_rate=44100):
    from statistics import mean

    split_rows = []
    prev_durations = []

    for i, (sample_str, beat, labels) in enumerate(annotations_list):
        start_sample = int(sample_str)

        # Determine the end sample
        if i + 1 < len(annotations_list):
            next_sample = int(annotations_list[i + 1][0])
            if len(prev_durations) >= 4 and next_sample - start_sample > 2 * mean(prev_durations[-4:]):
                duration_samples = int(mean(prev_durations[-4:]))
                end_sample = start_sample + duration_samples
            else:
                end_sample = next_sample
        else:
            # For the last entry, just estimate a small duration (0.1s)
            end_sample = start_sample + int(0.1 * sample_rate)

        duration_samples = end_sample - start_sample
        num_labels = len(labels)
        label_duration = duration_samples // num_labels

        # Generate new entries
        for j, label in enumerate(labels):
            seg_start = start_sample + j * label_duration
            seg_end = seg_start + label_duration
            split_rows.append((seg_start, seg_end, beat, label))

        prev_durations.append(duration_samples)

    return split_rows


def merge_persistent_labels(annotations_list):
    merged = []

    for start, end, beat, label in annotations_list:
        if label == ',':
            if not merged:
                raise ValueError("Comma at the beginning of list has no label to persist.")
            # Extend the end of the last label
            prev_start, _, prev_beat, prev_label = merged[-1]
            merged[-1] = (prev_start, end, prev_beat, prev_label)
        else:
            merged.append((start, end, beat, label))

    return merged


def cpath(*args):
    """
    Wrapper around os.path.join, create path concatenating args and
    if the containing directories do not exist, create them.
    """
    path = os.path.join(*args)
    create_if_not_exists(path)
    return path


def create_if_not_exists(path):
    """
    If the directory at <path> does not exist, create it empty
    """
    directory = os.path.dirname(path)
    # Do not try and create directory if path is just a filename
    if (not os.path.exists(directory)) and (directory != ''):
        os.makedirs(directory)


def find_file_with_substring(directory, substring):
    """
    Search for a file containing the given substring in its name within a directory and subdirectories.
    
    Args:
        directory (str): The directory to search in.
        substring (str): The substring to look for in the filenames.

    Returns:
        str: The full path to the first matching file, or None if not found.
    """
    for root, _, files in os.walk(directory):
        for file in files:
            if substring in file:
                return os.path.join(root, file)
    return None



def write_pitch_track(pitch_track, path, sep='\t'):
    """
    Write pitch contour to tsv at <path>
    """
    with open(path,'w') as file:
        for t, p in pitch_track:
            file.write(f"{t}{sep}{p}")
            file.write('\n')

def load_pitch_track(path, delim='\t'):
    """
    load pitch contour from tsv at <path>

    :param path: path to load pitch contour from
    :type path: str

    :return: Two numpy arrays of time and pitch values
    :rtype: tuple(numpy.array, numpy.array)
    """
    pitch_track = []
    with open(path) as fd:
        rd = csv.reader(fd, delimiter=delim, quotechar='"')
        next(rd)
        for t, p in rd:
            pitch_track.append([float(t),float(p)])

    return np.array(pitch_track)




def smooth_pitch_curve(time_series, pitch_series, smoothing_factor=0.6, min_points=4):
    """
    Smooth a quantized pitch time series in contiguous chunks using cubic splines,
    while handling None/NaN values and maintaining critical features. The data is 
    normalized to the range 0-1 before smoothing, and rescaled back to its original 
    range afterward.
    
    Parameters:
    time_series (array-like): Time values corresponding to the pitch.
    pitch_series (array-like): Quantized pitch values that need smoothing.
    smoothing_factor (float): Smoothing factor for the spline. Lower values = less smoothing.
    min_points (int): Minimum number of data points required to apply spline smoothing.
    
    Returns:
    smoothed_pitch (array-like): Smoothed pitch values over the entire time series.
    """
    # Convert input series to numpy arrays and handle None or NaN using pd.isna()
    time_series = np.array(time_series, dtype=float)
    pitch_series = np.array(pitch_series, dtype=float)

    # Initialize the result array with NaN values
    smoothed_pitch = np.full_like(pitch_series, np.nan)

    # Create a mask to filter out None/NaN values
    valid_mask = ~pd.isna(time_series) & ~pd.isna(pitch_series)

    # Find the indices of valid (non-NaN) data
    valid_indices = np.where(valid_mask)[0]

    if len(valid_indices) == 0:
        # If no valid data, return all NaNs
        return smoothed_pitch

    # Identify contiguous chunks of valid data
    contiguous_chunks = np.split(valid_indices, np.where(np.diff(valid_indices) > 1)[0] + 1)

    for chunk in contiguous_chunks:
        if len(chunk) >= min_points:  # Only process chunks with enough points
            time_chunk = time_series[chunk]
            pitch_chunk = pitch_series[chunk]

            # Normalize pitch_chunk to the range [0, 1]
            pitch_min = np.min(pitch_chunk)
            pitch_max = np.max(pitch_chunk)
            normalized_pitch_chunk = (pitch_chunk - pitch_min) / (pitch_max - pitch_min)

            # Apply smoothing to the normalized data
            spline_func = UnivariateSpline(time_chunk, normalized_pitch_chunk, s=smoothing_factor)
            smoothed_normalized_pitch = spline_func(time_chunk)

            # Rescale smoothed data back to the original range
            smoothed_pitch[chunk] = smoothed_normalized_pitch * (pitch_max - pitch_min) + pitch_min

        elif len(chunk) > 1:
            # If a chunk has fewer than min_points but more than 1, apply linear interpolation
            time_chunk = time_series[chunk]
            pitch_chunk = pitch_series[chunk]
            smoothed_pitch[chunk] = np.interp(time_chunk, time_chunk, pitch_chunk)

    return smoothed_pitch


def pitch_seq_to_cents(pseq, tonic):
    """
    Convert sequence of pitch values to sequence of 
    cents above <tonic> values
            
    :param pseq: Array of pitch values in Hz
    :type pseq: np.array
    :param tonic: Tonic value in Hz
    :type tonic: float

    :return: Sequence of original pitch value in cents above <tonic>
    :rtype: np.array
    """
    return np.vectorize(lambda y: pitch_to_cents(y, tonic))(pseq)


def pitch_to_cents(p, tonic):
    """
    Convert pitch value, <p> to cents above <tonic>.

    :param p: Pitch value in Hz
    :type p: float
    :param tonic: Tonic value in Hz
    :type tonic: float

    :return: Pitch value, <p> in cents above <tonic>
    :rtype: float
    """
    return 1200*math.log(p/tonic, 2) if p else None


def detect_events(ts, prom=70, elbow_prom=0.04, with_knees=False):
    ts = np.asarray(ts, dtype=float)
    binary_events = np.zeros_like(ts, dtype=int)
    n = len(ts)

    # Split into non-NaN chunks
    isnan = np.isnan(ts)
    start = 0

    while start < n:
        # Skip NaNs
        while start < n and isnan[start]:
            start += 1
        if start >= n:
            break

        end = start
        while end < n and not isnan[end]:
            end += 1

        # Process chunk ts[start:end]
        chunk = ts[start:end]
        chunk_len = end - start
        if chunk_len < 2:
            start = end
            continue

        # --- Apply change point detection ---
        cp = get_change_points(chunk, prom)
        cp += [0, chunk_len - 1]  # Add start and end of chunk as change points
        cp = np.unique(cp)

        # --- Apply elbow/knee detection ---
        # Use None for NaN chunks so find_elbows_knees works
        padded_data = [None] * start + list(chunk) + [None] * (n - end)
        ek = [] if not with_knees else find_elbows_knees(padded_data, prominence=elbow_prom)

        # Combine and mark in binary output
        all_indices = set(cp).union(set(ek))
        for idx in all_indices:
            global_idx = start + idx
            if 0 <= global_idx < n:
                binary_events[global_idx] = 1

        start = end

    return binary_events

def get_change_points(samp, prom, height=None):
    
    peaks = find_peaks(samp, prominence=prom, height=height)[0]
    troughs = find_peaks(-samp, prominence=prom, height=height)[0]

    pat = np.concatenate([peaks, troughs])

    return list(sorted(set(pat)))


def find_elbows_knees(data, prominence=0.04):
    # Prepare to collect results
    all_peaks = []
    
    # Initialize variables for tracking the start of each chunk
    start_index = 0
    
    while start_index < len(data):
        # Find the first non-None value
        while start_index < len(data) and data[start_index] is None:
            start_index += 1

        if start_index >= len(data):
            break

        # Find the next None value (end of the current chunk)
        end_index = start_index
        while end_index < len(data) and data[end_index] is not None:
            end_index += 1

        # Extract the current chunk
        chunk = data[start_index:end_index]

        # Calculate indices for the chunk
        x = np.arange(len(chunk))
        y = np.array(chunk, dtype=float)

        # Calculate curvature
        curv = curvature(x, y)
        
        if not len(curv)==0:
            # Find peaks in the curvature which correspond to elbows/knees
            peaks, _ = find_peaks(curv, prominence=prominence)

            # Adjust the peaks to the original indices
            adjusted_peaks = peaks + start_index

            # Append the adjusted peaks to the result
            all_peaks.extend(adjusted_peaks)

        # Move to the next chunk
        start_index = end_index

    return sorted(set(all_peaks))



def curvature(x, y):
    # Calculate the first derivatives
    if len(x)<2:
        return []
    dx = np.gradient(x)
    dy = np.gradient(y)

    # Calculate the second derivatives
    ddx = np.gradient(dx)
    ddy = np.gradient(dy)

    # Compute the curvature using the formula
    curvature = np.abs(ddx * dy - dx * ddy) / (dx**2 + dy**2)**1.5
    return curvature


def plot_pitch_and_markers(pitch_ts, marker_ts, t1, t2, path):
    """
    Plots pitch values and binary markers between time t1 and t2 and saves the figure.

    :param pitch_ts: 2D np.array with columns [time, pitch]
    :param marker_ts: 2D np.array with columns [time, marker] (binary 0/1)
    :param t1: Start time (in seconds)
    :param t2: End time (in seconds)
    :param path: File path to save the figure (e.g., 'output.png')
    """
    # Filter data in the time window
    pitch_mask = (pitch_ts[:, 0] >= t1) & (pitch_ts[:, 0] <= t2)
    marker_mask = (marker_ts[:, 0] >= t1) & (marker_ts[:, 0] <= t2)

    time_pitch = pitch_ts[pitch_mask, 0]
    pitch_values = pitch_ts[pitch_mask, 1]

    marker_times = marker_ts[marker_mask, 0]
    marker_flags = marker_ts[marker_mask, 1]

    # Plot
    plt.figure(figsize=(10, 4))
    plt.plot(time_pitch, pitch_values, label='Pitch (Hz)', color='blue')

    # Overlay markers where value == 1
    marker_on = marker_times[marker_flags == 1]
    marker_y = np.interp(marker_on, time_pitch, pitch_values, left=np.nan, right=np.nan)

    plt.scatter(marker_on, marker_y, color='red', label='Marker', zorder=5)

    plt.xlabel('Time (s)')
    plt.ylabel('Pitch (Hz)')
    plt.title(f'Pitch and Markers from {t1}s to {t2}s')
    plt.legend()
    plt.grid(True)
    plt.tight_layout()
    plt.savefig(path)
    plt.close()




def interpolate_below_length(arr, val, gap):
    """
    Interpolate gaps of value, <val> of 
    length equal to or shorter than <gap> in <arr>
    
    :param arr: Array to interpolate
    :type arr: np.array
    :param val: Value expected in gaps to interpolate
    :type val: number
    :param gap: Maximum gap length to interpolate, gaps of <val> longer than <g> will not be interpolated
    :type gap: number

    :return: interpolated array
    :rtype: np.array
    """
    s = np.copy(arr)
    is_zero = s == val
    cumsum = np.cumsum(is_zero).astype('float')
    diff = np.zeros_like(s)
    diff[~is_zero] = np.diff(cumsum[~is_zero], prepend=0)
    for i,d in enumerate(diff):
        if d <= gap:
            s[int(i-d):i] = np.nan
    interp = pd.Series(s).interpolate(method='linear', axis=0)\
                         .ffill()\
                         .bfill()\
                         .values
    return interp


def midi_to_onset_tsv(midi_path, timestep, output_path):
    # Load the MIDI file
    midi_data = pretty_midi.PrettyMIDI(midi_path)

    # Collect all note onsets (assuming monophonic MIDI, so just one instrument)
    onsets = []
    for instrument in midi_data.instruments:
        if not instrument.is_drum:
            onsets.extend([note.start for note in instrument.notes])
    
    # Remove duplicates and sort
    onsets = sorted(set(onsets))

    # Determine the length of the time series (up to the end of the last note)
    end_time = midi_data.get_end_time()
    time_points = np.arange(0, end_time + timestep, timestep)

    # Create marker array (0s)
    markers = np.zeros(len(time_points), dtype=int)

    # Mark the onset times
    onset_indices = np.searchsorted(time_points, onsets, side='left')
    markers[onset_indices] = 1

    # Stack time and markers and save as TSV
    result = np.column_stack((time_points, markers))
    np.savetxt(output_path, result, delimiter='\t', fmt=['%.6f', '%d'])


def combine_binary_timeseries(ts1, ts2, timestep):
    """
    Combine two binary marker time series into one with a uniform timestep.
    
    Parameters:
    - ts1, ts2: numpy arrays of shape (n, 2), where the first column is time and second is binary marker.
    - timestep: float, the desired uniform timestep for the output time series.

    Returns:
    - combined_ts: numpy array of shape (m, 2) with uniform time column and combined binary marker.
    """
    # Get the range of time to cover both series
    start_time = min(ts1[0, 0], ts2[0, 0])
    end_time = max(ts1[-1, 0], ts2[-1, 0])
    
    # Create a uniform time base
    uniform_time = np.arange(start_time, end_time + timestep, timestep)

    # Interpolate both time series to the uniform time base
    interp_ts1 = np.interp(uniform_time, ts1[:, 0], ts1[:, 1])
    interp_ts2 = np.interp(uniform_time, ts2[:, 0], ts2[:, 1])

    # Convert interpolated values to binary (>= 0.5 considered 1)
    binary_ts1 = (interp_ts1 >= 0.5).astype(int)
    binary_ts2 = (interp_ts2 >= 0.5).astype(int)

    # Combine markers: 1 if either is 1
    combined_marker = np.maximum(binary_ts1, binary_ts2)

    # Combine with uniform time
    combined_ts = np.column_stack((uniform_time, combined_marker))
    return combined_ts


def adjust_annotations_to_markers(annotations, time_series, sample_rate, tolerance=0.05):
    """
    Adjusts annotation start/end times to align with binary marker times (within tolerance).

    Parameters:
    - annotations: List of tuples (start_sample, end_sample, label)
    - time_series: np.ndarray with shape (N, 2), where [:,0] is time in seconds and [:,1] is binary marker (0 or 1)
    - sample_rate: Sample rate of the audio
    - tolerance: Max allowed time (in seconds) between annotation boundary and marker to allow snapping

    Returns:
    - List of adjusted annotations in (start_sample, end_sample, label)
    """
    # Extract marker times (where binary marker == 1)
    marker_times = time_series[time_series[:, 1] == 1, 0]

    def snap_to_marker(time_sec):
        """Find the closest marker within tolerance (in seconds). Return original if none within tolerance."""
        diffs = np.abs(marker_times - time_sec)
        min_diff_idx = np.argmin(diffs)
        if diffs[min_diff_idx] <= tolerance:
            return marker_times[min_diff_idx]
        return time_sec

    adjusted = []
    for i, (start_samp, end_samp, label) in enumerate(annotations):
        # Convert to seconds
        start_sec = start_samp / sample_rate
        end_sec = end_samp / sample_rate

        # Determine whether to snap start
        if i > 0 and start_samp == annotations[i - 1][1]:
            # Must stay aligned to previous end (preserve boundary)
            adj_start_sec = adjusted[-1][1] / sample_rate
        else:
            adj_start_sec = snap_to_marker(start_sec)

        # Snap end time
        adj_end_sec = snap_to_marker(end_sec)

        # Convert back to samples
        adj_start_samp = int(round(adj_start_sec * sample_rate))
        adj_end_samp = int(round(adj_end_sec * sample_rate))

        adjusted.append((adj_start_samp, adj_end_samp, label))

    return adjusted


def time_to_seconds(t):
    """Convert time string to seconds. Supports 'HH:MM:SS.xxx' and 'MM:SS.xxx'."""
    parts = t.split(':')
    if len(parts) == 3:
        h, m, s = parts
    elif len(parts) == 2:
        h = 0
        m, s = parts
    else:
        raise ValueError(f"Unrecognized time format: {t}")
    return int(h) * 3600 + int(m) * 60 + float(s)


def get_svaras(annotations, pitch_array, performance, raga, thresh=0.01):
    """
    For each annotation, isolate the corresponding pitch track segment and return:
    - (preceding_segment, label)
    - (current_segment, label)
    - (succeeding_segment, label)
    - index in DataFrame
    - start time in seconds
    - end time in seconds
    """
    # Convert Begin time and End time to seconds
    annotations = annotations.copy()
    annotations['BeginSeconds'] = annotations['Begin time'].apply(time_to_seconds)
    annotations['EndSeconds'] = annotations['End time'].apply(time_to_seconds)

    # Sort by start time
    annotations = annotations.sort_values(by='BeginSeconds').reset_index(drop=True)

    results = []

    for i, row in annotations.iterrows():
        start = row['BeginSeconds']
        end = row['EndSeconds']
        label = row['Annotation']

        # Get current annotation pitch segment
        current_mask = (pitch_array[:, 0] >= start) & (pitch_array[:, 0] <= end)
        current_segment = pitch_array[current_mask]

        # Preceding segment
        if i > 0:
            prev_end = annotations.loc[i - 1, 'EndSeconds']
            if start - prev_end <= thresh:
                prev_start = annotations.loc[i - 1, 'BeginSeconds']
                prev_label = annotations.loc[i - 1, 'Annotation']
                prev_mask = (pitch_array[:, 0] >= prev_start) & (pitch_array[:, 0] <= prev_end)
                preceding_segment = pitch_array[prev_mask]
                preceding = (preceding_segment, prev_label)
            else:
                preceding = (None, None)
        else:
            preceding = (None, None)

        # Succeeding segment
        if i < len(annotations) - 1:
            next_start = annotations.loc[i + 1, 'BeginSeconds']
            if next_start - end <= thresh:
                next_end = annotations.loc[i + 1, 'EndSeconds']
                next_label = annotations.loc[i + 1, 'Annotation']
                next_mask = (pitch_array[:, 0] >= next_start) & (pitch_array[:, 0] <= next_end)
                succeeding_segment = pitch_array[next_mask]
                succeeding = (succeeding_segment, next_label)
            else:
                succeeding = (None, None)
        else:
            succeeding = (None, None)

        this_dict = {
            "prec":preceding, 
            "curr":(current_segment, label),
            "succ":succeeding,
            "index":i, 
            "performance":performance, 
            "raga":raga, 
            "start":start, 
            "end":end
        }
        results.append(this_dict)

    return results


def plot_segmented_time_series(ts1, ts2, ts3, labels, output_file):
    """
    Plots up to three time series on a single plot.
    The first and third are grey, the second is orange.
    Vertical dashed lines separate the segments.
    Skips any segment that is (None, None).
    
    Args:
        ts1, ts2, ts3: numpy arrays of shape (n, 2) or (None, None)
        labels: list or tuple of three strings, one for each segment
        output_file: path to save the figure (e.g., 'output.png')
    """
    fig, ax = plt.subplots(figsize=(10, 4))

    segments = [(ts1, 'grey', labels[0]), 
                (ts2, 'orange', labels[1]), 
                (ts3, 'grey', labels[2])]
    
    previous_end = None
    ymax = float('-inf')
    x_mids = []
    text_labels = []

    for ts, color, label in segments:
        if ts is None:
            continue

        ts = np.array(ts)
        ax.plot(ts[:, 0], ts[:, 1], color=color)

        # Vertical line at segment start (except first)
        if previous_end is not None:
            ax.axvline(x=ts[0, 0], color='black', linestyle='--')

        # For label positioning
        mid_x = (ts[0, 0] + ts[-1, 0]) / 2
        x_mids.append(mid_x)
        text_labels.append(label)

        # Track max y for text label height
        ymax = max(ymax, np.max(ts[:, 1]))

        previous_end = ts[-1, 0]

    # Add labels above each segment
    ytext = ymax - 0.05 * abs(ymax) if ymax != float('-inf') else 1
    for mid, label in zip(x_mids, text_labels):
        ax.text(mid, ytext, label, ha='center', va='bottom')

    # Formatting
    ax.set_xlabel("Time")
    ax.set_ylabel("Pitch")
    ax.set_title("Segmented Time Series")
    ax.grid(True)

    plt.tight_layout()
    plt.savefig(output_file)
    plt.close()


def trim_nans(arr):
    """
    Remove leading and trailing NaNs from a 1D NumPy array.
    
    Parameters:
        arr (np.ndarray): Input 1D array with possible NaNs.
        
    Returns:
        np.ndarray: Array with leading and trailing NaNs removed.
    """
    if not isinstance(arr, np.ndarray):
        arr = np.array(arr)

    if arr.ndim != 1:
        raise ValueError("Input must be a 1D array.")

    mask = ~np.isnan(arr)
    if not np.any(mask):  # all values are NaN
        return np.array([])

    start = np.argmax(mask)
    end = len(arr) - np.argmax(mask[::-1])
    return arr[start:end]



def create_distance_dict(df):
    
    distance_dict = {}
    
    for i, (i1,i2,slope,deriv) in df.iterrows():
    
        i1 = int(i1)
        i2 = int(i2)
    
        if i1 not in distance_dict:
            distance_dict[i1] = {}

        distance_dict[i1][i2] = (slope,deriv)
    
    return distance_dict


def get_clustering(distance_dict, unique_ix, normalise=False, kwargs={}):
    
    X = np.empty((len(unique_ix), len(unique_ix)))
    X[:] = np.nan
    for i,d in distance_dict.items():
        for j,dist in d.items():
            ixi = unique_ix.index(i)
            ixj = unique_ix.index(j)
            X[ixi,ixj] = dist[0]
            X[ixj,ixi] = dist[0]
    
    np.fill_diagonal(X, 0)

    if normalise:
        X = sklearn.preprocessing.normalize(X)

    clus_labels = dbscan_precomp(X, **kwargs)

    return clus_labels


def dbscan_precomp(X, min_samples=None, min_cluster_size=5, cluster_selection_method='eom', cluster_selection_epsilon=0, alpha=1.0):

    # Define HDBSCAN with 'precomputed' metric
    hdbscan_clusterer = hdbscan.HDBSCAN(
        metric='precomputed',
        min_samples=min_samples,
        min_cluster_size=int(min_cluster_size),
        cluster_selection_method='eom', 
        cluster_selection_epsilon=float(cluster_selection_epsilon),
        alpha=float(alpha)
    )

    # Fit the model
    cluster_labels = hdbscan_clusterer.fit_predict(X)

    return cluster_labels


def load_pkl(path):
    file = open(path,'rb')
    return pickle.load(file)


def smooth_with_savgol_chunks(x, window_length=7, polyorder=2):
    """
    Apply Savitzky-Golay filter to contiguous non-NaN chunks of a 1D NumPy array.
    
    Parameters:
    - x: 1D numpy array with possible np.nan values
    - window_length: Length of the filter window (must be odd and >= polyorder+2)
    - polyorder: Polynomial order for the Savitzky-Golay filter
    
    Returns:
    - A new numpy array with the same shape as x, smoothed where possible
    """
    x = np.asarray(x)
    smoothed = np.full_like(x, np.nan)

    isnan = np.isnan(x)
    not_nan_idxs = np.where(~isnan)[0]

    if len(not_nan_idxs) == 0:
        return smoothed

    # Identify contiguous blocks
    breaks = np.where(np.diff(not_nan_idxs) > 1)[0]
    chunk_starts = np.insert(not_nan_idxs[breaks + 1], 0, not_nan_idxs[0])
    chunk_ends = np.append(not_nan_idxs[breaks], not_nan_idxs[-1])

    for start, end in zip(chunk_starts, chunk_ends):
        segment = x[start:end+1]
        seg_len = len(segment)
        # Adjust window_length if necessary
        win_len = min(window_length, seg_len if seg_len % 2 == 1 else seg_len - 1)
        if win_len < polyorder + 2:
            continue  # skip short segments that can't be smoothed
        smoothed[start:end+1] = savgol_filter(segment, window_length=win_len, polyorder=polyorder)

    return smoothed


def write_pkl(o, path):
    create_if_not_exists(path)
    with open(path, 'wb') as f:
        pickle.dump(o, f, pickle.HIGHEST_PROTOCOL)


def load_eaf_to_dataframe(eaf_path):
    """
    Load an ELAN .eaf file into a pandas DataFrame.
    
    Parameters:
        eaf_path (str): Path to the .eaf file.
    
    Returns:
        pd.DataFrame: DataFrame containing tier, annotation, start, and end time.
    """
    eaf = pympi.Elan.Eaf(eaf_path)
    
    rows = []
    for tier_name in eaf.get_tier_names():
        for annotation in eaf.get_annotation_data_for_tier(tier_name):
            start_time, end_time, value = annotation
            rows.append({
                'tier': tier_name,
                'start_time': start_time,
                'end_time': end_time,
                'value': value
            })
    
    return pd.DataFrame(rows)

def walk_dir(directory, ext=None):
    """
    Recursively walk through a directory and return full paths of all files.
    
    Parameters:
        directory (str): Path to the directory.
        ext (list, optional): List of file extensions to include (e.g., ['.eaf', '.txt']).
                              If None, all files are returned.
                              
    Returns:
        list: List of full file paths.
    """
    result = []
    for root, _, files in os.walk(directory):
        for file in files:
            if ext is None or os.path.splitext(file)[1].lower() in ext:
                result.append(os.path.join(root, file))
    return result

def remove_diacritics(text):
    """
    Remove diacritics (accents, etc.) from a Unicode string.
    
    Parameters:
        text (str): Input string.
    
    Returns:
        str: Normalized string without diacritics.
    """
    normalized = unicodedata.normalize('NFKD', text)
    return ''.join(c for c in normalized if not unicodedata.combining(c))


def get_change_points(samp, prom, height=None):
    
    peaks = find_peaks(samp, prominence=prom, height=height)[0]
    troughs = find_peaks(-samp, prominence=prom, height=height)[0]

    pat = np.concatenate([peaks, troughs])

    return list(sorted(set(pat)))


def is_stable(seq, max_var):
    mu = np.nanmean(seq)
    maximum = np.nanmax(seq)
    minimum = np.nanmin(seq)
    if (maximum < mu + max_var) and (minimum > mu - max_var):
        return 1
    else:
        return 0


def detect_stable_regions(pitch_series: np.ndarray, min_len: float, var: float) -> np.ndarray:
    """
    Detect stable pitch regions in a (time, pitch) array, ignoring NaNs (silences).
    
    Parameters:
    - pitch_series: numpy array of shape (N, 2), with columns [time, pitch]
    - min_len: minimum duration (in seconds) to be considered a stable region
    - var: maximum allowed pitch variation within a stable region
    
    Returns:
    - result: numpy array of shape (N, 2), with columns [time, is_stable]
    """
    time = pitch_series[:, 0]
    pitch = pitch_series[:, 1]
    is_stable = np.zeros_like(pitch, dtype=int)

    # Determine timestep (assumes uniform)
    dt = np.median(np.diff(time))
    min_pts = int(np.ceil(min_len / dt))

    N = len(pitch)
    start = 0

    while start < N:
        # Skip NaNs (silence)
        if np.isnan(pitch[start]):
            start += 1
            continue

        end = start + 1
        while end < N:
            window = pitch[start:end+1]
            if np.any(np.isnan(window)):
                break  # silence breaks region
            if np.max(window) - np.min(window) > var:
                break  # variation too large
            end += 1

        region_len = end - start
        if region_len >= min_pts:
            is_stable[start:end] = 1
            start = end  # skip ahead past stable region
        else:
            start += 1  # try next point

    return np.column_stack((time, is_stable))


#def extract_loudness_flux_old(audio: np.ndarray, sr: int, time_interval: float, window_size: int = 2048) -> tuple:
#    """
#    Extract perceptual loudness (in dB) and z-normalized spectral flux at fixed time intervals.

#    Parameters:
#    - audio: 1D numpy array of the waveform
#    - sr: Sampling rate of the audio (e.g., 44100)
#    - time_interval: Spacing between measurements in seconds (e.g., 0.01)
#    - window_size: Window size for STFT (default: 2048)

#    Returns:
#    - loudness_series: (N, 2) array with columns [time, loudness_db]
#    - flux_series: (N, 2) array with columns [time, spectral_flux_zscore]
#    """

#    hop_length = int(np.round(sr * time_interval))

#    # --- STFT ---
#    rms = librosa.feature.rms(y=audio, frame_length=window_size, hop_length=hop_length, center=False)[0]
#    rms = (rms - np.mean(rms)) / np.std(rms)
#    delta_rms = np.diff(rms, prepend=rms[0])

#    power = np.abs(librosa.stft(audio, n_fft=window_size, hop_length=hop_length, center=False)) ** 2

#    # --- Loudness (your method, in dB) ---
#    #perceptual = librosa.perceptual_weighting(S, freqs=librosa.fft_frequencies(sr=sr), ref=np.max)
#    #loudness = perceptual.mean(axis=0)
#    #loudness = (loudness - np.mean(loudness)) / np.std(loudness)

#    # --- Spectral Flux ---
#    spectral_flux = np.sqrt(np.sum(np.diff(power, axis=1, prepend=0)**2, axis=0))

#    # --- Z-score normalization for spectral flux ---
#    if np.std(spectral_flux) > 0:
#        spectral_flux = (spectral_flux - np.mean(spectral_flux[120:])) / np.std(spectral_flux[:120]) # [:120] quick fix for this dataset - audios begin with a sharp click from clapperboard
#    else:
#        spectral_flux[:] = 0

#    # --- Time vector ---
#    num_frames = spectral_flux.shape[0]
#    times = librosa.frames_to_time(np.arange(num_frames), sr=sr, hop_length=hop_length)

    # --- Return as time series ---
#    loudness_series = np.column_stack((times[:len(delta_rms)], delta_rms))
#    flux_series = np.column_stack((times[:len(spectral_flux)], spectral_flux))

#    return loudness_series, flux_series


def extract_loudness_flux(audio: np.ndarray, sr: int, time_interval: float, window_size: int = 2048) -> tuple:
    """
    Extract perceptual loudness (in dB) and z-normalized spectral flux at fixed time intervals.

    Parameters:
    - audio: 1D numpy array of the waveform
    - sr: Sampling rate of the audio (e.g., 44100)
    - time_interval: Spacing between measurements in seconds (e.g., 0.01)
    - window_size: Window size for STFT (default: 2048)

    Returns:
    - loudness_series: (N, 2) array with columns [time, loudness_db]
    - flux_series: (N, 2) array with columns [time, spectral_flux_zscore]
    """

    hop_length = int(np.round(sr * time_interval))

    # --- STFT ---
    S = np.abs(librosa.stft(audio, n_fft=window_size, hop_length=hop_length, center=False))**2

    # --- Loudness in perceptual dB ---
    freqs = librosa.fft_frequencies(sr=sr, n_fft=window_size)
    perceptual = librosa.perceptual_weighting(S, freqs=freqs, ref=np.max)
    loudness_db = perceptual.mean(axis=0)  # Average across frequency bins

    # --- Spectral Flux ---
    power = S
    spectral_flux = np.sqrt(np.sum(np.diff(power, axis=1, prepend=0)**2, axis=0))

    # Z-score normalization for spectral flux
    if np.std(spectral_flux) > 0:
        spectral_flux = (spectral_flux - np.mean(spectral_flux[120:])) / np.std(spectral_flux[:120])
    else:
        spectral_flux[:] = 0

    # --- Time vector ---
    num_frames = loudness_db.shape[0]
    times = librosa.frames_to_time(np.arange(num_frames), sr=sr, hop_length=hop_length)

    # --- Return as time series ---
    loudness_series = np.column_stack((times, loudness_db))
    flux_series = np.column_stack((times[:len(spectral_flux)], spectral_flux))

    return loudness_series, flux_series


def time_to_seconds(time_str):
    m, s, ms = map(int, time_str.split(":"))
    return m * 60 + s + ms / 1000

def first_and_last_not_nan(arr):
    arr = np.asarray(arr)
    valid = ~np.isnan(arr)
    indices = np.where(valid)[0]

    return indices[0], indices[-1]

def analyze_real_vs_fake(df, feature):
    # Keep only finite values of the feature and non-null labels
    data = df[[feature, "real"]].dropna()
    data = data[np.isfinite(data[feature])]

    real_vals = data[data["real"] == 1][feature]
    fake_vals = data[data["real"] == 0][feature]

    stat, p = ttest_ind(real_vals, fake_vals, equal_var=False)

    results = {
        "feature": feature,
        "real_mean": np.mean(real_vals),
        "fake_mean": np.mean(fake_vals),
        "real_std": np.std(real_vals),
        "fake_std": np.std(fake_vals),
        "test": "t-test",
        "statistic": stat,
        "p_value": p,
        "n_real": len(real_vals),
        "n_fake": len(fake_vals),
    }

    return results


def clean_and_invert_dict(d):
    """
    Converts a dict of {str: int} to {int: str}, stripping padded spaces
    from strings. If multiple keys map to the same int, their stripped
    versions are joined with '/'.
    """
    from collections import defaultdict

    result = defaultdict(list)
    for key, val in d.items():
        stripped_key = key.strip()
        result[val].append(stripped_key)
    
    # Join keys with '/' if there are duplicates
    return {k: '/'.join(v) for k, v in result.items()}


def wrapped_kde_linear(x, period=1200, bw=0.5, grid=512):
    """
    Linear KDE with wrap-around continuity and proper normalization.
    """
    x = np.asarray(x)

    # Tile data for continuity
    x_tiled = np.concatenate([x - period, x, x + period])

    kde = gaussian_kde(x_tiled, bw_method=bw)

    x_grid = np.linspace(0, period, grid)
    density = kde(x_grid)

    # Renormalize so integral over one period = 1
    density /= np.trapz(density, x_grid)

    return x_grid, density


import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from scipy.stats import gaussian_kde


def plot_real_fake(
    real_values,
    fake_values,
    path,
    raga='',
    feature_name='',
    xlim=(),
    label_dict=None,
    bw_method='pooled',      # 'pooled', float, or callable
    downsample=True,
    with_mean=True,
    with_ci=False,
    n_boot=200,
    random_state=0,
    bw_scale=0.5
):
    """
    Statistically sound KDE comparison for unequal sample sizes.

    Parameters
    ----------
    bw_method : 'pooled' | float | callable
        How to compute the KDE bandwidth.
    downsample : bool
        Downsample larger dataset to match smaller one.
    with_ci : bool
        Add bootstrap confidence intervals.
    """

    rng = np.random.default_rng(random_state)

    real_values = np.asarray(real_values)
    fake_values = np.asarray(fake_values)

    # ----------------------------
    # Optional downsampling
    # ----------------------------
    if downsample:
        n = min(len(real_values), len(fake_values))
        real_plot = rng.choice(real_values, size=n, replace=False)
        fake_plot = rng.choice(fake_values, size=n, replace=False)
    else:
        real_plot = real_values
        fake_plot = fake_values

    # ----------------------------
    # Shared bandwidth
    # ----------------------------
    if bw_method == 'pooled':
        pooled = np.concatenate([real_plot, fake_plot])
        bw = gaussian_kde(pooled).factor * bw_scale
    else:
        bw = bw_method

    kde_real = gaussian_kde(real_plot, bw_method=bw)
    kde_fake = gaussian_kde(fake_plot, bw_method=bw)

    # Evaluation grid
    xmin = min(real_plot.min(), fake_plot.min())
    xmax = max(real_plot.max(), fake_plot.max())
    x = np.linspace(xmin, xmax, 1000)

    y_real = kde_real(x)
    y_fake = kde_fake(x)

    # ----------------------------
    # Plot
    # ----------------------------
    plt.figure(figsize=(8, 3))

    plt.fill_between(x, y_real, color='darkgreen', alpha=0.05, label='Boundaries')
    plt.plot(x, y_real, color='darkgreen')

    plt.fill_between(x, y_fake, color='#CC5500', alpha=0.05, label='Raga')
    plt.plot(x, y_fake, color='#CC5500')

    # ----------------------------
    # Bootstrap confidence bands
    # ----------------------------
    if with_ci:
        def bootstrap_band(data, color):
            ys = []
            for _ in tqdm.tqdm(list(range(n_boot))):
                sample = rng.choice(data, size=len(data), replace=True)
                ys.append(gaussian_kde(sample, bw_method=bw)(x))
            lo, hi = np.percentile(ys, [5, 95], axis=0)
            plt.fill_between(x, lo, hi, color=color, alpha=0.15, linewidth=0)

        print("Bootstrapping real")
        bootstrap_band(real_plot, 'darkgreen')
        print("Bootstrapping fake")
        bootstrap_band(fake_plot, '#CC5500')

    # ----------------------------
    # Mean lines
    # ----------------------------
    if with_mean:
        plt.axvline(real_plot.mean(), color='darkgreen', linestyle='--', linewidth=1)
        plt.axvline(fake_plot.mean(), color='#CC5500', linestyle='--', linewidth=1)

    # ----------------------------
    # Axis formatting
    # ----------------------------
    if xlim:
        plt.xlim(xlim)

    if label_dict:
        current_xlim = plt.xlim()
        valid_ticks = sorted(k for k in label_dict if current_xlim[0] <= k <= current_xlim[1])
        if valid_ticks:
            plt.xticks(valid_ticks, [label_dict[k] for k in valid_ticks], rotation=90)
        plt.grid(axis='x', linestyle='--', linewidth=0.5, alpha=0.3)

    plt.ylabel('Density')

    if feature_name:
        name = feature_name.replace('_', ' ').capitalize()
        plt.title(f'{name} distribution for raga, {raga}')
        plt.xlabel(f'{name} (cents)')

    plt.legend()
    plt.tight_layout()
    plt.savefig(path)
    plt.close()

import numpy as np
import matplotlib.pyplot as plt
from scipy.stats import gaussian_kde
import tqdm
import scienceplots

plt.style.use('science')



def circular_shift(data, shift, period=1200):
    return (data - shift) % period

def circular_mean(data, period=1200):
    angles = 2 * np.pi * data / period
    mean_angle = np.angle(np.mean(np.exp(1j * angles)))
    return (mean_angle % (2 * np.pi)) * period / (2 * np.pi)

def circular_kde(data, period=1200, bw_method=None):
    # Extend data by ±period to handle boundary effects
    data_ext = np.concatenate([data - period, data, data + period])
    kde = gaussian_kde(data_ext, bw_method=bw_method)
    return kde


def plot_real_fake_pitch(
    real_values,
    fake_values,
    path,
    raga='',
    xlim=(0, 1200),
    label_dict=None,
    bw_method='pooled',
    tipe='start',
    n_boot=200,
    color1='darkgreen',
    color2='#CC5500',
    random_state=0,
    bw_scale=0.5,
    period=1200,
    align_peak=True
):
    rng = np.random.default_rng(random_state)
    
    n = min(len(real_values), len(fake_values))
    real_values = rng.choice(real_values, size=n, replace=False)
    fake_values = rng.choice(fake_values, size=n, replace=False)

    # Prepare data
    real_values = np.asarray(real_values) % period
    fake_values = np.asarray(fake_values) % period

    n = min(len(real_values), len(fake_values))
    real_plot = rng.choice(real_values, size=n, replace=False)
    fake_plot = rng.choice(fake_values, size=n, replace=False)

    # Shared bandwidth
    if bw_method == 'pooled':
        pooled = np.concatenate([real_plot, fake_plot])
        base_kde = gaussian_kde(pooled)
        bw = base_kde.factor * bw_scale
        bw_method_used = lambda _: bw
    else:
        bw_method_used = bw_method

    # Circular KDE helper
    def circular_kde(data):
        data_ext = np.concatenate([data - period, data, data + period])
        return gaussian_kde(data_ext, bw_method=bw_method_used)

    # Compute KDE normally
    kde_real = circular_kde(real_plot)
    kde_fake = circular_kde(fake_plot)

    x = np.linspace(0, period, 1000)
    y_real = kde_real(x) + kde_real(x - period) + kde_real(x + period)
    y_fake = kde_fake(x) + kde_fake(x - period) + kde_fake(x + period)

    # Correct left shift using circular mean
    def circular_mean_from_kde(x, y):
        angles = 2 * np.pi * x / period
        mean_angle = np.angle(np.sum(np.exp(1j*angles) * y))
        return (mean_angle % (2*np.pi)) * period / (2*np.pi)

    shift_real = 17#(period/2 - circular_mean_from_kde(x, y_real)) % period
    shift_fake = 17#(period/2 - circular_mean_from_kde(x, y_fake)) % period
    
    # Use average shift
    shift = (shift_real + shift_fake)/2

    # Rotate grid for plotting
    x = (x + shift) % period
    order = np.argsort(x)
    x = x[order]
    y_real = y_real[order]
    y_fake = y_fake[order]


    # Plot
    plt.figure(figsize=(8, 3))
    plt.fill_between(x, y_real, color=color1, alpha=0.05)
    plt.plot(x, y_real, color=color1, label='Onsets' if tipe == 'start' else 'Offsets')
    plt.fill_between(x, y_fake, color=color2, alpha=0.05)
    plt.plot(x, y_fake, color=color2, label='Raga')

    # Axis formatting
    if xlim:
        plt.xlim(xlim)

    if label_dict:
        current_xlim = plt.xlim()
        valid_ticks = sorted(k for k in label_dict if current_xlim[0] <= k <= current_xlim[1])
        if valid_ticks:
            plt.xticks(valid_ticks, [label_dict[k] for k in valid_ticks], fontsize=12)
        plt.grid(axis='x', linestyle='--', linewidth=0.5, alpha=0.3)
    
    
    plt.tick_params(axis='y', labelleft=False)
    
    plt.grid(axis='y', color='gray', linestyle='--', linewidth=0.5, alpha=0.3, which='both')

    plt.ylabel('Density', fontsize=14)
    plt.xlabel('Pitch in cents as svara positions', fontsize=14)

    if tipe=='start':
        tipe = 'sancara onsets'
    if tipe=='end':
        tipe = 'sancara offsets'
    if tipe=='both':
        tipe = 'sancara onsets and offsets'
    
    #plt.title(raga.capitalize()+f' {tipe}')
    plt.legend(fontsize=14)
    plt.tight_layout()
    plt.savefig(path, dpi=300)
    plt.close()



import numpy as np
import matplotlib.pyplot as plt
import tqdm


def plot_real_fake_hist(
    real_values,
    fake_values,
    path,
    raga='',
    feature_name='',
    xlim=(),
    label_dict=None,
    bins='fd',              # 'fd', 'scott', int, or array-like
    downsample=True,
    with_mean=True,
    with_ci=False,
    n_boot=200,
    random_state=0,
):
    """
    Statistically sound histogram comparison for unequal sample sizes.

    Parameters
    ----------
    bins : 'fd' | 'scott' | int | array-like
        Bin rule or explicit bins (Freedman–Diaconis recommended).
    downsample : bool
        Downsample larger dataset to match smaller one.
    with_ci : bool
        Add bootstrap confidence intervals on bin densities.
    """

    rng = np.random.default_rng(random_state)

    real_values = np.asarray(real_values)
    fake_values = np.asarray(fake_values)

    # ----------------------------
    # Optional downsampling
    # ----------------------------
    if downsample:
        n = min(len(real_values), len(fake_values))
        real_plot = rng.choice(real_values, size=n, replace=False)
        fake_plot = rng.choice(fake_values, size=n, replace=False)
    else:
        real_plot = real_values
        fake_plot = fake_values

    # ----------------------------
    # Shared bins from pooled data
    # ----------------------------
    pooled = np.concatenate([real_plot, fake_plot])
    bin_edges = np.histogram_bin_edges(pooled, bins=bins)

    # ----------------------------
    # Compute histograms (density!)
    # ----------------------------
    real_hist, _ = np.histogram(real_plot, bins=bin_edges, density=True)
    fake_hist, _ = np.histogram(fake_plot, bins=bin_edges, density=True)

    bin_centers = 0.5 * (bin_edges[:-1] + bin_edges[1:])
    bin_widths = np.diff(bin_edges)

    # ----------------------------
    # Plot
    # ----------------------------
    plt.figure(figsize=(8, 3))

    plt.bar(
        bin_centers,
        real_hist,
        width=bin_widths,
        color='darkgreen',
        alpha=0.35,
        label='Boundaries',
        align='center',
        edgecolor='none'
    )

    plt.bar(
        bin_centers,
        fake_hist,
        width=bin_widths,
        color='#CC5500',
        alpha=0.35,
        label='Raga',
        align='center',
        edgecolor='none'
    )

    # ----------------------------
    # Bootstrap confidence bands
    # ----------------------------
    if with_ci:
        def bootstrap_band(data, color):
            ys = []
            for _ in tqdm.tqdm(range(n_boot)):
                sample = rng.choice(data, size=len(data), replace=True)
                h, _ = np.histogram(sample, bins=bin_edges, density=True)
                ys.append(h)

            ys = np.asarray(ys)
            lo, hi = np.percentile(ys, [5, 95], axis=0)

            plt.fill_between(
                bin_centers,
                lo,
                hi,
                step='mid',
                color=color,
                alpha=0.25,
                linewidth=0
            )

        print("Bootstrapping real")
        bootstrap_band(real_plot, 'darkgreen')
        print("Bootstrapping fake")
        bootstrap_band(fake_plot, '#CC5500')

    # ----------------------------
    # Mean lines
    # ----------------------------
    if with_mean:
        plt.axvline(real_plot.mean(), color='darkgreen', linestyle='--', linewidth=1)
        plt.axvline(fake_plot.mean(), color='#CC5500', linestyle='--', linewidth=1)

    # ----------------------------
    # Axis formatting
    # ----------------------------
    if xlim:
        plt.xlim(xlim)

    if label_dict:
        current_xlim = plt.xlim()
        valid_ticks = sorted(k for k in label_dict if current_xlim[0] <= k <= current_xlim[1])
        if valid_ticks:
            plt.xticks(valid_ticks, [label_dict[k] for k in valid_ticks], rotation=90)
        plt.grid(axis='x', linestyle='--', linewidth=0.5, alpha=0.3)

    plt.ylabel('Density')

    if feature_name:
        name = feature_name.replace('_', ' ').capitalize()
        plt.title(f'{name} distribution for raga, {raga}')
        plt.xlabel(f'{name} (cents)')

    plt.legend()
    plt.tight_layout()
    plt.savefig(path)
    plt.close()


#def plot_real_fake(real_values, fake_values, path, raga='', feature_name='', xlim=(), label_dict=None, bw=0.5, with_mean=True):
#    # Example data (replace with your real data)
#    # Plotting
#    
#    plt.figure(figsize=(8, 3))

#    # KDE plots
#    sns.kdeplot(real_values, label='Boundaries', fill=True, color='darkgreen', alpha=0.05, bw_adjust=bw)
#    sns.kdeplot(fake_values, label='Raga', fill=True, color='#CC5500', alpha=0.05, bw_adjust=bw)

#    # Mean lines
#    if with_mean:
#        plt.axvline(np.mean(real_values), color='darkgreen', linestyle='--', label='Real Mean')
#        plt.axvline(np.mean(fake_values), color='#CC5500', linestyle='--', label='Fake Mean')

#    if xlim:
#        plt.xlim(xlim)

#    if label_dict:
#        current_xlim = plt.xlim()
#        valid_ticks = sorted(k for k in label_dict if current_xlim[0] <= k <= current_xlim[1])
#        if valid_ticks:
#            plt.xticks(valid_ticks, [label_dict[k] for k in valid_ticks], rotation=90)
#        plt.grid(axis='x', linestyle='--', linewidth=0.5, alpha=0.3)
#    
#    # Labels and legend
#    plt.ylabel('Density')
#    if feature_name:
#        parsed_feature_name = feature_name.replace('_',' ').capitalize()
#        plt.title(f'{parsed_feature_name} distribution for raga, {raga}')
#        plt.xlabel(f'{parsed_feature_name} (cents)')
#    plt.legend()

#    # Save to file
#    plt.tight_layout()
#    plt.savefig(path)
#    plt.close()  # Prevents it from displaying in notebooks or GUI


def kl_divergence(a, b, num_points=1000, epsilon=1e-10):
    """
    Compare two distributions using KDE:
    - Computes KL divergence between their KDE-estimated PDFs.
    - Performs the two-sample Kolmogorov–Smirnov (KS) test.

    Parameters:
    - a, b: 1D arrays of values
    - num_points: number of points for evaluating KDEs and KL divergence
    - epsilon: small value added to avoid log(0)

    Returns:
    - kl_ab: KL divergence D_KL(a || b)
    - kl_ba: KL divergence D_KL(b || a)
    - ks_stat: KS test statistic
    - ks_p: KS test p-value
    """

    # KDE estimation
    kde_a = gaussian_kde(a)
    kde_b = gaussian_kde(b)

    # Common evaluation grid
    x_min = min(np.min(a), np.min(b))
    x_max = max(np.max(a), np.max(b))
    x = np.linspace(x_min, x_max, num_points)

    # Evaluate the densities
    p = kde_a(x) + epsilon
    q = kde_b(x) + epsilon

    # Normalize (optional, but makes sure sum is 1)
    p /= np.sum(p)
    q /= np.sum(q)

    # Compute KL divergences
    kl_ab = entropy(p, q)  # D_KL(p || q)

    return kl_ab


def test_kl_significance(kl_values, baseline=0):
    """
    Test if KL divergence values are significantly greater than baseline (default 0).

    Parameters:
    - kl_values: list or numpy array of KL divergence values (e.g., kl_ab samples)
    - baseline: value to test against, default 0

    Returns:
    - stat: Wilcoxon test statistic
    - p_value: one-sided p-value (alternative: greater)
    """

    # Shift data by baseline to test median > baseline
    shifted = [k - baseline for k in kl_values]

    # Use Wilcoxon signed-rank test (alternative='greater' tests median > 0)
    stat, p_value = stat, p = mannwhitneyu(kl_real_real, kl_real_fake, alternative='two-sided')

    return stat, p_value




def balance_classes(df, class_col):
    # Separate classes
    class_counts = df[class_col].value_counts()
    min_class = class_counts.idxmin()
    min_count = class_counts.min()

    # Sample each class to the size of the minority class
    balanced_df = pd.concat([
        df[df[class_col] == c].sample(min_count, random_state=42)
        for c in class_counts.index
    ])

    return balanced_df.sample(frac=1, random_state=42).reset_index(drop=True) 


def get_samples(df, raga, feature, non_silence, t_shift_max=0.5, tipe='start', balance=True):
    if raga == 'all':
        this_df = df
    else:
        this_df = df[df['raga']==raga]
    
    if len(this_df)==0:
        return [], []

    real_df = this_df[this_df['type']!='fake']
    fake_df = this_df[this_df['type']=='fake']

    if balance:
        fake_df = fake_df.sample(len(real_df)) # sample equal amount of fake windows

    real = np.array([])
    for i,row in real_df.iterrows():
        track = row['track']
        t = row['t']
        window_size = row['window_size']
        vals = feature[track]
        ns = non_silence[track]

        timestep = vals[:,0][1]-vals[:,0][0]
        
        t1 = round((t-(window_size/2))/timestep)
        t2 = round((t+(window_size/2))/timestep)
        t_shift_thresh = t_shift_max/timestep
        t_shift = 0
        
        while any([t1 not in ns, t2 not in ns]) and t_shift < t_shift_thresh:

            if tipe == 'start':
                t1-=1
                t2-=1
            else:
                t1+=1
                t2+=1

            t_shift += 1
            
        ns = ns[np.where(ns<t2)]
        ns = ns[np.where(ns>=t1)]
        ns = ns[np.where(ns<len(vals))]


        vals_cut = vals[ns][:,1]

        real = np.append(real, vals_cut)

    fake = np.array([])
    for i,row in fake_df.iterrows():
        track = row['track']
        t = row['t']
        window_size = row['window_size']

        vals = feature[track]
        ns = non_silence[track]

        timestep = vals[:,0][1]-vals[:,0][0]

        try:
            t1 = round((t-(window_size/2))/timestep)
            t2 = round((t+(window_size/2))/timestep)
        except Exception as e:
            print(e)
            import ipdb; ipdb.set_trace()
        
        ns = ns[np.where(ns<t2)]
        ns = ns[np.where(ns>=t1)]
        ns = ns[np.where(ns<len(vals))]

        vals_cut = vals[ns][:,1]

        fake = np.append(fake, vals_cut)

    real = real[np.where(~np.isnan(real))[0]]
    fake = fake[np.where(~np.isnan(fake))[0]]
    
    return real, fake


import numpy as np
import matplotlib.pyplot as plt
import scienceplots

def plot_stacked_timeseries(
    time_series,
    y_labels,
    t_in,
    t_out,
    path,
    fig_size=(8, 10),
    vlines=None
):
    """
    Plot stacked time series with shared x-axis using scienceplots styling.
    Optionally, draw vertical lines at specified times.

    Parameters
    ----------
    time_series : list of np.ndarray
        List of 2D numpy arrays of shape (N, 2),
        where column 0 is time (seconds) and column 1 is the feature.
        Expected length = 4.
    y_labels : list of str
        Y-axis labels for each subplot (length must match time_series).
    t_in : float
        Start time (seconds).
    t_out : float
        End time (seconds).
    path : str
        File path to save the figure (e.g., "plot.png").
    fig_size : tuple
        Figure size as (width, height).
    vlines : list of float, optional
        Times (in seconds) where faint vertical red lines will be drawn.
    """

    if len(time_series) != len(y_labels):
        raise ValueError("time_series and y_labels must have the same length.")

    colors = ["#F79256", "#00B2CA", "#7DCFB6", "#1D4E89"]

    plt.style.use(["science", "grid"])

    fig, axes = plt.subplots(
        len(time_series),
        1,
        sharex=True,
        figsize=fig_size,
        constrained_layout=True
    )

    for i, (ax, data, label) in enumerate(zip(axes, time_series, y_labels)):
        t = data[:, 0]
        y = data[:, 1]

        # Time window mask
        mask = (t >= t_in) & (t <= t_out)

        ax.plot(
            t[mask],
            y[mask],
            color=colors[i % len(colors)],
            linewidth=1
        )

        # Add vertical lines if specified
        if vlines is not None:
            for v in vlines:
                if t_in <= v <= t_out:
                    ax.axvline(x=v, color='red', linestyle='--', alpha=0.3, linewidth=1)

        ax.set_ylabel(label)
        ax.grid(True, which="both", linestyle="--", linewidth=0.5, alpha=0.5)

    axes[-1].set_xlabel("Time [s]")

    plt.savefig(path)
    plt.close('all')
