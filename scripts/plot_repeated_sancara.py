"""
Generate predominant-pitch plots + clipped audio for all occurrences of the
most abundant repeated sancaras across the dataset, grouped by raga/pattern.

Output layout:
  results/repeated_sancaras/<raga>/<pattern>/
      01_<track>.png
      01_<track>.wav
      ...

Plot style: scienceplots, burnt-orange curve, faint gridlines, tight y-axis
(±1 svara around the voiced data range), wide & short (fits top half of
Google Slide).
"""

import os
import sys
import xml.etree.ElementTree as ET
from collections import defaultdict, Counter

import numpy as np
import pandas as pd
import yaml
import soundfile as sf
from scipy.signal import savgol_filter
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

try:
    import scienceplots          # noqa: F401 — registers the style
    plt.style.use(['science', 'no-latex'])
except ImportError:
    pass   # fall back to default if scienceplots not installed

# ---------------------------------------------------------------------------
# Paths
# ---------------------------------------------------------------------------

ANNOT_DIR       = '/Users/thomasnuttall/code/ICCCM_SANCARAS/annotations'
PITCH_DIR       = '/Users/thomasnuttall/code/ICCCM_SANCARAS/pitch_tracks/raw'
AUDIO_BASE_DIR  = '/Users/thomasnuttall/code/ICCCM_SANCARAS/Audio'
META_CSV        = '/Users/thomasnuttall/code/ICCCM_SANCARAS/metadata_clean.csv'
SVARA_CENTS_YAML = '/Users/thomasnuttall/code/sancara_segmentation/conf/svara_cents.yaml'
SVARA_RAGA_YAML  = '/Users/thomasnuttall/code/sancara_segmentation/conf/svara_raga.yaml'

OUT_BASE = '/Users/thomasnuttall/code/sancara_segmentation/results/repeated_sancaras'

# ---------------------------------------------------------------------------
# Config
# ---------------------------------------------------------------------------

# Ragas to process (must match annotation filenames)
TARGET_RAGAS = [
    'todi', 'bhairavi', 'bilahari', 'atana',
    'shankarabharanam', 'varali', 'kalyani',
]

# Number of top patterns per raga to output
TOP_N_PATTERNS = 3

# Minimum occurrences for a pattern to be included
MIN_OCCURRENCES = 3

# Figure dimensions: wide, short (top-half of Google Slide ≈ 10"×3.75")
FIG_W, FIG_H = 14.0, 3.5
DPI = 200

# Pitch-curve styling
CURVE_COLOUR = '#C0532A'   # burnt orange
CURVE_LW     = 1.8

# Smoothing: savgol_filter window and poly order
SMOOTH_WIN  = 11
SMOOTH_POLY = 2

# Y-axis padding in semitones (cents) beyond the nearest svara tick
Y_PAD_CENTS = 60

# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def load_svara_cents(yaml_path):
    with open(yaml_path) as f:
        raw = yaml.safe_load(f)
    return {k.strip(): int(v) for k, v in raw.items()}


def load_raga_svaras(yaml_path, raga):
    with open(yaml_path) as f:
        raw = yaml.safe_load(f)
    raga_data = raw.get(raga, {})
    svaras = set()
    for lst in raga_data.values():
        svaras.update(lst)
    return svaras


def parse_pidis(eaf_path):
    """Return list of {start_s, end_s, value} from the piḍis tier."""
    tree = ET.parse(eaf_path)
    root = tree.getroot()
    time_slots = {ts.get('TIME_SLOT_ID'): int(ts.get('TIME_VALUE', 0))
                  for ts in root.findall('.//TIME_SLOT')}
    for tier in root.findall('.//TIER'):
        tid = tier.get('TIER_ID', '')
        if 'core' in tid.lower():
            continue
        is_pidis = any(ord(c) == 0x323 for c in tid) or 'pid' in tid.lower()
        if not is_pidis:
            continue
        anns = []
        for ann in tier.findall('.//ALIGNABLE_ANNOTATION'):
            val_el = ann.find('ANNOTATION_VALUE')
            val = val_el.text if val_el is not None and val_el.text else ''
            if not val:
                continue
            ts1, ts2 = ann.get('TIME_SLOT_REF1'), ann.get('TIME_SLOT_REF2')
            anns.append({
                'start_s': time_slots.get(ts1, 0) / 1000.0,
                'end_s':   time_slots.get(ts2, 0) / 1000.0,
                'value':   val,
            })
        anns.sort(key=lambda x: x['start_s'])
        return anns
    return []


def load_pitch(track_name):
    path = os.path.join(PITCH_DIR, track_name + '.tsv')
    if not os.path.exists(path):
        return None
    df = pd.read_csv(path, sep='\t', comment='#')
    arr = df.iloc[:, :2].values.astype(float)
    arr[arr[:, 1] == 0, 1] = np.nan
    return arr


def extract_segment(pitch_arr, t_start, t_end):
    mask = (pitch_arr[:, 0] >= t_start) & (pitch_arr[:, 0] <= t_end)
    seg = pitch_arr[mask].copy()
    if len(seg):
        seg[:, 0] -= t_start
    return seg


def smooth_pitch(p, window=SMOOTH_WIN, poly=SMOOTH_POLY):
    """Apply Savitzky-Golay smoothing in contiguous non-NaN chunks."""
    result = p.copy()
    nan_mask = np.isnan(p)
    if nan_mask.all():
        return result
    # Find contiguous voiced segments
    labeled = np.zeros_like(p, dtype=int)
    in_chunk, chunk_id = False, 0
    for i in range(len(p)):
        if not nan_mask[i]:
            if not in_chunk:
                in_chunk = True
                chunk_id += 1
            labeled[i] = chunk_id
        else:
            in_chunk = False
    for cid in range(1, chunk_id + 1):
        idx = np.where(labeled == cid)[0]
        if len(idx) < window:
            continue
        win = window if window <= len(idx) else (len(idx) if len(idx) % 2 == 1 else len(idx) - 1)
        if win < poly + 2:
            continue
        result[idx] = savgol_filter(p[idx], window_length=win, polyorder=poly)
    return result


def build_svara_yticks(raga_svaras, svara_cents, p_min, p_max):
    """Svara ticks within [p_min, p_max]."""
    ticks, labels = [], []
    for svara in raga_svaras:
        base = svara_cents.get(svara)
        if base is None:
            continue
        for shift in range(-3, 4):
            c = base + shift * 1200
            if p_min <= c <= p_max:
                ticks.append(c)
                labels.append(svara.strip())
    order = sorted(zip(ticks, labels))
    if not order:
        return [], []
    ticks, labels = zip(*order)
    return list(ticks), list(labels)


def nearest_svara(cents_val, svara_cents, raga_svaras):
    """Return (cents, name) of the closest raga svara to cents_val across octaves."""
    best_dist, best_c, best_name = float('inf'), 0, 'S'
    for svara in raga_svaras:
        base = svara_cents.get(svara)
        if base is None:
            continue
        for shift in range(-3, 4):
            c = base + shift * 1200
            d = abs(c - cents_val)
            if d < best_dist:
                best_dist, best_c, best_name = d, c, svara.strip()
    return best_c, best_name


def find_audio(track_name):
    """Search subdirectories of AUDIO_BASE_DIR for <track_name>.wav."""
    for root_dir, _, files in os.walk(AUDIO_BASE_DIR):
        for f in files:
            if f == track_name + '.wav':
                return os.path.join(root_dir, f)
    return None


def clip_audio(track_name, t_start, t_end, out_path):
    audio_path = find_audio(track_name)
    if audio_path is None:
        print(f"    [audio not found] {track_name}")
        return
    data, sr = sf.read(audio_path, always_2d=False)
    s1 = int(t_start * sr)
    s2 = int(t_end * sr)
    s1 = max(0, s1)
    s2 = min(len(data), s2)
    clip = data[s1:s2]
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    sf.write(out_path, clip, sr)


# ---------------------------------------------------------------------------
# Collect all pidis per raga
# ---------------------------------------------------------------------------

svara_cents_all = load_svara_cents(SVARA_CENTS_YAML)

# Map raga-name fragments to canonical raga key in svara_raga.yaml
RAGA_YAML_KEY = {
    'shankarabharanam': 'sankarabharanam',
    'varali': 'varaali',
}

raga_occ = {}   # raga → Counter of pattern → list of (track, ann)

eaf_files = sorted(os.listdir(ANNOT_DIR))

for raga in TARGET_RAGAS:
    occ_by_pattern = defaultdict(list)
    for fname in eaf_files:
        if not fname.endswith('.eaf'):
            continue
        if raga.lower() not in fname.lower():
            continue
        track = fname.replace('.eaf', '')
        pidis = parse_pidis(os.path.join(ANNOT_DIR, fname))
        for ann in pidis:
            occ_by_pattern[ann['value']].append((track, ann))
    raga_occ[raga] = occ_by_pattern

# Pre-load pitch tracks (cached)
pitch_cache = {}

# ---------------------------------------------------------------------------
# For each raga, pick top N patterns and generate plots + audio
# ---------------------------------------------------------------------------

for raga in TARGET_RAGAS:
    occ_by_pattern = raga_occ[raga]
    if not occ_by_pattern:
        continue

    yaml_key = RAGA_YAML_KEY.get(raga, raga)
    raga_svaras = load_raga_svaras(SVARA_RAGA_YAML, yaml_key)

    # Rank patterns by occurrence count
    ranked = sorted(occ_by_pattern.items(), key=lambda x: len(x[1]), reverse=True)
    top = [(p, o) for p, o in ranked if len(o) >= MIN_OCCURRENCES][:TOP_N_PATTERNS]

    if not top:
        print(f"[{raga}] no patterns with >= {MIN_OCCURRENCES} occurrences")
        continue

    for pattern, occurrences in top:
        print(f"\n[{raga}] '{pattern}' — {len(occurrences)} occurrences")

        out_dir = os.path.join(OUT_BASE, raga, pattern)
        os.makedirs(out_dir, exist_ok=True)

        # Load pitch tracks if not cached
        for track, _ in occurrences:
            if track not in pitch_cache:
                pitch_cache[track] = load_pitch(track)

        # Collect per-occurrence voiced pitch values for y-axis sizing
        per_occ_voiced = []
        for track, ann in occurrences:
            pt = pitch_cache.get(track)
            if pt is None:
                per_occ_voiced.append(np.array([]))
                continue
            seg = extract_segment(pt, ann['start_s'], ann['end_s'])
            voiced = seg[~np.isnan(seg[:, 1]), 1] if len(seg) else np.array([])
            per_occ_voiced.append(voiced)

        # ----------------------------------------------------------------
        # Plot each occurrence
        # ----------------------------------------------------------------
        for idx, (track, ann) in enumerate(occurrences):
            pt = pitch_cache.get(track)
            if pt is None:
                continue

            seg = extract_segment(pt, ann['start_s'], ann['end_s'])
            if len(seg) == 0:
                print(f"  [skip] empty segment {track} {ann['start_s']:.2f}s")
                continue

            t = seg[:, 0]
            p_raw = seg[:, 1]

            # Smooth
            p = smooth_pitch(p_raw)

            # Per-occurrence voiced range
            voiced_vals = per_occ_voiced[idx]
            if len(voiced_vals) >= 4:
                data_lo = np.percentile(voiced_vals, 3)
                data_hi = np.percentile(voiced_vals, 97)
            elif len(voiced_vals) > 0:
                data_lo, data_hi = voiced_vals.min(), voiced_vals.max()
            else:
                data_lo, data_hi = -200, 600

            # Snap y-limits to nearest svaras ± 1 svara step
            lo_svara_c, _ = nearest_svara(data_lo, svara_cents_all, raga_svaras)
            hi_svara_c, _ = nearest_svara(data_hi, svara_cents_all, raga_svaras)
            # Step one svara below/above the nearest boundary
            svara_step = 100   # approximate minimum svara spacing in cents
            p_min = lo_svara_c - svara_step - Y_PAD_CENTS
            p_max = hi_svara_c + svara_step + Y_PAD_CENTS

            yticks, ylabels = build_svara_yticks(raga_svaras, svara_cents_all, p_min, p_max)

            # X-axis: trim to last voiced point
            voiced_mask = ~np.isnan(p)
            x_end = t[voiced_mask][-1] + 0.08 if voiced_mask.any() else t[-1]

            # -------- figure --------
            fig, ax = plt.subplots(figsize=(FIG_W, FIG_H))

            # Faint svara reference lines
            for tick in yticks:
                ax.axhline(tick, color='#d0d0d0', linewidth=0.6,
                           linestyle='--', zorder=1)

            # Pitch curve
            ax.plot(t, p, color=CURVE_COLOUR, linewidth=CURVE_LW, zorder=2)

            # Axes
            ax.set_xlim(0, x_end)
            ax.set_ylim(p_min, p_max)
            ax.set_yticks(yticks)
            ax.set_yticklabels(ylabels, fontsize=10)
            ax.set_xlabel('Time (s)', fontsize=11)
            ax.set_ylabel('Pitch (cents)', fontsize=11)

            performer = track.replace('_', ' ')
            ax.set_title(
                f"{performer}   |   sancara: {pattern}   "
                f"[{ann['start_s']:.1f}s - {ann['end_s']:.1f}s]",
                fontsize=10, loc='left', pad=5
            )

            ax.tick_params(axis='both', which='both', labelsize=10)
            ax.grid(axis='y', color='#eeeeee', linewidth=0.4,
                    linestyle='-', zorder=0)
            ax.grid(axis='x', visible=False)
            for spine in ('top', 'right'):
                ax.spines[spine].set_visible(False)

            fig.tight_layout()

            stem = f"{idx+1:02d}_{track}_{pattern}"
            png_path = os.path.join(out_dir, stem + '.png')
            fig.savefig(png_path, dpi=DPI, bbox_inches='tight')
            plt.close(fig)
            print(f"  Saved plot: {png_path}")

            # -------- audio clip --------
            wav_path = os.path.join(out_dir, stem + '.wav')
            clip_audio(track, ann['start_s'], ann['end_s'], wav_path)

print("\nAll done.")
