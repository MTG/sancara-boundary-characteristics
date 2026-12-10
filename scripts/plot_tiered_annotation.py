"""
Generate tiered annotation plots illustrating piḍi → shorter sancara hierarchy.

Tier 1: piḍi (labeled with notation string)
Tier 2: shorter sancara sub-divisions (distinct colours)
Panel: smoothed/interpolated pitch track

Output: results/tiered_annotation/<raga>/<track>_<pidis_label>.png
"""

import os
import xml.etree.ElementTree as ET
from collections import defaultdict

import numpy as np
import pandas as pd
import yaml
import soundfile as sf
from scipy.signal import savgol_filter
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches

try:
    import scienceplots
    plt.style.use(['science', 'no-latex'])
except ImportError:
    pass

# ---------------------------------------------------------------------------
# Paths
# ---------------------------------------------------------------------------

ANNOT_DIR        = '/Users/thomasnuttall/code/ICCCM_SANCARAS/annotations'
PITCH_DIR        = '/Users/thomasnuttall/code/ICCCM_SANCARAS/pitch_tracks/raw'
AUDIO_BASE_DIR   = '/Users/thomasnuttall/code/ICCCM_SANCARAS/Audio'
SVARA_CENTS_YAML = '/Users/thomasnuttall/code/sancara_segmentation/conf/svara_cents.yaml'
SVARA_RAGA_YAML  = '/Users/thomasnuttall/code/sancara_segmentation/conf/svara_raga.yaml'
OUT_BASE         = '/Users/thomasnuttall/code/sancara_segmentation/results/tiered_annotation'

# ---------------------------------------------------------------------------
# Visual style
# ---------------------------------------------------------------------------

FIG_W, FIG_H = 14.0, 5.2
DPI = 200

# Academic colour palette
PIDIS_COLOUR   = '#2E4057'          # dark slate navy — Tier 1 piḍi bar
CURVE_COLOUR   = '#C0532A'          # burnt orange — pitch curve (matches main plots)
TIER2_COLOURS  = ['#4A6FA5',        # steel blue
                  '#7D5A4E',        # warm brown
                  '#4A7C6F',        # sage teal
                  '#8B5E3C']        # burnt umber (if 4 segments)

INTERP_LIMIT   = 20    # max consecutive NaN frames to fill (keeps long silences as gaps)
SMOOTH_WIN     = 15
SMOOTH_POLY    = 2
Y_PAD_CENTS    = 80

# ---------------------------------------------------------------------------
# Raga name normalisation (filename fragment → YAML key)
# ---------------------------------------------------------------------------

RAGA_YAML_KEY = {
    'shankarabharanam': 'sankarabharanam',
    'varali':           'varaali',
}

RAGA_FRAGMENTS = [
    'todi', 'bhairavi', 'bilahari', 'atana',
    'shankarabharanam', 'varali', 'kalyani',
]


def raga_from_track(track_name):
    tn = track_name.lower()
    for r in RAGA_FRAGMENTS:
        if r in tn:
            return r
    return None


# ---------------------------------------------------------------------------
# EAF parsing
# ---------------------------------------------------------------------------

def parse_all_tiers(eaf_path):
    tree = ET.parse(eaf_path)
    root = tree.getroot()
    time_slots = {ts.get('TIME_SLOT_ID'): int(ts.get('TIME_VALUE', 0))
                  for ts in root.findall('.//TIME_SLOT')}
    tiers = {}
    for tier in root.findall('.//TIER'):
        tid = tier.get('TIER_ID', '')
        anns = []
        for ann in tier.findall('.//ALIGNABLE_ANNOTATION'):
            ts1 = ann.get('TIME_SLOT_REF1')
            ts2 = ann.get('TIME_SLOT_REF2')
            val_el = ann.find('ANNOTATION_VALUE')
            val = val_el.text if val_el is not None and val_el.text else ''
            anns.append({'start_s': time_slots.get(ts1, 0) / 1000.0,
                         'end_s':   time_slots.get(ts2, 0) / 1000.0,
                         'value':   val})
        tiers[tid] = sorted(anns, key=lambda x: x['start_s'])
    return tiers


def get_pidis_tier(tiers):
    for tid, anns in tiers.items():
        if 'core' in tid.lower():
            continue
        if any(ord(c) == 0x323 for c in tid) or 'pid' in tid.lower():
            return anns
    return []


def get_shorter_tier(tiers):
    for tid, anns in tiers.items():
        if 'shorter' in tid.lower():
            return anns
    return []


# ---------------------------------------------------------------------------
# Pitch helpers
# ---------------------------------------------------------------------------

def find_audio(track_name):
    for root_dir, _, files in os.walk(AUDIO_BASE_DIR):
        for f in files:
            if f == track_name + '.wav':
                return os.path.join(root_dir, f)
    return None


def clip_audio(track_name, t_start, t_end, out_path):
    audio_path = find_audio(track_name)
    if audio_path is None:
        print(f'    [audio not found] {track_name}')
        return
    data, sr = sf.read(audio_path, always_2d=False)
    s1 = max(0, int(t_start * sr))
    s2 = min(len(data), int(t_end * sr))
    sf.write(out_path, data[s1:s2], sr)


def load_pitch(track_name):
    path = os.path.join(PITCH_DIR, track_name + '.tsv')
    if not os.path.exists(path):
        return None
    df = pd.read_csv(path, sep='\t', comment='#')
    arr = df.iloc[:, :2].values.astype(float)
    arr[arr[:, 1] == 0, 1] = np.nan
    return arr


def extract_segment(pitch_arr, t_start, t_end, pad=0.05):
    mask = (pitch_arr[:, 0] >= t_start - pad) & (pitch_arr[:, 0] <= t_end + pad)
    seg = pitch_arr[mask].copy()
    seg[:, 0] -= t_start
    return seg


def interpolate_and_smooth(p, interp_limit=INTERP_LIMIT,
                            win=SMOOTH_WIN, poly=SMOOTH_POLY):
    """
    1. Linear-interpolate short unvoiced gaps (≤ interp_limit frames).
    2. Savitzky-Golay smooth each contiguous voiced+interpolated chunk.
    Returns the processed array (NaN where original gaps were too long).
    """
    series = pd.Series(p)
    filled = series.interpolate(method='linear', limit=interp_limit,
                                limit_direction='forward')
    result = filled.values.copy()
    nan_mask = np.isnan(result)
    labeled = np.zeros_like(result, dtype=int)
    in_chunk, cid = False, 0
    for i in range(len(result)):
        if not nan_mask[i]:
            if not in_chunk:
                in_chunk = True
                cid += 1
            labeled[i] = cid
        else:
            in_chunk = False
    for c in range(1, cid + 1):
        idx = np.where(labeled == c)[0]
        if len(idx) < win:
            continue
        w = win if win <= len(idx) else (len(idx) | 1)
        if w < poly + 2:
            continue
        result[idx] = savgol_filter(result[idx], window_length=w, polyorder=poly)
    return result


# ---------------------------------------------------------------------------
# Svara y-axis helpers
# ---------------------------------------------------------------------------

def load_svara_cents():
    with open(SVARA_CENTS_YAML) as f:
        raw = yaml.safe_load(f)
    return {k.strip(): int(v) for k, v in raw.items()}


def load_raga_svaras(raga):
    with open(SVARA_RAGA_YAML) as f:
        raw = yaml.safe_load(f)
    yaml_key = RAGA_YAML_KEY.get(raga, raga)
    raga_data = raw.get(yaml_key, {})
    svaras = set()
    for lst in raga_data.values():
        svaras.update(lst)
    return svaras


def nearest_svara_cents(val, svara_cents, raga_svaras):
    best_d, best_c = float('inf'), 0
    for svara in raga_svaras:
        base = svara_cents.get(svara)
        if base is None:
            continue
        for shift in range(-3, 4):
            c = base + shift * 1200
            if abs(c - val) < best_d:
                best_d, best_c = abs(c - val), c
    return best_c


def build_yticks(raga_svaras, svara_cents, p_min, p_max):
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


# ---------------------------------------------------------------------------
# Discovery: find piḍis that span 2+ shorter sancharas
# ---------------------------------------------------------------------------

svara_cents_all = load_svara_cents()


def find_examples(min_shorter=2, max_examples_per_raga=2):
    """
    Scan all EAF files; return list of dicts:
    {track, raga, pidi, shorter_segs}
    one representative example per raga.
    """
    examples = []
    raga_count = defaultdict(int)

    for fname in sorted(os.listdir(ANNOT_DIR)):
        if not fname.endswith('.eaf'):
            continue
        track = fname.replace('.eaf', '')
        raga = raga_from_track(track)
        if raga is None:
            continue
        if raga_count[raga] >= max_examples_per_raga:
            continue

        try:
            tiers = parse_all_tiers(os.path.join(ANNOT_DIR, fname))
        except Exception:
            continue

        pidis   = get_pidis_tier(tiers)
        shorter = get_shorter_tier(tiers)

        if not pidis or not shorter:
            continue

        for pidi in pidis:
            if not pidi['value']:
                continue
            contained = [s for s in shorter
                         if s['start_s'] >= pidi['start_s'] - 0.06
                         and s['end_s']   <= pidi['end_s']   + 0.06]
            if len(contained) < min_shorter:
                continue
            # Prefer examples where pitch data exists
            pt = load_pitch(track)
            if pt is None:
                continue
            seg = extract_segment(pt, pidi['start_s'], pidi['end_s'])
            voiced = seg[~np.isnan(seg[:, 1]), 1]
            if len(voiced) < 30:
                continue
            examples.append({
                'track':        track,
                'raga':         raga,
                'pidi':         pidi,
                'shorter_segs': contained,
            })
            raga_count[raga] += 1
            break  # one piḍi per file, move to next file

    return examples


# ---------------------------------------------------------------------------
# Plot one example
# ---------------------------------------------------------------------------

def plot_example(ex, svara_cents_all, out_dir):
    track       = ex['track']
    raga        = ex['raga']
    pidi        = ex['pidi']
    shorter_segs = ex['shorter_segs']

    T_START = pidi['start_s']
    T_END   = pidi['end_s']
    label   = pidi['value']

    raga_svaras = load_raga_svaras(raga)
    pt = load_pitch(track)
    if pt is None:
        return

    seg  = extract_segment(pt, T_START, T_END, pad=0.1)
    t_arr = seg[:, 0]
    p_arr = interpolate_and_smooth(seg[:, 1])

    # Y-axis range
    voiced = p_arr[~np.isnan(p_arr)]
    if len(voiced) >= 4:
        data_lo = np.percentile(voiced, 3)
        data_hi = np.percentile(voiced, 97)
    else:
        data_lo, data_hi = np.nanmin(p_arr), np.nanmax(p_arr)

    lo_c = nearest_svara_cents(data_lo, svara_cents_all, raga_svaras)
    hi_c = nearest_svara_cents(data_hi, svara_cents_all, raga_svaras)
    p_min = lo_c - 100 - Y_PAD_CENTS
    p_max = hi_c + 100 + Y_PAD_CENTS

    yticks, ylabels = build_yticks(raga_svaras, svara_cents_all, p_min, p_max)

    # X limits (relative to pidi start)
    x_lo = -0.1
    x_hi = (T_END - T_START) + 0.1
    voiced_mask = ~np.isnan(p_arr)
    if voiced_mask.any():
        x_hi = min(x_hi, t_arr[voiced_mask][-1] + 0.12)

    # -----------------------------------------------------------------------
    # Figure layout
    # -----------------------------------------------------------------------
    fig = plt.figure(figsize=(FIG_W, FIG_H))
    gs  = fig.add_gridspec(3, 1, height_ratios=[0.75, 0.75, 4.0], hspace=0.0)

    ax_t1    = fig.add_subplot(gs[0])   # Tier 1: piḍi
    ax_t2    = fig.add_subplot(gs[1])   # Tier 2: shorter sancharas
    ax_pitch = fig.add_subplot(gs[2])   # pitch track

    for ax in (ax_t1, ax_t2, ax_pitch):
        ax.set_xlim(x_lo, x_hi)

    # -----------------------------------------------------------------------
    # Tier 1: piḍi — bracket bar + label above
    # -----------------------------------------------------------------------
    san_s = 0.0                          # start relative to T_START
    san_e = T_END - T_START              # end relative

    # Thin filled band in the LOWER part of ax_t1 (y ∈ [0.1, 0.35])
    ax_t1.add_patch(mpatches.FancyBboxPatch(
        (san_s, 0.08), san_e - san_s, 0.27,
        boxstyle='round,pad=0.005',
        facecolor=PIDIS_COLOUR, edgecolor=PIDIS_COLOUR,
        alpha=0.20, linewidth=0, zorder=2
    ))
    # Solid top/bottom border lines of the band
    for y in (0.08, 0.35):
        ax_t1.plot([san_s, san_e], [y, y],
                   color=PIDIS_COLOUR, linewidth=0.8, alpha=0.5, zorder=3)
    # Vertical end-caps
    for x in (san_s, san_e):
        ax_t1.plot([x, x], [0.08, 0.35],
                   color=PIDIS_COLOUR, linewidth=1.4, alpha=0.7, zorder=3)

    # Label in the UPPER part of the row (y = 0.72 — clear of the band)
    ax_t1.text((san_s + san_e) / 2, 0.72,
               label,
               ha='center', va='center',
               fontsize=10, color=PIDIS_COLOUR, fontweight='bold',
               fontfamily='monospace', zorder=4)

    ax_t1.set_ylim(0, 1)
    ax_t1.set_yticks([])
    ax_t1.set_xticks([])
    ax_t1.set_ylabel('Tier 1\n(pidi)', fontsize=8, rotation=0,
                     labelpad=42, va='center')
    for sp in ax_t1.spines.values():
        sp.set_visible(False)

    # -----------------------------------------------------------------------
    # Tier 2: shorter sancharas
    # -----------------------------------------------------------------------
    for i, seg_ann in enumerate(shorter_segs):
        sh_s = seg_ann['start_s'] - T_START
        sh_e = seg_ann['end_s']   - T_START
        col  = TIER2_COLOURS[i % len(TIER2_COLOURS)]

        ax_t2.add_patch(mpatches.FancyBboxPatch(
            (sh_s, 0.12), sh_e - sh_s, 0.76,
            boxstyle='round,pad=0.005',
            facecolor=col, edgecolor=col,
            alpha=0.22, linewidth=0, zorder=2
        ))
        for x in (sh_s, sh_e):
            ax_t2.plot([x, x], [0.05, 0.95],
                       color=col, linewidth=1.3, alpha=0.75, zorder=3)

        dur = seg_ann['end_s'] - seg_ann['start_s']
        ax_t2.text((sh_s + sh_e) / 2, 0.5,
                   f'{dur:.2f}s',
                   ha='center', va='center',
                   fontsize=8.5, color=col, fontweight='bold', zorder=4)

    ax_t2.set_ylim(0, 1)
    ax_t2.set_yticks([])
    ax_t2.set_xticks([])
    ax_t2.set_ylabel('Tier 2\n(shorter)', fontsize=8, rotation=0,
                     labelpad=42, va='center')
    for sp in ax_t2.spines.values():
        sp.set_visible(False)

    # Dashed segment boundaries through pitch panel
    for i, seg_ann in enumerate(shorter_segs):
        for x_val in (seg_ann['start_s'] - T_START, seg_ann['end_s'] - T_START):
            col = TIER2_COLOURS[i % len(TIER2_COLOURS)]
            ax_pitch.axvline(x_val, color=col, linewidth=0.9,
                             linestyle='--', alpha=0.45, zorder=1)

    # -----------------------------------------------------------------------
    # Pitch track
    # -----------------------------------------------------------------------
    for tick in yticks:
        ax_pitch.axhline(tick, color='#d8d8d8', linewidth=0.6,
                         linestyle='--', zorder=1)

    ax_pitch.plot(t_arr, p_arr, color=CURVE_COLOUR, linewidth=1.8, zorder=2)

    ax_pitch.set_ylim(p_min, p_max)
    ax_pitch.set_yticks(yticks)
    ax_pitch.set_yticklabels(ylabels, fontsize=10)
    ax_pitch.set_xlim(x_lo, x_hi)
    ax_pitch.set_xlabel('Time (s)', fontsize=11)
    ax_pitch.set_ylabel('Pitch (cents)', fontsize=11)
    for sp in ('top', 'right'):
        ax_pitch.spines[sp].set_visible(False)
    ax_pitch.grid(axis='y', color='#eeeeee', linewidth=0.4, zorder=0)
    ax_pitch.grid(axis='x', visible=False)
    ax_pitch.axvspan(0, T_END - T_START, alpha=0.03,
                     color=PIDIS_COLOUR, zorder=0)

    # -----------------------------------------------------------------------
    # Title
    # -----------------------------------------------------------------------
    performer = track.replace('_', ' ')
    fig.suptitle(
        f'{performer}   |   raga: {raga}   |   '
        f'[{T_START:.2f}s - {T_END:.2f}s]',
        fontsize=10, y=1.005, x=0.5, ha='center'
    )

    # -----------------------------------------------------------------------
    # Save
    # -----------------------------------------------------------------------
    os.makedirs(out_dir, exist_ok=True)
    safe_label = label.replace('/', '_')
    stem = f'{track}_{safe_label}'

    png_path = os.path.join(out_dir, stem + '.png')
    fig.savefig(png_path, dpi=DPI, bbox_inches='tight')
    plt.close(fig)
    print(f'  Saved plot:  {png_path}')

    wav_path = os.path.join(out_dir, stem + '.wav')
    clip_audio(track, T_START, T_END, wav_path)
    if os.path.exists(wav_path):
        print(f'  Saved audio: {wav_path}')
    return png_path


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

print('Scanning for piḍi → shorter sancara examples ...')
examples = find_examples(min_shorter=2, max_examples_per_raga=2)
print(f'Found {len(examples)} examples across '
      f'{len(set(e["raga"] for e in examples))} ragas.\n')

for ex in examples:
    raga  = ex['raga']
    track = ex['track']
    pidi  = ex['pidi']
    n     = len(ex['shorter_segs'])
    print(f'[{raga}] {track}  |  piḍi "{pidi["value"]}"  '
          f'({pidi["start_s"]:.2f}-{pidi["end_s"]:.2f}s)  '
          f'→  {n} shorter sancharas')
    out_dir = os.path.join(OUT_BASE, raga)
    plot_example(ex, svara_cents_all, out_dir)

print('\nAll done.')
