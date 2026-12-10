%load_ext autoreload
%autoreload 2

from utils import *

sr = 44100
window_size = 0.2
out_path = 'data/features_final.csv'

paths = walk_dir('annotations', ext=['.eaf'])

metadata = pd.read_csv('audio/metadata.csv')[:-2] # last two rows are redundant

import numpy as np

def first_derivative(timeseries: np.ndarray) -> np.ndarray:
    """
    Compute first derivative of a feature w.r.t. time.

    Parameters
    ----------
    timeseries : np.ndarray
        Shape (N, 2), where column 0 is time (seconds)
        and column 1 is the feature.

    Returns
    -------
    np.ndarray
        Shape (N, 2), column 0 is time, column 1 is df/dt.
    """
    t = timeseries[:, 0]
    x = timeseries[:, 1]

    dxdt = np.gradient(x, t)

    return np.column_stack((t, dxdt))


annotations_df = pd.DataFrame()
for p in paths:
    this_df = load_eaf_to_dataframe(p)
    this_df['track'] = p.replace("annotations/","").replace('.eaf','')
    this_df.columns = [remove_diacritics(c) for c in this_df.columns]
    annotations_df = pd.concat([annotations_df,this_df])

annotations_df['tier'] = annotations_df['tier'].apply(remove_diacritics)
annotations_df['start_time'] = annotations_df['start_time'].apply(lambda y: y*0.001)
annotations_df['end_time'] = annotations_df['end_time'].apply(lambda y: y*0.001)

pitch_tracks = {}
change_points = {}
stability = {}
spectral_flux = {}
loudness = {}
for track in annotations_df['track'].unique():
    print(f'{track}')
    
    path = f'pitch_tracks/{track}.tsv'
    stab_path = f'stability_tracks/{track}.tsv'
    loud_path = f'loudness/{track}.tsv'
    sf_path = f'spectral_flux/{track}.tsv'
        
    print('   loading pitch track')
    pt = load_pitch_track(path)
    print('   loading stability track')
    stab = load_pitch_track(stab_path)
    print('   loading loudness track')
    l = first_derivative(load_pitch_track(loud_path))
    print('   loading spectral flux track')
    sf = load_pitch_track(sf_path)

    print('   computing change points')
    cp = np.array(get_change_points(pt[:,1], prom=80))

    pitch_tracks[track] = pt
    stability[track] = np.where(stab==1)[0]
    change_points[track] = cp
    loudness[track] = l
    spectral_flux[track] = sf

write_pkl({
    "pitch_tracks":pitch_tracks,
    "stability":stability,
    "change_points":change_points,
    "loudness":loudness,
    "spectral_flux":spectral_flux,
}, 'data/time_series.pkl')



all_data = {}
print("Extracting Real Segmentation Features")
features = pd.DataFrame()
for i,row in annotations_df.iterrows():
    tier = row["tier"]
    start_time = row["start_time"]
    end_time = row["end_time"]
    value = row["value"]
    track = row["track"]
    
    this_meta = metadata[metadata['display_name']==track]
    raga = this_meta['Raga'].values[0]

    pt = pitch_tracks[track]
    cps = change_points[track]
    stabs = stability[track]
    loud = loudness[track]
    sf = spectral_flux[track]

    silences = np.where(np.isnan(pt[:,1]))[0]

    timestep = pt[:,0][1] - pt[:,0][0]

    thresh = round(window_size/(2*timestep))

    pt1 = round(start_time/timestep)
    pt2 = round(end_time/timestep)

    y1 = round(start_time/sr)
    y2 = round(end_time/sr)

    for tipe in ['start','end']:
        if tipe == 'start':
            pt_ = pt1
        else:
            pt_ = pt2
        
        if tipe == 'start':
            pitch_window = pt[pt_: pt_ + thresh][:,1]
            sf_window = sf[pt_: pt_ + thresh][:,1]
            loud_window = loud[pt_: pt_ + thresh][:,1]
        else:
            pitch_window = pt[pt_ - thresh: pt_][:,1]
            sf_window = sf[pt_ - thresh: pt_][:,1]
            loud_window = loud[pt_ - thresh: pt_][:,1]            

        cp_dist = np.min(np.abs(pt_ - cp))*timestep
        sil_dist = np.min(np.abs(pt_ - silences))*timestep
        stab_dist = np.min(np.abs(pt_ - stabs))*timestep

        av_pitch = np.nanmean(pitch_window)
        std_pitch = np.nanstd(pitch_window)

        av_loud = np.nanmean(loud_window)
        std_loud = np.nanstd(loud_window)

        av_sf = np.nanmean(abs(sf_window))
        std_sf = np.nanstd(abs(sf_window))

        row = {
                'type': tipe,
                'tier':tier,
                'track':track,
                't':pt_*timestep,
                'window_size':window_size,
                'raga':raga,
                'change_point_distance':cp_dist,
                'stability_distance':stab_dist,
                'silence_distance':sil_dist,
                'average_pitch':av_pitch,
                'std_pitch':std_pitch,
                'average_loudness':av_loud,
                'std_loudness':std_loud,
                'average_spectral_flux':av_sf,
                'std_spectral_flux':std_sf
            }

        features = pd.concat([features, pd.DataFrame([row])], ignore_index=True)

print("Extracting Fake Segmetation Features")
fake_features = pd.DataFrame()
for track in pitch_tracks:
    print(track)
    this_df = annotations_df[annotations_df['track']==track]
    this_meta = metadata[metadata['display_name']==track]
    singing_start = time_to_seconds(this_meta['Singing starts (minutes:seconds:00)'].values[0])
    singing_end = time_to_seconds(this_meta['Singing ends (minutes:seconds:00)'].values[0])
    raga = this_meta['Raga'].values[0]
    n_fake = len(this_df)*10

    existing = set(this_df['start_time'].values)
    existing = np.array([x for x in set(this_df['end_time'].values).union(existing)])

    pt = pitch_tracks[track]
    cps = change_points[track]
    stabs = stability[track]
    loud = loudness[track]
    sf = spectral_flux[track]
    silences = np.where(np.isnan(pt[:,1]))[0]

    timestep = pt[:,0][1] - pt[:,0][0]
    
    thresh = round(window_size/(2*timestep))

    count = 0
    while count < n_fake:
        seg_point = np.random.uniform(singing_start, singing_end)
        pt_ = round(seg_point/timestep)

        if not np.all(np.abs(existing - seg_point) > window_size*1):
            continue
        
        if tipe == 'start':
            pitch_window = pt[pt_: pt_ + thresh][:,1]
            sf_window = sf[pt_: pt_ + thresh][:,1]
            loud_window = loud[pt_: pt_ + thresh][:,1]
        else:
            pitch_window = pt[pt_ - thresh: pt_][:,1]
            sf_window = sf[pt_ - thresh: pt_][:,1]
            loud_window = loud[pt_ - thresh: pt_][:,1]  

        cp_dist = np.min(np.abs(pt_ - cp))*timestep
        sil_dist = np.min(np.abs(pt_ - silences))*timestep
        stab_dist = np.min(np.abs(pt_ - stabs))*timestep

        av_pitch = np.nanmean(pitch_window)
        std_pitch = np.nanstd(pitch_window)

        av_loud = np.nanmean(loud_window)
        std_loud = np.nanstd(loud_window)

        av_sf = np.nanmean(abs(sf_window))
        std_sf = np.nanstd(abs(sf_window))

        row = {
                'type': 'fake',
                'tier': 'fake',
                'track':track,
                't':seg_point,
                'window_size':window_size,
                'raga':raga,
                'change_point_distance':cp_dist,
                'stability_distance':stab_dist,
                'silence_distance':sil_dist,
                'average_pitch':av_pitch,
                'std_pitch':std_pitch,
                'average_loudness':av_loud,
                'std_loudness':std_loud,
                'average_spectral_flux':av_sf,
                'std_spectral_flux':std_sf
            }

        fake_features = pd.concat([fake_features, pd.DataFrame([row])], ignore_index=True)

        count += 1


fake_features['real'] = 0
features['real'] = 1

df = pd.concat([fake_features, features])

df['is_silent'] = df['silence_distance'].apply(lambda y: int(y < window_size))
df['is_stable'] = df['stability_distance'].apply(lambda y: int(y < window_size))

tier_map = {
    'fake':'fake',
    'pidis':'pidi',
    'sancharas':'sancharas',
    'shorter sancharas':'shorter sancharas',
    'core pidi':'pidi',
    'Pidis':'pidi',
    'Core pidi':'pidi',
    'Sanchara-s':'sancharas',
    'Shorter sanchara-s':'shorter sancharas',
    'queries':'queries',
    'Sancharas':'sancharas',
    'Shorter sancharas':'shorter sancharas',
    'pidi':'pidi',
    'pidi-s':'pidi',
}

df['tier'] = df['tier'].apply(lambda y: tier_map[y])

df.to_csv(cpath(out_path), index=False)

