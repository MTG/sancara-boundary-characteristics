%load_ext autoreload
%autoreload 2

from compiam.melody.pitch_extraction import Melodia

melodia = Melodia()

from utils import *

# Pidi encoder

paths = walk_dir('audio', ext=['.wav'])

metadata = pd.read_csv('audio/metadata.csv')
sr = 44100

for p in paths:
    print(p)
    pitch_track_path = cpath('pitch_tracks', 'raw', '/'.join(p.split('/')[1:]).replace('wav','tsv'))
    stability_track_path = cpath('stability_tracks', '/'.join(p.split('/')[1:]).replace('wav','tsv'))
    loud_path = cpath('loudness', '/'.join(p.split('/')[1:]).replace('wav','tsv'))
    sf_path = cpath('spectral_flux', '/'.join(p.split('/')[1:]).replace('wav','tsv'))

    #pitch_track = load_pitch_track(pitch_track_path) 
    pitch_track = melodia.extract(p)
    timestep = pitch_track[:,0][1] - pitch_track[:,0][0]

    #pitch_track[:,1] = interpolate_below_length(pitch_track[:,1], 0, round(0.3/timestep))
    
    row = metadata[metadata['display_name']==p.split('/')[1].replace('.wav','')]
    tonic = row['Tonic'].values[0]
    
    pitch_track[:,1] = pitch_seq_to_cents(pitch_track[:,1], tonic)

    #pitch_track[:,1] = smooth_with_savgol_chunks(pitch_track[:,1], window_length=15, polyorder=2)

    #stability_track = detect_stable_regions(pitch_track, 0.3, 40)
    
    #y, _ = librosa.load(p, sr=sr)

    #sf, l = extract_loudness_flux(y, sr, timestep, 2048)
    
    #write_pitch_track(sf, sf_path)
    #write_pitch_track(l, loud_path)
    
    write_pitch_track(pitch_track, pitch_track_path)
    #write_pitch_track(stability_track, stability_track_path)


