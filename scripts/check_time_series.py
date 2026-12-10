%load_ext autoreload
%autoreload 2

from compiam.melody.pitch_extraction import Melodia

#melodia = Melodia()

from utils import *

# Pidi encoder

paths = walk_dir('audio', ext=['.wav'])

metadata = pd.read_csv('audio/metadata.csv')
sr = 44100

this_track = "Performer2_Sess1_Bhairavi"

t1 = 111
t2 = 123

annotations_df = pd.DataFrame()
for p in walk_dir('annotations', ext=['.eaf']):
    this_df = load_eaf_to_dataframe(p)
    this_df['track'] = p.replace("annotations/","").replace('.eaf','')
    this_df.columns = [remove_diacritics(c) for c in this_df.columns]
    annotations_df = pd.concat([annotations_df,this_df])


annotations_df['tier'] = annotations_df['tier'].apply(remove_diacritics)
annotations_df['start_time'] = annotations_df['start_time'].apply(lambda y: y*0.001)
annotations_df['end_time'] = annotations_df['end_time'].apply(lambda y: y*0.001)

for p in paths:
    print(p)
    track = p.split('/')[-1].replace('.wav','')
    
    if not track == this_track:
        continue

    pitch_track_path = cpath('pitch_tracks', '/'.join(p.split('/')[1:]).replace('wav','tsv'))
    stability_track_path = cpath('stability_tracks', '/'.join(p.split('/')[1:]).replace('wav','tsv'))
    loud_path = cpath('loudness', '/'.join(p.split('/')[1:]).replace('wav','tsv'))
    sf_path = cpath('spectral_flux', '/'.join(p.split('/')[1:]).replace('wav','tsv'))

    pitch_track = load_pitch_track(pitch_track_path)
    stability_track = load_pitch_track(stability_track_path)
    loudness_track = load_pitch_track(loud_path)
    sf_track = load_pitch_track(sf_path)
    
    

    timestep = pitch_track[:,0][1] - pitch_track[:,0][0]
    
    row = metadata[metadata['display_name']==p.split('/')[1].replace('.wav','')]
    tonic = row['Tonic'].values[0]
    
    break


pidis = annotations_df[
    (annotations_df['track']==this_track) &
    (annotations_df['tier']=='pidis') &
    (annotations_df['start_time']>=t1) &
    (annotations_df['end_time']<=t2)]

starts = list(pidis['start_time'].values)
ends = list(pidis['end_time'].values)

onsets = starts + ends

plot_stacked_timeseries(
    [pitch_track, stability_track, loudness_track, sf_track],
    ['Pitch', 'Stability', "Loudness", 'Spectral Flux'],
    t1,
    t2,
    'test.png',
    (20,10),
    onsets
)