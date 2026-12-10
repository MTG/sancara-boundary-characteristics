from utils import *

df = pd.read_csv('data/features.csv')


window_size = 2

real = df[df['real']==1]
i = np.random.randint(0, len(real))
row = real.iloc[i]

tipe = row['type']
track = row['track']
t = row['t']
raga = row['raga']
change_point_distance = row['change_point_distance']
stability_distance = row['stability_distance']
silence_distance = row['silence_distance']
average_pitch = row['average_pitch']
std_pitch = row['std_pitch']
real = row['real']
is_silent = row['is_silent']
is_stable = row['is_stable']

pt = pitch_tracks[track]
#y = audios[track]
cps = change_points[track]
stabs = stability[track]

timestep = pt[:,0][1] - pt[:,0][0]

ix = round(t/timestep)
ix1 = round((t-window_size)/timestep)
ix2 = round((t+window_size)/timestep)
ix_ = ix - ix1
ix2_ = ix2 - ix1

cps = [x-ix1 for x in cps]
stabs = [x-ix1 for x in stabs]

cps = [x for x in cps if x > 0 and x < ix2_]
stabs = [x for x in stabs if x > 0 and x < ix2_]

curve = pt[ix1:ix2]

plt.plot(curve[:,0], curve[:,1])
plt.title( f'{tipe} point in {track} \nSilent: {bool(is_silent)} | Stable: {bool(is_stable)}')
plt.xlabel('Time (s)')
plt.ylabel('Pitch (cents)')

if np.nanmax(curve[:,1])-np.nanmin(curve[:,1]) < 200:
	plt.ylim((np.nanmin(curve[:,1]) - 100, np.nanmax(curve[:,1]) + 100))

plt.axvline(ix_ * timestep + t - window_size, color='black', alpha=0.75, linewidth=1,  zorder=2)

for c in cps:
	plt.axvline(c*timestep + t - window_size, linestyle='--', color='red', alpha=0.5, linewidth=0.7, zorder=1)

for c in stabs:
	plt.axvline(c*timestep + t - window_size, color='lightgrey', alpha=0.2, linewidth=0.7, zorder=0)

plt.savefig('test.png')
plt.close('all')


