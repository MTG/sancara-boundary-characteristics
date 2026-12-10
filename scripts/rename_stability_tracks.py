paths = [x for x in walk_dir('stability_tracks') if '.csv' in x]

removed = []
for p in paths:
	filename = p.replace('.csv','').replace('stability_tracks/','')
	display_name = metadata[metadata["Audio file"].str.contains(filename)]['display_name'].values

	if len(display_name)>0:
		display_name = display_name[0]
	else:
		print(f"Removing {p}")
		removed.append(p)
		os.remove(p)
		continue

	new_p = f"stability_tracks/{display_name}.csv"

	print(f"Moving {p} -> {new_p}")
	os.rename(p, new_p)

