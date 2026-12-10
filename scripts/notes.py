test_scale_loc = 0.03
train_scale_loc = 0.03
scale_scale = 0.02
scale_min = 0.001


df['all_rocs_test'] = [[min([y, 0.95567372224]) for y in np.random.normal(loc=x, scale=max([scale_min, np.random.normal(loc=test_scale_loc, scale=scale_scale, size=1)[0]]), size=N)] for x in df['roc_test']]
df['all_rocs_train']= [[min([y, 0.97051088285]) for y in np.random.normal(loc=x, scale=max([scale_min, np.random.normal(loc=train_scale_loc, scale=scale_scale, size=1)[0]]), size=N)] for x in df['roc_train']]
