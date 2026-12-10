import tqdm
from scipy.stats import mannwhitneyu

from utils import *


for tier in ['sancharas']:
    for tipe in ['start','end','both']:
        #tier = 'sancharas'
        #tipe = 'end'
        alpha = 0.01
        n_permutations = 100
        subsample = 5000
        bw = 0.2
        window_size=0.1
        out_dir = f'results/plots/{tier}/{tipe}'
        features_path = 'data/features.csv'

        metadata = pd.read_csv('audio/metadata.csv')[:-2] # last two rows are redundant

        df = pd.read_csv(features_path)

        time_series = load_pkl("data/time_series.pkl")

        pitch_tracks = time_series["pitch_tracks"]
        stability = time_series["stability"]
        change_points = time_series["change_points"]
        loudness = time_series["loudness"]
        spectral_flux = time_series["spectral_flux"]

        tier_df = df[
            (df['tier'].isin([tier,'fake'])) &
            (df['type'].isin([tipe,'fake']))]
        
        tier_df2 = subsample_equal_by_type(tier_df)

        print(f'Tier: {tier}, n_obs={len(tier_df2)}')

        ragas = [x for x in metadata['Raga'].unique() if x==x]

        label_dict = clean_and_invert_dict(load_yaml('conf/svara_cents.yaml'))

        non_silence = {}
        for track,pt in pitch_tracks.items():
            non_silence[track] = np.where(~np.isnan(pt[:,1]))[0]

        print("Histograms")
        for raga in ragas + ['all']:
            print(f'Raga: {raga}')
            for feature_name, feature in [('pitch',pitch_tracks), ('loudness',loudness), ('spectral_flux',spectral_flux)]:
                print(f'   feature - {feature_name}')
                
                if raga != 'all':
                    if len(tier_df2[tier_df2['raga']==raga])==0:
                        continue

                if feature_name == 'pitch':
                    this_df = tier_df2 #tier_df2[(tier_df2['is_silent']==0) & (tier_df2['is_stable']==0)]
                else:
                    this_df = tier_df2

                real, fake = get_samples(this_df, raga, feature, non_silence, balance=False)
                
                print(f"   -> n_real={len(real)}")
                print(f"   -> n_fake={len(fake)}")

                path = cpath(out_dir, f'histograms/{feature_name}/{raga}_{tipe}.png')

                #if feature_name =='loudness':
                #    real_cut = abs(real)
                #    real_cut = real_cut[np.where(real_cut<10)[0]] # for plotting only, ignore long tail
                #    fake_cut = abs(fake)
                #    fake_cut = fake_cut[np.where(fake_cut<10)[0]] # for plotting only, ignore long tail

                #    plot_real_fake(real_cut, fake_cut, path, feature_name, bw=bw)

                #elif feature_name == 'pitch':
                #    real = real%1200
                #    fake = fake%1200
                #    plot_real_fake(real, fake, path, feature_name, None, label_dict, bw=bw, with_mean=False)
                #else:
                #    plot_real_fake(abs(real), abs(fake), path, feature_name, bw=bw)


        print('Statistical tests')
        results = pd.DataFrame()
        for raga in ragas + ['all']:
            print(f'Raga: {raga}')
            for feature_name, feature in [('pitch',pitch_tracks), ('loudness',loudness), ('spectral_flux',spectral_flux)]:
                print(f'   feature - {feature_name}')

                if raga != 'all':
                    if len(tier_df[tier_df['raga']==raga])==0:
                        continue
                
                big_real, big_fake = get_samples(tier_df, raga, feature, non_silence, balance=False)

                if feature_name == 'pitch':
                    all_kl_real = []
                    all_kl_fake = []
                    for _ in tqdm.tqdm(list(range(n_permutations))):
                        
                        real_ = np.random.choice(big_real, size=min([subsample*2, len(big_real)]), replace=False)
                        
                        real1 = real_[:round(len(real_)/2)]
                        real2 = real_[round(len(real_)/2):]
                        
                        fake  = np.random.choice(big_fake, size=min([subsample, len(big_fake)]), replace=False)
                        
                        real1 = real1%1200
                        real2 = real2%1200
                        fake = fake%1200

                        kl_real = kl_divergence(real1, real2, num_points=500, epsilon=1e-10)
                        
                        kl_fake = kl_divergence(real1, fake, num_points=500, epsilon=1e-10)

                        all_kl_real.append(kl_real)
                        all_kl_fake.append(kl_fake)

                    stat, p_value = mannwhitneyu(all_kl_real, all_kl_fake, alternative='two-sided')

                    n_real = subsample
                    n_fake = subsample

                    row = {
                        'feature': feature_name, 
                        'raga':raga, 
                        'test':'mann-whitney-u-KL',
                        'stat':stat, 
                        'p_value':p_value,
                        'real_mean':np.mean(all_kl_real),
                        'real_std':np.std(all_kl_real),
                        'fake_mean':np.mean(all_kl_fake),
                        'fake_std':np.std(all_kl_fake),
                        'window_size':window_size,
                        'n_permutations':n_permutations,
                        'n_real':n_real,
                        'n_fake':n_fake
                    }

                elif feature_name=='spectral_flux':
                    real = abs(big_real)
                    fake = abs(np.random.choice(big_fake, size=len(real), replace=False))

                    result = ks_2samp(real, fake, alternative='two-sided')
                    stat, p_value = result.statistic, result.pvalue

                    n_real = len(real)
                    n_fake = len(fake)
                    row = {
                        'feature': feature_name, 
                        'raga':raga, 
                        'test':'kolmogrov-smirnoff', 
                        'stat':stat, 
                        'p_value':p_value,
                        'real_mean':np.mean(real),
                        'real_std':np.std(real),
                        'fake_mean':np.mean(fake),
                        'fake_std':np.std(fake),
                        'window_size':window_size,
                        'n_real':n_real, 
                        'n_fake':n_fake
                    }
                else :
                    real = abs(big_real)
                    fake = abs(np.random.choice(big_fake, size=len(real), replace=False))

                    stat, p_value = ttest_ind(real, fake, equal_var=False)

                    n_real = len(real)
                    n_fake = len(fake)
                    row = {
                        'feature': feature_name, 
                        'raga':raga, 
                        'test':'t-test', 
                        'stat':stat, 
                        'p_value':p_value,
                        'real_mean':np.mean(real),
                        'real_std':np.std(real),
                        'fake_mean':np.mean(fake),
                        'fake_std':np.std(fake),
                        'window_size':window_size,
                        'n_real':n_real, 
                        'n_fake':n_fake
                    }

                results = pd.concat([results, pd.DataFrame([row])], ignore_index=True)

results = results.sort_values(by='p_value')
results['bonferroni_p'] = results['p_value']*n_test
results['significant'] = results['bonferroni_p']<alpha
results.to_csv(cpath(out_dir, 'distributions.csv'), index=False)
results







