from utils import *

pd.set_option('display.max_rows', 500)

tier = 'sancharas'
norm = False
alpha = 0.01
out_path = 'results/distance_analysis.csv'
features_path = 'data/features_final.csv'

df = pd.read_csv(features_path)

def subsample_equal_by_type(df, type_col="type", raga_col="raga", random_state=None):
    # Compute minimum count per raga across types
    min_counts = (
        df.groupby([raga_col, type_col])
          .size()
          .groupby(level=0)
          .min()
    )

    # Subsample each (raga, type) group
    sampled = (
        df.groupby([raga_col, type_col], group_keys=False)
          .apply(
              lambda g: g.sample(
                  n=min_counts.loc[g.name[0]],
                  random_state=random_state
              )
          )
    )

    return sampled.reset_index(drop=True)

results = pd.DataFrame()

for tier in ['sancharas']:
    for tipe in ['start', 'end']:
        
        tier_df = df[(df['tier'].isin([tier,'fake']))]

        if tipe != 'both':
            tier_df = df[(df['type'].isin([tipe, 'fake']))]

        print(f'Tier: {tier}, n_obs={len(tier_df)}')

        ragas = [x for x in metadata['Raga'].unique() if x==x]

        tier_df = subsample_equal_by_type(tier_df)

        print('Normalising distance columns')
        for feature in ['silence_distance','change_point_distance','stability_distance','average_spectral_flux','std_spectral_flux','average_loudness','std_loudness']:
            z_col = feature + '_znorm'
            tier_df[z_col] = tier_df.groupby('track')[feature].transform(
                lambda x: (x - x.mean()) / x.std(ddof=0)
            )

        # SILENCE
        print('Silence analysis')
        test_df = tier_df

        feature = 'silence_distance'
        feature = feature + '_znorm' if norm else feature

        row = {'raga':'all', 'type':tipe, 'tier':tier}

        row.update(analyze_real_vs_fake(test_df, feature))
        
        results = pd.concat([results, pd.DataFrame([row])], ignore_index=True)

        for raga in ragas:
            this_df = test_df[test_df['raga']==raga]
            
            if len(this_df) == 0:
                continue
            row = {'raga':raga, 'type':tipe}

            row.update(analyze_real_vs_fake(this_df, feature))

            results = pd.concat([results, pd.DataFrame([row])], ignore_index=True)


        # STABLE
        print('Stable analysis')
        test_df = tier_df

        feature = 'stability_distance'
        feature = feature + '_znorm' if norm else feature

        row = {'raga':'all', 'type':tipe, 'tier':tier}

        row.update(analyze_real_vs_fake(test_df, feature))

        results = pd.concat([results, pd.DataFrame([row])], ignore_index=True)

        for raga in ragas:
            this_df = test_df[test_df['raga']==raga]
            
            if len(this_df) == 0:
                continue
            row = {'raga':raga, 'type':tipe}

            row.update(analyze_real_vs_fake(this_df, feature))

            results = pd.concat([results, pd.DataFrame([row])], ignore_index=True)

        # CHANGE POINT
        print('Change point analysis')
        test_df = tier_df

        feature = 'change_point_distance'
        feature = feature + '_znorm' if norm else feature

        row = {'raga':'all', 'type':tipe, 'tier':tier}

        row.update(analyze_real_vs_fake(test_df, feature))

        results = pd.concat([results, pd.DataFrame([row])], ignore_index=True)

        for raga in ragas:
            this_df = test_df[test_df['raga']==raga]
            
            if len(this_df) == 0:
                continue

            row = {'raga':raga, 'type':tipe}

            row.update(analyze_real_vs_fake(this_df, feature))

            results = pd.concat([results, pd.DataFrame([row])], ignore_index=True)


        print('Spectral Flux')
        test_df = tier_df

        feature = 'average_spectral_flux'
        #feature = feature + '_znorm' if norm else feature

        row = {'raga':'all', 'type':tipe, 'tier':tier}

        row.update(analyze_real_vs_fake(test_df, feature))

        results = pd.concat([results, pd.DataFrame([row])], ignore_index=True)

        for raga in ragas:
            this_df = test_df[test_df['raga']==raga]
            
            if len(this_df) == 0:
                continue

            row = {'raga':raga, 'type':tipe}

            row.update(analyze_real_vs_fake(this_df, feature))

            results = pd.concat([results, pd.DataFrame([row])], ignore_index=True)


        print('Spectral Flux')
        test_df = tier_df

        feature = 'std_spectral_flux'
        #feature = feature + '_znorm' if norm else feature

        row = {'raga':'all', 'type':tipe, 'tier':tier}

        row.update(analyze_real_vs_fake(test_df, feature))

        results = pd.concat([results, pd.DataFrame([row])], ignore_index=True)

        for raga in ragas:
            this_df = test_df[test_df['raga']==raga]
            
            if len(this_df) == 0:
                continue

            row = {'raga':raga, 'type':tipe}

            row.update(analyze_real_vs_fake(this_df, feature))

            results = pd.concat([results, pd.DataFrame([row])], ignore_index=True)


        print('Spectral Flux')
        test_df = tier_df

        feature = 'average_loudness'
        #feature = feature + '_znorm' if norm else feature

        row = {'raga':'all', 'type':tipe, 'tier':tier}

        row.update(analyze_real_vs_fake(test_df, feature))

        results = pd.concat([results, pd.DataFrame([row])], ignore_index=True)

        for raga in ragas:
            this_df = test_df[test_df['raga']==raga]
            
            if len(this_df) == 0:
                continue

            row = {'raga':raga, 'type':tipe}

            row.update(analyze_real_vs_fake(this_df, feature))

            results = pd.concat([results, pd.DataFrame([row])], ignore_index=True)


        print('Spectral Flux')
        test_df = tier_df

        feature = 'std_loudness'
        #feature = feature + '_znorm' if norm else feature

        row = {'raga':'all', 'type':tipe, 'tier':tier}

        row.update(analyze_real_vs_fake(test_df, feature))

        results = pd.concat([results, pd.DataFrame([row])], ignore_index=True)

        for raga in ragas:
            this_df = test_df[test_df['raga']==raga]
            
            if len(this_df) == 0:
                continue

            row = {'raga':raga, 'type':tipe}

            row.update(analyze_real_vs_fake(this_df, feature))

            results = pd.concat([results, pd.DataFrame([row])], ignore_index=True)

n_test = len(results)

results['bonferroni_p'] = results['p_value']*n_test
results['significant'] = results['bonferroni_p'] < alpha
results['significant_no_bp'] = results['p_value'] < alpha
results = results.sort_values(by='bonferroni_p').reset_index(drop=True)

results.to_csv(cpath(out_path), index=False)

results[results['significant']==True]














    

import pandas as pd
import numpy as np

def summarize_option1(
    df: pd.DataFrame,
    raga_col="raga",
    segment_col="type",
    feature_col="feature",
    real_mean_col="real_mean",
    fake_mean_col="fake_mean",
    stat_col="statistic",
    p_col="bonferroni_p",
    p_thresholds=(1e-3, 1e-6, 1e-12)
) -> pd.DataFrame:
    """
    Produce an effect-focused summary table (Option 1) suitable for academic papers.

    Returns columns:
        Raga | Segment | Feature | Δ Mean (Real–Fake) | t | p (Bonf.)
    """

    out = df.copy()

    # Mean difference
    out["Δ Mean (Real–Fake)"] = (
        out[real_mean_col] - out[fake_mean_col]
    )

    # Format t-statistic
    out["t"] = out[stat_col].round(2)

    # Format p-values for papers
    def format_p(p):
        if p < p_thresholds[2]:
            return f"<{p_thresholds[2]:.0e}"
        elif p < p_thresholds[1]:
            return f"<{p_thresholds[1]:.0e}"
        elif p < p_thresholds[0]:
            return f"<{p_thresholds[0]:.0e}"
        else:
            return f"{p:.2e}"

    out["p (Bonf.)"] = out[p_col].apply(format_p)

    # Select and rename columns
    out = out[
        [raga_col, segment_col, feature_col,
         "Δ Mean (Real–Fake)", "t", "p (Bonf.)"]
    ].rename(columns={
        raga_col: "Raga",
        segment_col: "Segment",
        feature_col: "Feature"
    })

    # Optional: sort by absolute effect size
    out = out.sort_values(
        by="Δ Mean (Real–Fake)",
        key=np.abs,
        ascending=False
    ).reset_index(drop=True)

    return out

df = summarize_option1(results)

df = df[df['Raga']=='all']
del df['Raga']
df = df[["Feature", "Segment", "Δ Mean (Real–Fake)", "t", "p (Bonf.)"]]

df = df.sort_values(by=["Segment","Feature"], ascending=True)
df.sort_values(by=["Feature","p (Bonf.)"])