annotations_df[annotations_df['value'].isnull()]



def get_raga(track):
    this_meta = metadata[metadata['display_name']==track]
    raga = this_meta['Raga'].values[0]
    return raga

annotations_df['raga'] = annotations_df['track'].apply(get_raga)



pidis = annotations_df[annotations_df['value']!='']


def sorted_counter(values):
    c = Counter(values)
    return c.most_common()  # returns sorted (value, count) list

# Function to get normalized sorted letter counts
def get_normalized_counts(values, position='start'):
    if position == 'start':
        letters = [v[0] for v in values if v]  # First letter
    elif position == 'end':
        letters = [v[-1] for v in values if v]  # Last letter
    else:
        raise ValueError("position must be 'start' or 'end'")
    
    counter = Counter(letters)
    total = sum(counter.values())
    normalized = {k: v / total for k, v in counter.items()}
    # Sort by normalized count descending
    return sorted(normalized.items(), key=lambda x: -x[1])

result = pidis.groupby('raga')['value'].apply(sorted_counter)

starts = pidis.groupby('raga')['value'].apply(lambda x: get_normalized_counts(x, 'start'))
ends   = pidis.groupby('raga')['value'].apply(lambda x: get_normalized_counts(x, 'end'))

# Display
for raga in starts.index:
    print(raga)

    print('Starts')
    for k,v in starts[raga]:
        print(f"{k}: {round(v,2)}")

    print('Ends')
    for k,v in ends[raga]:
        print(f"{k}: {round(v,2)}")
    print()
