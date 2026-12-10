import numpy as np
import matplotlib.pyplot as plt
from scipy.stats import gaussian_kde
import tqdm
import scienceplots

plt.style.use('science')



def circular_shift(data, shift, period=1200):
    return (data - shift) % period

def circular_mean(data, period=1200):
    angles = 2 * np.pi * data / period
    mean_angle = np.angle(np.mean(np.exp(1j * angles)))
    return (mean_angle % (2 * np.pi)) * period / (2 * np.pi)

def circular_kde(data, period=1200, bw_method=None):
    # Extend data by ±period to handle boundary effects
    data_ext = np.concatenate([data - period, data, data + period])
    kde = gaussian_kde(data_ext, bw_method=bw_method)
    return kde


def plot_real_fake_pitch(
    real_values,
    fake_values,
    path,
    raga='',
    xlim=(0, 1200),
    label_dict=None,
    bw_method='pooled',
    n_boot=200,
    random_state=0,
    bw_scale=0.5,
    period=1200,
    align_peak=True
):
    rng = np.random.default_rng(random_state)

    # Prepare data
    real_values = np.asarray(real_values) % period
    fake_values = np.asarray(fake_values) % period

    n = min(len(real_values), len(fake_values))
    real_plot = rng.choice(real_values, size=n, replace=False)
    fake_plot = rng.choice(fake_values, size=n, replace=False)

    # Shared bandwidth
    if bw_method == 'pooled':
        pooled = np.concatenate([real_plot, fake_plot])
        base_kde = gaussian_kde(pooled)
        bw = base_kde.factor * bw_scale
        bw_method_used = lambda _: bw
    else:
        bw_method_used = bw_method

    # Circular KDE helper
    def circular_kde(data):
        data_ext = np.concatenate([data - period, data, data + period])
        return gaussian_kde(data_ext, bw_method=bw_method_used)

    # Compute KDE normally
    kde_real = circular_kde(real_plot)
    kde_fake = circular_kde(fake_plot)

    x = np.linspace(0, period, 1000)
    y_real = kde_real(x) + kde_real(x - period) + kde_real(x + period)
    y_fake = kde_fake(x) + kde_fake(x - period) + kde_fake(x + period)

    # Correct left shift using circular mean
    def circular_mean_from_kde(x, y):
        angles = 2 * np.pi * x / period
        mean_angle = np.angle(np.sum(np.exp(1j*angles) * y))
        return (mean_angle % (2*np.pi)) * period / (2*np.pi)

    shift_real = 17#(period/2 - circular_mean_from_kde(x, y_real)) % period
    shift_fake = 17#(period/2 - circular_mean_from_kde(x, y_fake)) % period
    
    # Use average shift
    shift = (shift_real + shift_fake)/2

    # Rotate grid for plotting
    x = (x + shift) % period
    order = np.argsort(x)
    x = x[order]
    y_real = y_real[order]
    y_fake = y_fake[order]


    # Plot
    plt.figure(figsize=(8, 3))
    plt.fill_between(x, y_real, color='darkgreen', alpha=0.05)
    plt.plot(x, y_real, color='darkgreen', label='Boundaries')
    plt.fill_between(x, y_fake, color='#CC5500', alpha=0.05)
    plt.plot(x, y_fake, color='#CC5500', label='Raga')

    # Axis formatting
    if xlim:
        plt.xlim(xlim)

    if label_dict:
        current_xlim = plt.xlim()
        valid_ticks = sorted(k for k in label_dict if current_xlim[0] <= k <= current_xlim[1])
        if valid_ticks:
            plt.xticks(valid_ticks, [label_dict[k] for k in valid_ticks])
        plt.grid(axis='x', linestyle='--', linewidth=0.5, alpha=0.3)

    plt.ylabel('Density')
    plt.xlabel('Pitch in cents as svara positions')
    plt.title(raga.capitalize())
    plt.legend()
    plt.tight_layout()
    plt.savefig(path)
    plt.close()




plot_real_fake(
    real_values=raga_vals, 
    fake_values=boundary_vals, 
    path=path, 
    raga=raga, 
    xlim=None, 
    label_dict=label_dict, 
    bw_scale=0.1, 
    bw_method='pooled')