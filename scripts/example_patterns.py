
#this_track = "Performer1_Sess2_Atana"

#t1 = 42
#t2 = 52





#this_track = "Performer1_Sess2_Atana"

#t1 = 92
#t2 = 99






##### This one
#this_track = "Performer2_Sess1_Bhairavi"

#t1 = 111
#t2 = 123



















import numpy as np
import matplotlib.pyplot as plt
import scienceplots

def plot_stacked_timeseries(
    time_series,
    annot_indices,
    y_labels,
    t_in,
    t_out,
    path,
    stab=None,
    fig_size=(8, 10),
    vlines=None,
    y_tick_map_first=None,
):
    """
    Plot stacked time series with shared x-axis using scienceplots styling.
    Optionally, draw vertical lines at specified times.

    The first time series will have red regions wherever `stab` series is 1.
    
    Parameters
    ----------
    time_series : list of np.ndarray
        List of 2D numpy arrays of shape (N, 2), where column 0 is time and column 1 is the feature.
    y_labels : list of str
        Y-axis labels for each subplot.
    t_in : float
        Start time (seconds).
    t_out : float
        End time (seconds).
    path : str
        File path to save the figure.
    stab : np.ndarray, optional
        2D array of shape (N, 2) with 0/1 values. Used to color first time series red where stab==1.
    fig_size : tuple
        Figure size (width, height).
    vlines : list of float, optional
        Times (in seconds) where faint vertical red lines will be drawn (start, end pairs).
    y_tick_map_first : dict, optional
        Dictionary {value: label} to replace y-axis ticks on the first subplot.
    """

    if len(time_series) != len(y_labels):
        raise ValueError("time_series and y_labels must have the same length.")

    colors = ["#297045", "#ECBA82", "#A4778B", "#1D4E89"]

    plt.style.use(["science", "grid"])

    fig, axes = plt.subplots(
        len(time_series),
        1,
        sharex=True,
        figsize=fig_size,
        constrained_layout=True
    )

    for i, (ax, data, label) in enumerate(zip(axes, time_series, y_labels)):
        t = data[:, 0]
        y = data[:, 1]

        mask = (t >= t_in) & (t <= t_out)
        t_masked = t[mask]
        y_masked = y[mask]

        # Special handling for first time series with stab
        if i == 0 and stab is not None:
            stab_masked = stab[mask, 1]  # 0/1 values
            normal_color = colors[i % len(colors)]
            red_color = "red"

            in_red = False
            start_idx = 0
            for idx in range(len(t_masked)):
                if stab_masked[idx] == 1 and not in_red:
                    if start_idx < idx:
                        ax.plot(t_masked[start_idx:idx], y_masked[start_idx:idx], color=normal_color, linewidth=1)
                    start_idx = idx
                    in_red = True
                elif stab_masked[idx] == 0 and in_red:
                    ax.plot(t_masked[start_idx:idx], y_masked[start_idx:idx], color=red_color, linewidth=1)
                    start_idx = idx
                    in_red = False

            final_color = red_color if in_red else normal_color
            ax.plot(t_masked[start_idx:], y_masked[start_idx:], color=final_color, linewidth=1)
            
            # Annotate specific indices with small round dots
            if annot_indices is not None:
                # Filter indices to those within t_in and t_out
                valid_indices = [idx for idx in annot_indices if t_in <= t[idx] <= t_out]
                if valid_indices:
                    ax.scatter(
                        t[valid_indices],
                        y[valid_indices],
                        facecolor='white',   # fill color
                        edgecolor='black', 
                        s=10,        # size of dots
                        zorder=5,
                        marker='o'
                    )
        else:
            ax.plot(t_masked, y_masked, color=colors[i % len(colors)], linewidth=1)

        # Vertical shaded regions
        if vlines is not None:
            if len(vlines) % 2 != 0:
                raise ValueError("vlines must contain an even number of values (start, end pairs).")
            
            if i == 0 and y_tick_map_first is not None:
                values = list(y_tick_map_first.keys())
                labels = list(y_tick_map_first.values())
                ax.set_yticks(values)
                ax.set_yticklabels(labels)

            for v_start, v_end in zip(vlines[::2], vlines[1::2]):
                start = max(v_start, t_in)
                end = min(v_end, t_out)

                if start < end:
                    ax.axvspan(start, end, color="lightgrey", alpha=0.2, linewidth=0, zorder=0)

                if t_in <= v_start <= t_out:
                    ax.axvline(x=v_start, color="darkred", linestyle="--", alpha=0.5, linewidth=1)
                if t_in <= v_end <= t_out:
                    ax.axvline(x=v_end, color="darkred", linestyle="--", alpha=0.5, linewidth=1)

        ax.set_ylabel(label, fontsize=12)
        ax.grid(True, linestyle="--", linewidth=0.3, alpha=0.5)

    axes[-1].set_xlabel("Time [s]", fontsize=12)

    plt.savefig(path, dpi=300)
    plt.close("all")








bhairavi_svaras = {
    0:"S",
    200:"R2",
    300:"G2",
    500:"M1",
    700:"P",
    800:"D1",
    900:"D2",
    1000:"N2",
    1200:"S"
}



cp = get_change_points(pitch_track[:,1], prom=80)

plot_stacked_timeseries(
    [pitch_track[:-1], loudness_track[:-1], sf_track[:-1]],
    cp,
    ['Pitch in cents \nas svara positions', "Change in \n Loudness", 'Spectral Flux'],
    t1,
    t2,
    'test.png',
    stability_track,
    (8,6),
    [111.36, 116.57, 118.25, 122.66],
    bhairavi_svaras
)