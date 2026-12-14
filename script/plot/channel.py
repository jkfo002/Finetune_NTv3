
import matplotlib.pyplot as plt
import numpy as np

EXPERT_CMAP_COLORS = [
    "#1f77b4",
    "#ff7f0e",
    "#2ca02c",
    "#d62728",
    "#9467bd",
    "#8c564b",
    "#e377c2",
    "#7f7f7f",
    "#bcbd22",
    "#17becf",
    "#aec7e8",
    "#ffbb78",
]
def visualization_channels(
    targets, preds,
    save_path=None,
    channels=None,
    ylim=None,
    channel_names=None,
    target_color="#779a92",
    pred_color="#9aadbe",
    fontsize=10,
    dpi=300,
    axis_off=True,
    channel_height=4,
    pic_width=15,
    also_pdf=False,
   ):

    """
    targets: (1, len, channels)
    preds: (1, len, channels)
    channel_names: optional list of names for each channel; if None, use sequential numbering.
    axis_off: whether to turn off axis labels and ticks.
    dpi: dpi of the saved figure.
    fontsize: fontsize of the text.
    """
    assert targets.shape == preds.shape, "targets and preds must have the same shape"
    assert targets.shape[0] == 1, "targets and preds must have batch size of 1"
    assert preds.shape[0] == 1, "targets and preds must have batch size of 1"

    if channels is None:
        num_panels = targets.shape[-1]
        indices = list(range(num_panels))
    else:
        num_panels = len(channels)
        indices = list(channels)

    if channel_names is None:
        channel_names = [f"channel {i + 1}" for i in range(num_panels)]
    else:
        channel_names = list(channel_names)
        if len(channel_names) != num_panels:
            raise ValueError(
                f"channel_names length ({len(channel_names)}) must match number of panels ({num_panels})"
            )

    plt.figure(figsize=(pic_width, channel_height * num_panels))
    last_idx = num_panels * 2  # the bottom-most subplot
    for i, idx in enumerate(indices):
        plot_target = targets.squeeze(0)[:, idx]
        plot_pred = preds.squeeze(0)[:, idx]

        for j, (data, color, label) in enumerate((
                (plot_target, target_color, 'Target'),
                (plot_pred, pred_color, 'Pred'),
        )):
            subplot_idx = i * 2 + 1 + j
            plt.subplot(num_panels * 2, 1, subplot_idx)
            plt.plot(data, color=color)
            ax = plt.gca()
            ax.text(
                0.05, 0.9, f'{label} {channel_names[i]}',
                transform=ax.transAxes,
                fontsize=fontsize, color=color,
            )
            if axis_off:
                # Hide y-axis; keep x-axis only on the bottom-most subplot.
                ax.yaxis.set_visible(False)
                ax.spines['left'].set_visible(False)
                ax.spines['right'].set_visible(False)
                ax.spines['top'].set_visible(False)
                if subplot_idx == last_idx:
                    ax.set_xlabel('position (bp)')
                else:
                    ax.tick_params(axis='x', labelbottom=False)

    if ylim is not None:
        for ax in plt.gcf().axes:
            ax.set_ylim(ylim)

    if save_path is not None:
        plt.savefig(save_path, dpi=300)
        if also_pdf:
            plt.savefig(str(save_path).rsplit(".", 1)[0] + ".pdf")
    else:
        plt.show()
    plt.close()

def visualization_channels_means(
    targets: np.ndarray,
    preds: np.ndarray,
    mean_order: dict,
    save_path=None,
    channels=None,
    ylim=None,
    target_color="#779a92",
    pred_color="#9aadbe",
    fontsize=10,
    dpi=300,
    axis_off=True,
    channel_height=4,
    pic_width=15,
    also_pdf=False,
):
    """Means replicates within both target and pred channels, then plots them.

    Args:
        targets: (1, len, channels).
        preds: (1, len, channels).
        mean_order: dict mapping a mean-channel name to the list of replicate
            channel indices that should be averaged into it.
        save_path / channels / ylim / styling kwargs: forwarded to
            `visualization_channels` (same defaults).
        also_pdf: additionally save the same figure as a PDF next to save_path.
    """
    assert targets.shape == preds.shape, "targets and preds must have the same shape"
    assert targets.shape[0] == 1, "targets and preds must have batch size of 1"
    assert preds.shape[0] == 1, "targets and preds must have batch size of 1"
    _, seq_len, _ = targets.shape

    mean_channels = list(mean_order.keys())
    mean_target = np.zeros((1, seq_len, len(mean_channels)))
    mean_pred = np.zeros((1, seq_len, len(mean_channels)))

    for i, mc in enumerate(mean_channels):
        select_channel = mean_order[mc]
        mean_target[:, :, i] = targets[:, :, select_channel].mean(axis=-1)
        mean_pred[:, :, i] = preds[:, :, select_channel].mean(axis=-1)

    visualization_channels(
        mean_target,
        mean_pred,
        save_path=save_path,
        channels=channels,
        ylim=ylim,
        channel_names=mean_channels,
        target_color=target_color,
        pred_color=pred_color,
        fontsize=fontsize,
        dpi=dpi,
        axis_off=axis_off,
        channel_height=channel_height,
        pic_width=pic_width,
        also_pdf=also_pdf,
    )


def _run_channel(args):
    """CLI entry: load arrays + mean_order, then call `visualization_channels_means`."""
    targets = np.load(args.target_npy)
    preds = np.load(args.pred_npy)

    import toml
    mean_order = toml.load(args.mean_order_path)

    visualization_channels_means(
        targets,
        preds,
        mean_order=mean_order,
        save_path=args.output,
        ylim=args.ylim,
        target_color=args.target_color,
        pred_color=args.pred_color,
        fontsize=args.fontsize,
        dpi=args.dpi,
        axis_off=args.no_axis,
        channel_height=args.channel_height,
        pic_width=args.pic_width,
    )