
from __future__ import annotations

import argparse
import csv
import glob
import re
import sys
from pathlib import Path
from typing import Literal

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np


_DEFAULT_COLORS = {
    'A': '#008000',
    'C': '#0000cc',
    'G': '#ffb300',
    'T': '#cc0000',
}
_FACTORBOOK_COLORS = {
    'A': '#00a000',
    'C': '#0000ff',
    'G': '#ffb000',
    'T': '#ff0000',
}


def _get_text_path(
    letter: str,
    letter_colors: Literal['default', 'factorbook'],
) -> tuple[mpl.path.Path, str]:
    """Returns a unit-height glyph path and its nucleotide color."""
    if letter_colors == 'default':
        colors = _DEFAULT_COLORS
    elif letter_colors == 'factorbook':
        colors = _FACTORBOOK_COLORS
    else:
        raise ValueError(f'Unknown letter color scheme: {letter_colors!r}')

    if letter not in colors:
        raise ValueError(f'No color is defined for letter {letter!r}')

    path = mpl.textpath.TextPath(
        (0, 0), letter, size=1,
        prop=mpl.font_manager.FontProperties(family='DejaVu Sans', weight='bold'),
    )
    bounds = path.get_extents()
    if bounds.width == 0 or bounds.height == 0:
        raise ValueError(f'Could not construct a glyph for letter {letter!r}')
    transform = (
        mpl.transforms.Affine2D()
        .translate(-bounds.xmin, -bounds.ymin)
        .scale(1.0 / bounds.width, 1.0 / bounds.height)
    )
    return path.transformed(transform), colors[letter]

def seqlogo(
    letter_heights: np.ndarray,
    alphabet: str = 'ACGT',
    one_based: bool = True,
    start: int = 0,
    ax: mpl.axes.Axes | None = None,
    letter_colors: Literal['default', 'factorbook'] = 'default',
):
    """Sequence logo plot.
    
    Args:
      letter_heights: 2D array with shape (sequence length, len(alphabet)) shape.
        Positive values indicate that a logo element extends above the horizontal
        axis, and negative values indicate that the element extends below.
      alphabet: Alphabet corresponding to the channel axis of `letter_heights`.
      one_based: If True, plot letters at 1-based coordinates: first letter will
        be centered at 1. If False, the first letter will be between 0 and 1.
      start: Interval start.
      ax: matplotlib axis to add figures to.
      letter_colors: Name of the color scheme to use for coloring each letter.
        Must be one of 'default', a scheme consistent with weblogo
        (https://github.com/gecrooks/weblogo/blob/master/weblogo/logo.py#L136) or
        'factorbook', a scheme consistent with Factorbook
        (https://www.factorbook.org/).
    """
    ax = ax if ax is not None else plt.gca()

    if letter_heights.ndim != 2:
      raise ValueError(
          'Expecting a 2D matrix of shape (sequence_length, len(alphabed))'
      )
    if letter_heights.shape[1] != len(alphabet):
      raise ValueError('Last axis needs to match len(alphabet)')

    globscale = 1.35
    paths = []
    facecolors = []

    for x_offset, heights in enumerate(letter_heights):
      last_positive_y = 0.0
      last_negative_y = 0.0
      x = start + x_offset + 0.5 + 0.5 * one_based

      for height, letter in sorted(zip(heights, alphabet)):
        if height == 0:
          continue
        # Start with lowest height and keep track of the last y coordinate.
        if height > 0:
          y_position = last_positive_y
          last_positive_y += height
        else:
          y_position = last_negative_y
          last_negative_y += height

        base_path, letter_color = _get_text_path(letter, letter_colors)

        transform = (
            mpl.transforms.Affine2D()
            .scale(globscale, height * globscale)
            .translate(x, y_position)
        )
        paths.append(base_path.transformed(transform))
        facecolors.append(letter_color)

    if paths:
      collection = mpl.collections.PathCollection(
          paths,
          facecolors=facecolors,
          edgecolors='none',
          linewidths=0,
          transform=ax.transData,
      )
      ax.add_collection(collection)

    # Make sure all letters are displayed.
    ax.autoscale_view()


def plot_seqlogo(
    letter_heights: np.ndarray,
    *,
    start: int = 0,
    output_path: str | Path | None = None,
    title: str | None = None,
    figsize: tuple[float, float] = (15.0, 4.0),
    dpi: int = 300,
    letter_colors: Literal['default', 'factorbook'] = 'default',
    show_axis: bool = True,
) -> None:
    """Plots input-times-gradient values using genomic half-open coordinates."""
    fig, ax = plt.subplots(figsize=figsize)
    seqlogo(
        letter_heights,
        alphabet='ACGT',
        one_based=False,
        start=start,
        ax=ax,
        letter_colors=letter_colors,
    )
    ax.axhline(0, color='#444444', linewidth=0.6)
    ax.set_xlim(start, start + letter_heights.shape[0])
    if show_axis:
        ax.set_xlabel('genomic position (bp; half-open coordinates)')
        ax.set_ylabel('input x gradient')
    else:
        ax.set_axis_off()
    if title:
        ax.set_title(title)
    fig.tight_layout()

    if output_path is None:
        plt.show()
    else:
        fig.savefig(output_path, dpi=dpi, bbox_inches='tight')
    plt.close(fig)


def _parse_region(region: str) -> tuple[str, int, int]:
    """Parses ``chr:start-end`` using the CSV's half-open coordinates."""
    try:
        chrom, coordinates = region.split(':', 1)
        start_raw, end_raw = coordinates.split('-', 1)
        start, end = int(start_raw), int(end_raw)
    except ValueError as exc:
        raise argparse.ArgumentTypeError(
            f'--region must be in the form chr:start-end, got {region!r}'
        ) from exc
    if not chrom or start < 0 or end <= start:
        raise argparse.ArgumentTypeError(
            f'--region must satisfy start >= 0 and end > start, got {region!r}'
        )
    return chrom, start, end


def _chunk_files(pattern: str, expected_prefix: str, extension: str) -> dict[int, Path]:
    """Expands a glob and keys historical saliency filenames by chunk id."""
    paths = sorted(Path(path) for path in glob.glob(pattern))
    if not paths:
        raise FileNotFoundError(f'Pattern matched no files: {pattern!r}')

    chunk_re = re.compile(rf'^{re.escape(expected_prefix)}_(\d+)\.{extension}$')
    chunks: dict[int, Path] = {}
    for path in paths:
        match = chunk_re.match(path.name)
        if match is None:
            raise ValueError(
                f'File {str(path)!r} does not match '
                f'{expected_prefix}_<chunk>.{extension}'
            )
        chunk_id = int(match.group(1))
        if chunk_id in chunks:
            raise ValueError(f'Duplicate {expected_prefix} chunk id {chunk_id}')
        chunks[chunk_id] = path
    return chunks


def _find_containing_row(
    csv_chunks: dict[int, Path],
    chrom: str,
    start: int,
    end: int,
) -> tuple[int, dict[str, str]]:
    """Finds the single CSV row that fully contains ``[start, end)``."""
    matches: list[tuple[int, dict[str, str]]] = []
    required = {'chrom', 'region_start', 'region_end', 'row_start', 'row_end'}

    for filename_chunk_id, csv_path in csv_chunks.items():
        with csv_path.open(newline='', encoding='utf-8-sig') as handle:
            reader = csv.DictReader(handle)
            missing = required.difference(reader.fieldnames or ())
            if missing:
                raise ValueError(
                    f'{csv_path} is missing required columns: {sorted(missing)}'
                )
            for row in reader:
                try:
                    region_start = int(row['region_start'])
                    region_end = int(row['region_end'])
                    row_start = int(row['row_start'])
                    row_end = int(row['row_end'])
                    row_chunk_id = int(row.get('chunk_id') or filename_chunk_id)
                except (TypeError, ValueError) as exc:
                    raise ValueError(f'Invalid numeric fields in {csv_path}: {row}') from exc

                if row_chunk_id != filename_chunk_id:
                    raise ValueError(
                        f'Chunk id mismatch in {csv_path}: filename has '
                        f'{filename_chunk_id}, row has {row_chunk_id}'
                    )
                if row_end - row_start != region_end - region_start:
                    raise ValueError(
                        f'Coordinate/row span mismatch in {csv_path}: {row}'
                    )
                if row['chrom'] == chrom and region_start <= start and end <= region_end:
                    matches.append((filename_chunk_id, row))

    if not matches:
        raise ValueError(
            f'No CSV region fully contains {chrom}:{start}-{end}; '
            'queries may not cross region boundaries.'
        )
    if len(matches) > 1:
        locations = [
            f"chunk {chunk_id}, {row['chrom']}:{row['region_start']}-{row['region_end']}"
            for chunk_id, row in matches
        ]
        raise ValueError(
            f'Query {chrom}:{start}-{end} is contained by multiple CSV rows: '
            + '; '.join(locations)
        )
    return matches[0]


def load_inputxgrad(
    gradient_pattern: str,
    embedding_pattern: str,
    csv_pattern: str,
    region: str,
) -> tuple[np.ndarray, int, int, str]:
    """Loads and slices the unique saliency record containing ``region``."""
    gradients = _chunk_files(gradient_pattern, 'gradients_ordered', 'npy')
    embeddings = _chunk_files(embedding_pattern, 'embeddings_ordered', 'npy')
    csv_chunks = _chunk_files(csv_pattern, 'saliency_chunk', 'csv')
    if gradients.keys() != embeddings.keys() or gradients.keys() != csv_chunks.keys():
        raise ValueError(
            'Gradient, embedding, and CSV patterns must resolve to identical chunk ids; '
            f'got gradients={sorted(gradients)}, embeddings={sorted(embeddings)}, '
            f'csv={sorted(csv_chunks)}'
        )

    chrom, start, end = _parse_region(region)
    chunk_id, row = _find_containing_row(csv_chunks, chrom, start, end)
    gradient = np.load(gradients[chunk_id], mmap_mode='r')
    embedding = np.load(embeddings[chunk_id], mmap_mode='r')
    if gradient.shape != embedding.shape:
        raise ValueError(
            f'Chunk {chunk_id} gradient/embedding shapes differ: '
            f'{gradient.shape} != {embedding.shape}'
        )
    if gradient.ndim != 2 or gradient.shape[1] != 4:
        raise ValueError(
            f'Expected chunk {chunk_id} arrays with shape (positions, 4), '
            f'got {gradient.shape}'
        )

    region_start = int(row['region_start'])
    array_start = int(row['row_start']) + (start - region_start)
    array_end = array_start + (end - start)
    if array_start < int(row['row_start']) or array_end > int(row['row_end']):
        raise ValueError('Internal error: query slice falls outside its matched CSV row')
    if array_end > gradient.shape[0]:
        raise ValueError(
            f'CSV row points beyond chunk {chunk_id} array length {gradient.shape[0]}'
        )

    values = np.asarray(embedding[array_start:array_end]) * np.asarray(
        gradient[array_start:array_end]
    )
    return values, start, end, chrom


def _run_inputxgrad(args: argparse.Namespace) -> int:
    """CLI entry: resolve a genomic interval and render its sequence logo."""
    try:
        values, start, end, chrom = load_inputxgrad(
            args.gradient_pattern,
            args.embedding_pattern,
            args.csv_pattern,
            args.region,
        )
        plot_seqlogo(
            values,
            start=start,
            output_path=args.output,
            title=args.title or f'{chrom}:{start}-{end}',
            figsize=(args.figwidth, args.figheight),
            dpi=args.dpi,
            letter_colors=args.letter_colors,
            show_axis=not args.no_axis,
        )
    except (argparse.ArgumentTypeError, FileNotFoundError, OSError, ValueError) as exc:
        print(f'inputxgrad: error: {exc}', file=sys.stderr)
        return 1

    if args.output:
        print(f'Saved input x gradient sequence logo to {args.output}')
    else:
        print(f'Plotted input x gradient sequence logo for {chrom}:{start}-{end}.')
    return 0
