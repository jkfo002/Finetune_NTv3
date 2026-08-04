# Copyright 2024 Google LLC.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#      http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Utilities for working with transcripts."""

from __future__ import annotations

import collections
import copy
import dataclasses
import functools
import sys
from typing import Any

import pandas as pd

# ============================================================================
# StringTie-style GTF reading and transcript structure visualization.
#
# This section is self-contained: it does NOT use the `genome` module and does
# not depend on the `Transcript`/`TranscriptExtractor` classes above. It targets
# StringTie GTF files that contain only `transcript` and `exon` features.
# ============================================================================


@dataclasses.dataclass
class SimpleExon:
    """A single exon as a half-open genomic interval (0-based coordinates)."""

    start: int
    end: int

    @property
    def width(self) -> int:
        return self.end - self.start


@dataclasses.dataclass
class SimpleTranscript:
    """A lightweight transcript record (no dependency on `genome`).

    Attributes:
    transcript_id: transcript id taken from the GTF attributes.
    gene_id: optional gene id taken from the GTF attributes.
    chromosome: chromosome / contig name.
    strand: strand character, either '+' or '-'.
    exons: list of `SimpleExon` sorted ascending by genomic coordinate,
      regardless of strand. Overlapping/touching exons are merged.
    """

    transcript_id: str
    gene_id: str | None
    chromosome: str
    strand: str
    exons: list[SimpleExon]

    @property
    def start(self) -> int:
        """0-based start of the transcript (first exon start)."""
        return self.exons[0].start

    @property
    def end(self) -> int:
        """Half-open end of the transcript (last exon end)."""
        return self.exons[-1].end

    @property
    def introns(self) -> list[tuple[int, int]]:
        """Intron coordinates as (start, end) half-open intervals."""
        return [
            (self.exons[i - 1].end, self.exons[i].start)
            for i in range(1, len(self.exons))
        ]

    @property
    def is_negative_strand(self) -> bool:
        return self.strand == '-'

    def overlaps(self, start: int, end: int) -> bool:
        """Returns True if [start, end) overlaps this transcript."""
        return self.start < end and self.end > start


def _merge_exons(exons: list[SimpleExon]) -> list[SimpleExon]:
    """Merges overlapping or touching exons (assumed sorted by start)."""
    if not exons:
        return []
    merged = [SimpleExon(exons[0].start, exons[0].end)]
    for exon in exons[1:]:
        last = merged[-1]
        if exon.start <= last.end:
            last.end = max(last.end, exon.end)
        else:
            merged.append(SimpleExon(exon.start, exon.end))
    return merged


def _iter_all_features(features):
    """Yields every feature and its sub_features (flattens bcbio-gff grouping).

    bcbio-gff groups GTF rows sharing `transcript_id` under an `inferred_parent`
    feature, placing the original `transcript`/`exon` rows into `sub_features`.
    Flattening lets us handle both grouped and flat output uniformly.
    """
    for feature in features:
        yield feature
        sub = getattr(feature, 'sub_features', None) or []
        for sub_feature in sub:
            yield sub_feature


def read_stringtie_gtf(gtf_path: str) -> dict[str, SimpleTranscript]:
    """Reads a StringTie-style GTF and returns transcripts keyed by id.

    Only `transcript` and `exon` features are consumed. Coordinates are stored
    0-based half-open. Transcripts without any exon are skipped.

    Args:
      gtf_path: path to a GTF file (StringTie or compatible).

    Returns:
    A dict mapping transcript_id -> SimpleTranscript.
    """
    from BCBio import GFF

    transcripts: dict[str, SimpleTranscript] = {}
    for rec in GFF.parse(gtf_path):
        chromosome = rec.id
        for feature in _iter_all_features(rec.features):
            ftype = feature.type
            qualifiers = feature.qualifiers or {}
            transcript_id = (qualifiers.get('transcript_id') or [None])[0]
            if transcript_id is None:
              # inferred_parent rows and non-transcript features are skipped.
                continue
            gene_id = (qualifiers.get('gene_id') or [None])[0]
            strand_int = feature.location.strand
            strand = '-' if (strand_int is not None and strand_int < 0) else '+'
            start = int(feature.location.start)
            end = int(feature.location.end)

            obj = transcripts.get(transcript_id)
            if obj is None:
                obj = SimpleTranscript(
                    transcript_id, gene_id, chromosome, strand, []
                )
                transcripts[transcript_id] = obj
            elif obj.gene_id is None:
                obj.gene_id = gene_id

            if ftype in ('transcript', 'mRNA'):
              # The transcript row authoritatively defines strand/coordinate.
                obj.strand = strand
                continue
            if ftype == 'exon':
                obj.exons.append(SimpleExon(start, end))

    # Drop transcripts without exons; sort & merge exons.
    cleaned: dict[str, SimpleTranscript] = {}
    for tid, transcript in transcripts.items():
        if not transcript.exons:
            continue
        transcript.exons.sort(key=lambda e: (e.start, e.end))
        transcript.exons = _merge_exons(transcript.exons)
        cleaned[tid] = transcript
    return cleaned


def select_transcripts_by_id(
    transcripts: dict[str, SimpleTranscript], transcript_id: str
) -> list[SimpleTranscript]:
    """Returns all transcripts overlapping the span of `transcript_id`."""
    if transcript_id not in transcripts:
        raise KeyError(f'transcript_id {transcript_id!r} not found in GTF.')
    ref = transcripts[transcript_id]
    return [
        t
        for t in transcripts.values()
        if t.chromosome == ref.chromosome and t.overlaps(ref.start, ref.end)
    ]


def select_transcripts_by_region(
    transcripts: dict[str, SimpleTranscript],
    chromosome: str,
    start: int,
    end: int,
) -> list[SimpleTranscript]:
    """Returns all transcripts overlapping [start, end) on `chromosome`."""
    return [
        t
        for t in transcripts.values()
        if t.chromosome == chromosome and t.overlaps(start, end)
    ]


def select_transcripts_by_gene(
    transcripts: dict[str, SimpleTranscript], gene_id: str
) -> list[SimpleTranscript]:
    """Returns all transcripts overlapping the span of all `gene_id` records."""
    matches = [t for t in transcripts.values() if t.gene_id == gene_id]
    if not matches:
        raise KeyError(f'gene_id {gene_id!r} not found in GTF.')
    chromosome = matches[0].chromosome
    lo = min(t.start for t in matches)
    hi = max(t.end for t in matches)
    return [
        t
        for t in transcripts.values()
        if t.chromosome == chromosome and t.overlaps(lo, hi)
    ]


def plot_transcripts(
    transcripts: list[SimpleTranscript],
    output_path: str | None = None,
    title: str | None = None,
    figsize: tuple[float, float] | None = None,
    exon_height: float = 0.35,
    dpi: int = 300,
    exon_color: str = '#3b6fb5',
    intron_color: str = '#555555',
    label_fontsize: int = 8,
    show_axis: bool = True,
) -> None:
    """Plots transcript structures as one horizontal track per transcript.

    Each transcript is drawn on its own track: exons are filled rectangles and
    introns are thin lines carrying directional chevrons that indicate the strand.
    The transcript id is labeled to the right of each track. The bottom x-axis
    shows genomic coordinates.

    Args:
      transcripts: list of `SimpleTranscript` to plot (must share one chromosome).
      output_path: if given, save the figure to this path (PNG at `dpi`); if None,
        call `plt.show()` interactively.
      title: optional figure title.
      figsize: optional (width, height) in inches. Auto-sized when None.
      exon_height: height of the exon rectangles, in track units.
      dpi: output resolution.
      exon_color: fill color for exons.
      intron_color: color of the intron line and strand chevrons.
      label_fontsize: font size for the transcript id labels.
      show_axis: if True, show the genomic coordinate axis; if False, hide it.
      """
    import matplotlib

    if output_path:
        matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from matplotlib.patches import Rectangle

    if not transcripts:
        raise ValueError('No transcripts to plot.')

    chromosomes = {t.chromosome for t in transcripts}
    if len(chromosomes) > 1:
        raise ValueError(
            'All transcripts must be on the same chromosome, got: '
            f'{sorted(chromosomes)}'
        )

      # Stable top-to-bottom layout by genomic start.
    ordered = sorted(transcripts, key=lambda t: (t.start, t.end))
    n = len(ordered)

    global_start = min(t.start for t in ordered)
    global_end = max(t.end for t in ordered)
    span = max(global_end - global_start, 1)
    pad = span * 0.02
    xlim_low = global_start - pad
    xlim_high = global_end + pad

    if figsize is None:
        figsize = (12, max(2.0, 0.55 * n + 1.0))

    fig, ax = plt.subplots(figsize=figsize)
    # Reserve right margin for transcript id labels (x in axes coords).
    fig.subplots_adjust(left=0.05, right=0.80, top=0.92, bottom=0.14)

    # Chevron size in data units, visually fixed relative to plot width.
    chevron_w = (xlim_high - xlim_low) * 0.005
    chevron_h = exon_height * 0.45

    for i, transcript in enumerate(ordered):
        y = n - i  # track center, integer positions top-to-bottom

        # Intron backbone across the whole transcript span.
        ax.plot(
            [transcript.start, transcript.end],
            [y, y],
            color=intron_color,
            linewidth=0.8,
            zorder=1,
        )

        # Strand-direction chevrons along the backbone.
        frac = (transcript.end - transcript.start) / (xlim_high - xlim_low)
        n_arrows = max(1, int(frac * 30))
        step = (transcript.end - transcript.start) / (n_arrows + 1)
        for k in range(n_arrows):
            xc = transcript.start + step * (k + 1)
            if transcript.is_negative_strand:
                ax.plot(
                    [xc + chevron_w, xc, xc + chevron_w],
                    [y - chevron_h, y, y + chevron_h],
                    color=intron_color,
                    linewidth=0.7,
                    zorder=1,
                )
            else:
                ax.plot(
                    [xc - chevron_w, xc, xc - chevron_w],
                    [y - chevron_h, y, y + chevron_h],
                    color=intron_color,
                    linewidth=0.7,
                    zorder=1,
                )

            # Exons as filled rectangles.
        for exon in transcript.exons:
            ax.add_patch(
                Rectangle(
                    (exon.start, y - exon_height / 2),
                    exon.width,
                    exon_height,
                    facecolor=exon_color,
                    edgecolor='none',
                    zorder=2,
                )
            )

          # Transcript id label pinned to the right (x in axes coords, y in data).
        ax.text(
            1.01,
            y,
            transcript.transcript_id,
            transform=ax.get_yaxis_transform(),
            va='center',
            ha='left',
            fontsize=label_fontsize,
        )

    ax.set_xlim(xlim_low, xlim_high)
    ax.set_ylim(0.4, n + 0.6)
    ax.set_yticks([])
    if show_axis:
        ax.set_xlabel(f'{ordered[0].chromosome} position (bp)')
        ax.ticklabel_format(style='plain', axis='x')
    else:
        ax.set_xticks([])
    for spine in ('top', 'right', 'left'):
        ax.spines[spine].set_visible(False)
    if title:
        ax.set_title(title)

    if output_path:
        fig.savefig(output_path, dpi=dpi, bbox_inches='tight')
        plt.close(fig)
    else:
        plt.show()

def _parse_region(region: str) -> tuple[str, int, int]:
    """Parses 'chr:start-end' (1-based inclusive) into (chr, start0based, end)."""
    try:
        chrom, coords = region.split(':', 1)
        start_str, end_str = coords.split('-', 1)
    except ValueError as exc:
        raise argparse.ArgumentTypeError(
                f'--region must be in the form chr:start-end (1-based inclusive), '
                f'got {region!r}'
        ) from exc
    try:
        start_1b = int(start_str)
        end_1b = int(end_str)
    except ValueError as exc:
        raise argparse.ArgumentTypeError(
                f'--region start/end must be integers, got {region!r}'
        ) from exc
    if start_1b < 1 or end_1b < start_1b:
        raise argparse.ArgumentTypeError(
                f'--region must satisfy 1 <= start <= end, got {region!r}'
        )
    # Convert 1-based inclusive -> 0-based half-open [start, end).
    return chrom, start_1b - 1, end_1b

def _run_transcript(args: argparse.Namespace) -> int:
    """Reads a GTF, selects transcripts by the chosen query, and plots them."""
    transcripts = read_stringtie_gtf(args.gtf)
    if not transcripts:
        print(f'Warning: no transcripts (with exons) found in {args.gtf!r}.',
                    file=sys.stderr)

    if args.transcript_id:
        selected = select_transcripts_by_id(transcripts, args.transcript_id)
        title = args.title or f'{args.transcript_id} (span: {len(selected)} tx)'
    elif args.region:
        chrom, start, end = _parse_region(args.region)
        selected = select_transcripts_by_region(transcripts, chrom, start, end)
        title = args.title or f'{chrom}:{start + 1}-{end} ({len(selected)} tx)'
    else:    # args.gene_id
        selected = select_transcripts_by_gene(transcripts, args.gene_id)
        title = args.title or f'{args.gene_id} (span: {len(selected)} tx)'

    if not selected:
        print('No transcripts matched the query; nothing to plot.', file=sys.stderr)
        return 1

    figsize = None
    if args.figwidth is not None or args.figheight is not None:
        width = args.figwidth if args.figwidth is not None else 12.0
        height = args.figheight if args.figheight is not None else max(
                2.0, 0.55 * len(selected) + 1.0
        )
        figsize = (width, height)

    plot_transcripts(
            selected,
            output_path=args.output,
            title=title,
            figsize=figsize,
            dpi=args.dpi,
            exon_color=args.exon_color,
            intron_color=args.intron_color,
            show_axis=not args.no_axis,
    )

    if args.output:
        print(f'Saved {len(selected)} transcript(s) to {args.output}')
    else:
        print(f'Plotted {len(selected)} transcript(s).')
    return 0