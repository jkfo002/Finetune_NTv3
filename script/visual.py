"""Command-line interface for visualization tools.

Each visualization backend is exposed as a subcommand. Currently supported:

  transcript   Plot transcript structures from a StringTie-style GTF.
  channel      Plot per-channel target/prediction tracks.
  inputxgrad   (reserved) Plot input-times-gradient sequence logos.

The `transcript` subcommand reads a GTF (only `transcript` and `exon`
features), selects transcripts by one of three mutually-exclusive queries,
and renders their structures to an image. All reading/plotting logic lives
in `plot/transcript.py`; this file only wires up argparse + the query/plot
calls.

Usage
-----
# By transcript id: plot all transcripts overlapping the span of one transcript.
python visual.py transcript transcripts.gtf --transcript-id MSTRG.1.1 -o out.png

# By genomic region (1-based inclusive, as in GTF / IGV / UCSC):
python visual.py transcript transcripts.gtf --region chr1:1001-5000 -o out.png

# By gene id: plot all transcripts overlapping the span of the gene's transcripts.
python visual.py transcript transcripts.gtf --gene-id MSTRG.1 -o out.png

If `-o/--output` is omitted the figure is shown interactively.
"""

from __future__ import annotations

import argparse
import sys

from plot.transcript import _run_transcript
from plot.channel import _run_channel
from plot.seqlogo import _run_inputxgrad


def _add_transcript_args(parser: argparse.ArgumentParser) -> None:
    """Registers arguments for the `transcript` subcommand onto `parser`."""
    parser.add_argument('gtf', help='Path to the input GTF file.')
    query = parser.add_mutually_exclusive_group(required=True)
    query.add_argument(
            '--transcript-id',
            help='Plot all transcripts overlapping the span of this transcript id.',
    )
    query.add_argument(
            '--region',
            help=(
                    'Plot all transcripts overlapping a genomic region, given as '
                    "'chr:start-end' (1-based inclusive, e.g. chr1:1001-5000)."
            ),
    )
    query.add_argument(
            '--gene-id',
            help='Plot all transcripts overlapping the span of this gene id.',
    )
    parser.add_argument(
            '-o', '--output', default=None, help='Output image path (PNG). '
            'If omitted, show the figure interactively.'
    )
    parser.add_argument(
            '--title', default=None, help='Optional figure title.'
    )
    parser.add_argument(
            '--dpi', type=int, default=300, help='Output resolution (dots per inch).'
    )
    parser.add_argument(
            '--figwidth', type=float, default=None,
            help='Figure width in inches (auto when omitted).',
    )
    parser.add_argument(
            '--figheight', type=float, default=None,
            help='Figure height in inches (auto when omitted).',
    )
    parser.add_argument(
            '--no-axis', action='store_true',
            help='Hide the genomic coordinate axis.',
    )
    parser.add_argument(
            '--exon-color', default='#3b6fb5', help='Fill color for exons.'
    )
    parser.add_argument(
            '--intron-color', default='#555555',
            help='Color of the intron line and strand chevrons.',
    )

def _add_channel_args(parser: argparse.ArgumentParser) -> None:
    """Registers arguments for the `channel` subcommand onto `parser`."""
    parser.add_argument(
            'target_npy', help='Path to the targets .npy file, shape (1, len, channels).'
    )
    parser.add_argument(
            'pred_npy', help='Path to the preds .npy file, shape (1, len, channels).'
    )
    parser.add_argument(
            '--mean-order-path', required=True,
            help='Path to a TOML file mapping mean-channel name -> [replicate indices].',
    )
    parser.add_argument(
            '-o', '--output', default=None, help='Output image path (PNG). '
            'If omitted, show the figure interactively.'
    )
    parser.add_argument(
            '--ylim', type=float, nargs=2, metavar=('YMIN', 'YMAX'), default=None,
            help='Fixed y-axis limits applied to every panel.',
    )
    parser.add_argument(
            '--target-color', default='#779a92', help='Line color for target tracks.'
    )
    parser.add_argument(
            '--pred-color', default='#9aadbe', help='Line color for prediction tracks.'
    )
    parser.add_argument(
            '--fontsize', type=int, default=10, help='Font size of panel labels.'
    )
    parser.add_argument(
            '--dpi', type=int, default=300, help='Output resolution (dots per inch).'
    )
    parser.add_argument(
            '--no-axis', action='store_true', help='Hide axis labels and ticks.'
    )
    parser.add_argument(
            '--channel-height', type=float, default=4.0,
            help='Per-channel (target+pred) figure height in inches.',
    )
    parser.add_argument(
            '--pic-width', type=float, default=15.0, help='Figure width in inches.'
    )


def _add_inputxgrad_args(parser: argparse.ArgumentParser) -> None:
    """Registers arguments for the `inputxgrad` subcommand onto `parser`."""
    parser.add_argument(
            'gradient_pattern',
            help="Gradient glob, e.g. './data/gradients_ordered_*.npy'.",
    )
    parser.add_argument(
            'embedding_pattern',
            help="Embedding glob, e.g. './data/embeddings_ordered_*.npy'.",
    )
    parser.add_argument(
            'csv_pattern',
            help="Saliency metadata glob, e.g. './data/saliency_chunk_*.csv'.",
    )
    parser.add_argument(
            '--region', required=True,
            help=(
                    "Genomic interval as 'chr:start-end', using the CSV's half-open "
                    'coordinates. It must be fully contained in exactly one CSV row.'
            ),
    )
    parser.add_argument(
            '-o', '--output', default=None,
            help='Output image path. If omitted, show the figure interactively.',
    )
    parser.add_argument('--title', default=None, help='Optional figure title.')
    parser.add_argument(
            '--dpi', type=int, default=300, help='Output resolution (dots per inch).'
    )
    parser.add_argument(
            '--figwidth', type=float, default=15.0, help='Figure width in inches.'
    )
    parser.add_argument(
            '--figheight', type=float, default=4.0, help='Figure height in inches.'
    )
    parser.add_argument(
            '--letter-colors', choices=('default', 'factorbook'), default='default',
            help='Nucleotide color scheme.',
    )
    parser.add_argument(
            '--no-axis', action='store_true', help='Hide axis labels and ticks.'
    )

def _build_parser() -> argparse.ArgumentParser:
    """Builds the top-level parser with one subcommand per backend."""
    parser = argparse.ArgumentParser(
            prog='visual',
            description='Visualization tools (transcript / channel / inputxgrad).',
            formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    sub = parser.add_subparsers(
            dest='command',
            metavar='{transcript, channel, inputxgrad}',
            required=True,
    )

    # transcript
    p_transcript = sub.add_parser(
            'transcript',
            help='Plot transcript structures from a StringTie-style GTF.',
            description=(
                    'Visualize transcript structures from a StringTie-style GTF. '
                    'Exactly one of --transcript-id / --region / --gene-id is required.'
            ),
            formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    _add_transcript_args(p_transcript)
    p_transcript.set_defaults(func=_run_transcript)

    # channel
    p_channel = sub.add_parser(
            'channel',
            help='Plot per-channel target/prediction tracks.',
            description=(
                    'Visualize per-channel prediction tracks. Targets and preds are '
                    'averaged over replicate channels defined in a mean-order TOML.'
            ),
            formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    _add_channel_args(p_channel)
    p_channel.set_defaults(func=_run_channel)

    # inputxgrad
    p_inputxgrad = sub.add_parser(
            'inputxgrad',
            help='Plot an input-times-gradient sequence logo.',
            description=(
                    'Select one genomic subinterval from chunked saliency outputs and '
                    'plot embedding x gradient values as an A/C/G/T sequence logo.'
            ),
            formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    _add_inputxgrad_args(p_inputxgrad)
    p_inputxgrad.set_defaults(func=_run_inputxgrad)

    return parser


def main(argv: list[str] | None = None) -> int:
    parser = _build_parser()
    args = parser.parse_args(argv)
    return args.func(args)


if __name__ == '__main__':
    raise SystemExit(main())
