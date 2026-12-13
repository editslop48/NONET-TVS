"""Command-line interface for NONET-TVS (Typer-based).

Commands
--------
``nonet train``     Train a ``.nonet`` voice from one raw singing file.
``nonet synth``     Render a MusicXML score with a ``.nonet`` voice.
``nonet inspect``   Show the contents of a ``.nonet`` file.
``nonet demo``      Generate a synthetic take and render it end-to-end.
``nonet version``   Print the version.

Every command prints clear progress, fails with a single readable error line
instead of a traceback, and returns a non-zero exit code on failure.
"""

from __future__ import annotations

import sys
from pathlib import Path
from typing import Optional

import typer

from . import __version__

app = typer.Typer(
    add_completion=False,
    no_args_is_help=True,
    help="NONET-TVS — No Neural Network, Trainable Vocal Synthesizer.",
)


# ---------------------------------------------------------------------------
# Small helpers
# ---------------------------------------------------------------------------


def _fail(message: str, code: int = 1) -> None:
    typer.secho(f"error: {message}", fg=typer.colors.RED, err=True)
    raise typer.Exit(code)


def _ok(message: str) -> None:
    typer.secho(message, fg=typer.colors.GREEN)


# ---------------------------------------------------------------------------
# train
# ---------------------------------------------------------------------------


@app.command()
def train(
    audio: Path = typer.Argument(..., exists=True, dir_okay=False,
                                 help="Raw singing recording (.wav/.flac) — one file only."),
    out: Path = typer.Option("voice.nonet", "--out", "-o",
                             help="Where to write the trained voice archive."),
    sample_rate: int = typer.Option(44100, help="Internal analysis sample rate (44100 or 48000)."),
    mgc_order: int = typer.Option(60, help="Mel-generalised cepstral order (40-60)."),
    bap_dim: int = typer.Option(5, help="Number of aperiodicity bands."),
    n_states: int = typer.Option(5, help="HMM states per phoneme."),
    em_iterations: int = typer.Option(6, help="EM iterations for the per-phone HMMs."),
    alignment_iterations: int = typer.Option(5, help="Baum-Welch boundary refinement passes."),
    k_min: int = typer.Option(40, help="Minimum number of discovered acoustic units."),
    k_max: int = typer.Option(45, help="Maximum number of discovered acoustic units."),
    mdl_scale: float = typer.Option(1.0, help="MDL scale (higher = more tying, smaller trees)."),
    no_context_trees: bool = typer.Option(False, "--no-context-trees",
                                         help="Skip MDL decision-tree clustering (faster, larger)."),
    backend: str = typer.Option("auto", help="Vocoder backend: auto | numpy | world."),
    seed: int = typer.Option(0, help="Random seed (output is fully deterministic)."),
    quiet: bool = typer.Option(False, "--quiet", "-q", help="Suppress progress output."),
) -> None:
    """Train a .nonet voice from a single singing recording.

    No transcript, MIDI or phone labels are needed: phonemes are discovered
    acoustically and anchored to ARPAbet with a universal phonetic reference
    table.
    """
    from .trainer import TrainConfig, train_voice

    if sample_rate not in (44100, 48000, 22050, 16000):
        _fail(f"unsupported sample rate {sample_rate}; use 16000/22050/44100/48000")

    cfg = TrainConfig(
        sample_rate=sample_rate,
        mgc_order=mgc_order,
        bap_dim=bap_dim,
        n_states=n_states,
        em_iterations=em_iterations,
        alignment_iterations=alignment_iterations,
        k_min=k_min,
        k_max=k_max,
        mdl_scale=mdl_scale,
        context_trees=not no_context_trees,
        backend=backend,
        seed=seed,
        verbose=not quiet,
    )
    if not quiet:
        typer.secho(f"Training voice from {audio}", fg=typer.colors.CYAN, bold=True)
    try:
        model, report = train_voice(audio, out, cfg)
    except Exception as exc:
        _fail(str(exc))

    if not quiet:
        typer.echo("")
        typer.echo(f"  duration        : {report.duration_sec:.1f} s")
        typer.echo(f"  phrases         : {report.n_phrases}")
        typer.echo(f"  phone candidates: {report.n_segments}")
        typer.echo(f"  clusters        : {report.n_clusters}")
        typer.echo(f"  phones trained  : {len(report.phones_found)}")
        typer.echo(f"  autopitch conf. : {report.autopitch_confidence:.2f}")
        if report.n_tree_leaves:
            typer.echo(f"  tree leaves     : {report.n_tree_leaves}")
        for w in report.warnings:
            typer.secho(f"  warning: {w}", fg=typer.colors.YELLOW)
    _ok(f"saved voice -> {Path(out).with_suffix('.nonet')}")


# ---------------------------------------------------------------------------
# synth
# ---------------------------------------------------------------------------


@app.command()
def synth(
    voice: Path = typer.Argument(..., exists=True, dir_okay=False,
                                 help="Trained .nonet voice model."),
    score: Path = typer.Argument(..., exists=True, dir_okay=False,
                                 help="MusicXML (.musicxml/.xml/.mxl) score."),
    out: Path = typer.Option("output.wav", "--out", "-o", help="Output WAV path."),
    autopitch_strength: float = typer.Option(
        1.0, "--autopitch-strength", min=0.0, max=3.0,
        help="0 = strict MIDI tuning, 1 = learned singer style, 1.5 = exaggerated.",
    ),
    formant_shift: float = typer.Option(1.0, "--formant-shift",
                                        help="Timbre factor (0.9 darker … 1.15 brighter)."),
    breathiness: float = typer.Option(1.0, "--breathiness",
                                      help="Aperiodicity scale (1.4 breathier, 0.6 cleaner)."),
    gv_strength: float = typer.Option(0.75, "--gv", help="Global-variance enhancement (0-1)."),
    gv_optimization: bool = typer.Option(False, "--gv-optimize",
                                         help="Use trajectory-level GV optimisation."),
    tempo: Optional[float] = typer.Option(None, "--tempo", help="Override tempo (BPM)."),
    transpose: float = typer.Option(0.0, "--transpose", help="Transpose the score by semitones."),
    gain_db: float = typer.Option(-3.0, "--gain-db", help="Output gain in dB."),
    seed: int = typer.Option(0, help="Random seed (deterministic output)."),
    quiet: bool = typer.Option(False, "--quiet", "-q", help="Suppress progress output."),
) -> None:
    """Render a MusicXML score with a trained voice."""
    from .model.serializer import load_nonet
    from .synthesizer import SynthConfig, synthesize

    if not quiet:
        typer.secho(f"Rendering {score.name} with {voice.name}", fg=typer.colors.CYAN, bold=True)
    try:
        model = load_nonet(voice)
        cfg = SynthConfig(
            autopitch_strength=autopitch_strength,
            formant_shift=formant_shift,
            breathiness=breathiness,
            gv_strength=gv_strength,
            gv_optimization=gv_optimization,
            tempo_bpm=tempo,
            transpose=transpose,
            gain_db=gain_db,
            seed=seed,
            verbose=not quiet,
        )
        result = synthesize(model, score, cfg, write_to=out)
    except Exception as exc:
        _fail(str(exc))

    if not quiet:
        typer.echo("")
        typer.echo(f"  notes     : {len(result.notes)}")
        typer.echo(f"  phones    : {len(result.phones)}")
        typer.echo(f"  duration  : {result.metadata['duration_sec']:.2f} s")
        typer.echo(f"  sample rate: {result.sample_rate} Hz")
    _ok(f"rendered -> {out}")


# ---------------------------------------------------------------------------
# inspect
# ---------------------------------------------------------------------------


@app.command()
def inspect(
    voice: Path = typer.Argument(..., exists=True, dir_okay=False,
                                 help=".nonet voice model to inspect."),
    json_out: bool = typer.Option(False, "--json", help="Emit raw JSON instead of a table."),
) -> None:
    """Show the contents and training summary of a .nonet voice."""
    import json

    from .model.serializer import inspect_nonet

    try:
        info = inspect_nonet(voice)
    except Exception as exc:
        _fail(str(exc))

    if json_out:
        typer.echo(json.dumps(info, indent=2, default=str))
        return

    typer.secho(f"NONET voice: {voice}", fg=typer.colors.CYAN, bold=True)
    typer.echo(f"  format version  : {info['format_version']}")
    typer.echo(f"  file size       : {info['file_size_bytes'] / 1024:.1f} KiB")
    typer.echo(f"  sample rate     : {info['sample_rate']} Hz")
    typer.echo(f"  frame period    : {info['frame_period_ms']} ms")
    typer.echo(f"  MGC dim / BAP   : {info['mgc_dim']} / {info['bap_dim']}")
    typer.echo(f"  HMM states      : {info['n_states']}")
    typer.echo(f"  backend         : {info['backend']}")
    typer.echo(f"  phones trained  : {info['n_phones_trained']}")
    typer.echo(f"    {', '.join(info['phones_trained'])}")
    if info["trees"]:
        typer.echo(f"  decision trees  : {info['trees']}")
        typer.echo(f"  tree leaves     : {info['tree_leaves']}")
    ap = info.get("autopitch") or {}
    if ap:
        typer.echo("  autopitch profile:")
        for key in ("vibrato_rate_hz", "vibrato_depth_cents", "vibrato_onset_sec",
                    "attack_offset_cents", "release_drop_cents",
                    "phrase_final_droop_cents", "tuning_cents", "confidence"):
            if key in ap:
                val = ap[key]
                if isinstance(val, float):
                    val = f"{val:.3f}"
                typer.echo(f"    {key:26s}: {val}")
    meta = info.get("metadata") or {}
    if "training" in meta:
        tr = meta["training"]
        typer.echo("  training summary:")
        for key in ("duration_sec", "n_phrases", "n_segments", "n_clusters", "elapsed_sec"):
            if key in tr:
                typer.echo(f"    {key:26s}: {tr[key]}")
        warnings = tr.get("warnings") or []
        for w in warnings:
            typer.secho(f"    warning: {w}", fg=typer.colors.YELLOW)


# ---------------------------------------------------------------------------
# demo
# ---------------------------------------------------------------------------


@app.command()
def demo(
    out_dir: Path = typer.Option(Path("nonet_demo"), "--out-dir", "-d",
                                 help="Directory for demo artefacts."),
    seconds: float = typer.Option(20.0, "--seconds", help="Length of the synthetic training take."),
    quiet: bool = typer.Option(False, "--quiet", "-q", help="Suppress progress output."),
) -> None:
    """Run the whole pipeline on a synthetic take (no external audio needed).

    Produces a mock recording, trains a voice from it, and renders the bundled
    demo score — handy for checking an installation and for hearing the engine.
    """
    from .demo import run_demo

    try:
        artefacts = run_demo(out_dir, seconds=seconds, verbose=not quiet)
    except Exception as exc:
        _fail(str(exc))
    typer.echo("")
    for name, path in artefacts.items():
        typer.echo(f"  {name:12s}: {path}")
    _ok("demo complete")


@app.command()
def version() -> None:
    """Print the NONET-TVS version."""
    typer.echo(f"NONET-TVS {__version__}")


def main() -> None:  # pragma: no cover - console entry point
    try:
        app()
    except KeyboardInterrupt:
        typer.echo("\ninterrupted", err=True)
        sys.exit(130)


if __name__ == "__main__":  # pragma: no cover
    main()
