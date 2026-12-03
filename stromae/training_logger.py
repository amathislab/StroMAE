"""
training_logger.py

Compact per-epoch summary printed to stdout after every training epoch.
Uses `rich` for formatted tables; falls back to plain ASCII if unavailable.

Grep-friendly markers:
  grep "EPOCH"       → find all epoch summaries
  grep "OVERFIT"     → find overfitting warnings
  grep "BEST"        → find best-checkpoint epochs
  grep "PER-CLASS"   → find per-class accuracy tables
"""

from __future__ import annotations
from typing import Dict, List, Optional

try:
    from rich.console import Console
    from rich.table import Table
    from rich import box as rich_box
    _console = Console(highlight=False)
    _RICH = True
except ImportError:
    _RICH = False


# ── public API ────────────────────────────────────────────────────────────────

def print_epoch_summary(
    epoch: int,
    total_epochs: int,
    train_stats: Dict[str, float],
    val_stats: Dict[str, float],
    is_best: bool = False,
    val_loss_history: Optional[List[float]] = None,
    per_class_acc: Optional[Dict[str, Dict[int, float]]] = None,
    label_mappings: Optional[Dict[str, Dict[str, int]]] = None,
    log_per_class: bool = False,
) -> None:
    """
    Print a formatted epoch summary after train + validation.

    Parameters
    ----------
    epoch               : 0-based epoch index
    total_epochs        : total number of epochs
    train_stats         : dict from train_one_epoch  (keys: loss, verb_acc, …)
    val_stats           : dict from validation_one_epoch
    is_best             : whether this epoch achieved a new best val accuracy
    val_loss_history    : running list of val losses (used for overfit detection)
    per_class_acc       : {head_name: {class_idx: accuracy}}
    label_mappings      : {head_name: {label_str: class_idx}} for readable names
    log_per_class       : whether to print the per-class table this epoch
    """
    ep_label = f"EPOCH {epoch + 1}/{total_epochs}"
    best_tag  = "  [BEST]" if is_best else ""
    overfit_warning = _check_overfitting(val_loss_history)

    if _RICH:
        _rich_summary(ep_label, train_stats, val_stats, best_tag, overfit_warning)
    else:
        _ascii_summary(ep_label, train_stats, val_stats, best_tag, overfit_warning)

    if log_per_class and per_class_acc:
        _print_per_class(per_class_acc, label_mappings)


def print_test_summary(test_stats: Dict[str, float]) -> None:
    """Print final test-set results in Top-1/Top-5 format matching the paper."""
    # Pair top1 and top5 by head name
    heads = []
    seen = set()
    for k in test_stats:
        if k.endswith("_acc"):
            head = k[: -len("_acc")]
            if head not in seen:
                heads.append(head)
                seen.add(head)

    if _RICH:
        t = Table(title="[bold cyan]TEST SET RESULTS[/bold cyan]",
                  box=rich_box.SIMPLE_HEAVY, show_header=True)
        t.add_column("Head", style="bold")
        t.add_column("Top-1", justify="right")
        t.add_column("Top-5", justify="right")
        t.add_column("Top-1/5", justify="right", style="yellow")
        t.add_column("Loss", justify="right")

        for head in heads:
            top1 = test_stats.get(f"{head}_acc", float("nan"))
            top5 = test_stats.get(f"{head}_acc5", float("nan"))
            loss = test_stats.get(f"{head}_loss", float("nan"))
            top1_pct = top1 * 100
            top5_pct = top5 * 100
            pair = f"{top1_pct:.2f}/{top5_pct:.2f}" if top5 == top5 else f"{top1_pct:.2f}"
            t.add_row(head, f"{top1_pct:.2f}%", f"{top5_pct:.2f}%", pair, f"{loss:.4f}")

        _console.print(t)
    else:
        print("\n" + "=" * 60)
        print("[TEST SET RESULTS]")
        print(f"  {'Head':<12} {'Top-1':>8} {'Top-5':>8} {'Top-1/5':>14} {'Loss':>8}")
        print(f"  {'-'*12} {'-'*8} {'-'*8} {'-'*14} {'-'*8}")
        for head in heads:
            top1 = test_stats.get(f"{head}_acc", float("nan")) * 100
            top5 = test_stats.get(f"{head}_acc5", float("nan")) * 100
            loss = test_stats.get(f"{head}_loss", float("nan"))
            pair = f"{top1:.2f}/{top5:.2f}"
            print(f"  {head:<12} {top1:>7.2f}% {top5:>7.2f}% {pair:>14} {loss:>8.4f}")
        print("=" * 60)


# ── internal helpers ──────────────────────────────────────────────────────────

def _check_overfitting(history: Optional[List[float]], window: int = 3) -> str:
    """Return a warning string if val loss has risen for `window` consecutive epochs."""
    if history is None or len(history) < window + 1:
        return ""
    recent = history[-(window):]
    if all(recent[i] < recent[i + 1] for i in range(len(recent) - 1)):
        return f"  [OVERFIT WARNING: val_loss rising for {window} consecutive epochs]"
    return ""


def _build_rows(train_stats, val_stats):
    """
    Build (metric_name, train_val, val_val, gap_str) rows for all shared metrics.
    Covers loss, verb_acc, noun_acc, etc.
    """
    # Keys that appear in val_stats (strip leading underscore noise)
    val_keys = [k for k in val_stats if k.endswith("_acc") or k.endswith("_loss")]
    rows = []

    for key in val_keys:
        train_key = key  # train_stats uses same key names
        v_val = val_stats.get(key)
        t_val = train_stats.get(train_key)
        if v_val is None:
            continue
        gap = (v_val - t_val) if t_val is not None else None
        rows.append((key, t_val, v_val, gap))

    # Also add total loss if present
    if "loss" in val_stats and not any(r[0] == "loss" for r in rows):
        t_loss = train_stats.get("loss")
        v_loss = val_stats.get("loss")
        gap = (v_loss - t_loss) if t_loss is not None else None
        rows.insert(0, ("loss", t_loss, v_loss, gap))

    return rows


def _rich_summary(ep_label, train_stats, val_stats, best_tag, overfit_warning):
    rows = _build_rows(train_stats, val_stats)

    _console.rule(f"[bold yellow]{ep_label}{best_tag}[/bold yellow]")

    t = Table(box=rich_box.SIMPLE, show_header=True, header_style="bold")
    t.add_column("Metric")
    t.add_column("Train", justify="right")
    t.add_column("Val",   justify="right")
    t.add_column("Gap",   justify="right")

    for key, t_val, v_val, gap in rows:
        is_acc = key.endswith("_acc")
        t_str  = f"{t_val:.4f}" if t_val is not None else "—"
        v_str  = f"{v_val:.4f}"
        if gap is None:
            gap_str = "—"
        elif is_acc:
            # negative gap (val < train) = overfitting signal → red
            color = "red" if gap < -0.05 else ("yellow" if gap < 0 else "green")
            gap_str = f"[{color}]{gap:+.4f}[/{color}]"
        else:
            # positive gap on loss = overfitting signal → red
            color = "red" if gap > 0.5 else ("yellow" if gap > 0.1 else "green")
            gap_str = f"[{color}]{gap:+.4f}[/{color}]"

        t.add_row(key, t_str, v_str, gap_str)

    _console.print(t)

    if overfit_warning:
        _console.print(f"[bold red]{overfit_warning.strip()}[/bold red]")

    _console.rule()


def _ascii_summary(ep_label, train_stats, val_stats, best_tag, overfit_warning):
    rows = _build_rows(train_stats, val_stats)
    sep = "=" * 68
    print(f"\n{sep}")
    print(f"  EPOCH {ep_label}{best_tag}")
    print(f"  {'Metric':<20} {'Train':>10} {'Val':>10} {'Gap':>10}")
    print(f"  {'-'*20} {'-'*10} {'-'*10} {'-'*10}")
    for key, t_val, v_val, gap in rows:
        t_str   = f"{t_val:.4f}" if t_val is not None else "—"
        v_str   = f"{v_val:.4f}"
        gap_str = f"{gap:+.4f}" if gap is not None else "—"
        print(f"  {key:<20} {t_str:>10} {v_str:>10} {gap_str:>10}")
    if overfit_warning:
        print(f"\n  *** {overfit_warning.strip()} ***")
    print(f"{sep}\n")


def _print_per_class(per_class_acc, label_mappings):
    # Invert label_mappings: {head: {class_idx: label_str}}
    idx_to_label = {}
    if label_mappings:
        for head, mapping in label_mappings.items():
            idx_to_label[head] = {v: k for k, v in mapping.items()}

    header = "PER-CLASS ACCURACY"
    if _RICH:
        _console.rule(f"[bold cyan]{header}[/bold cyan]")
    else:
        print(f"\n{'─' * 40} {header} {'─' * 40}")

    for head_name, class_accs in per_class_acc.items():
        if not class_accs:
            continue
        sorted_classes = sorted(class_accs.items(), key=lambda x: x[1])
        bottom = sorted_classes[:5]
        top    = sorted_classes[-5:][::-1]

        i2l = idx_to_label.get(head_name, {})

        if _RICH:
            t = Table(title=f"[bold]{head_name}[/bold] — worst 5 / best 5",
                      box=rich_box.SIMPLE, show_header=True)
            t.add_column("Class", style="dim")
            t.add_column("Label")
            t.add_column("Acc", justify="right")

            for cidx, acc in bottom:
                label = i2l.get(cidx, str(cidx))
                t.add_row(str(cidx), label, f"[red]{acc:.1%}[/red]")
            t.add_section()
            for cidx, acc in top:
                label = i2l.get(cidx, str(cidx))
                t.add_row(str(cidx), label, f"[green]{acc:.1%}[/green]")
            _console.print(t)
        else:
            print(f"\n  [{head_name}] worst 5:")
            for cidx, acc in bottom:
                label = i2l.get(cidx, str(cidx))
                print(f"    class {cidx:>3}  {label:<30} {acc:.1%}")
            print(f"  [{head_name}] best 5:")
            for cidx, acc in top:
                label = i2l.get(cidx, str(cidx))
                print(f"    class {cidx:>3}  {label:<30} {acc:.1%}")

    if _RICH:
        _console.rule()
    else:
        print("─" * 88)
