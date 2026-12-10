"""One Rich display shared by campaign stages, child tasks and model metrics."""
from __future__ import annotations

from contextlib import contextmanager
import json
import os
from pathlib import Path
import re
import time
from typing import Any, Mapping

from rich.console import Console, Group
from rich.live import Live
from rich.panel import Panel
from rich.progress import (BarColumn, Progress, SpinnerColumn, TextColumn,
                           TimeElapsedColumn, TimeRemainingColumn)
from rich.table import Column
from rich.text import Text

_display = None
_last_emit = {}
_STAGES = {
    "metadata_plan": "Plan campaign", "metadata_preflight": "Check data and splits",
    "production_pilot": "Pilot", "bounded_pilot": "Pilot", "real_data_smoke": "Smoke",
    "effective_plan_lock": "Finalize plan", "main_training": "Train models",
    "main_diagnostics_calibration_prediction_scoring_bundles": "Evaluate and collect results",
    "knowledge_rebuild": "Update knowledge graph", "complete": "Complete",
}
_NAMES = {
    "direct": "Direct", "jepa_full": "Downstream",
    "jepa_restricted": "Downstream", "source_only": "Source-only",
    "deep_coral": "Deep CORAL", "dann": "DANN", "cdan_multilinear": "CDAN",
    "source_warmup": "Warm-up", "source_only_continuation": "Source training",
    "da_continuation": "UDA training", "source_fit": "Source train",
    "source_selection": "Source validation", "source_calibration": "Source calibration",
    "target_adapt": "Target adaptation", "target_query": "Target query",
    "target_eval": "Target evaluation", "Hall_Air_Core": "Hall Air",
    "Hall_Pot_Core": "Hall Pot", "Rivet_v1": "Rivet v1", "Rivet_v2": "Rivet v2",
    "matched_mlp": "Residual MLP | 4 blocks | hidden 512",
    "pect_resnet": "Earlier CNN / MLP", "legacy": "Original compact model",
    "source_defect_classification": "LR", "normal_only_mahalanobis": "Mahalanobis",
    "normal_only_1nn": "1-NN", "Gaussian": "Gauss",
}


def readable(value: Any) -> str:
    value = str(getattr(value, "value", value))
    return _STAGES.get(value, _NAMES.get(value, value.replace("_", " ")))


def file_label(scan_id: str, metadata: Mapping[str, Any] | None = None) -> str:
    """Factorial identity for display; artifact paths keep exact acquisition IDs."""
    if metadata and all(k in metadata for k in ("sensor", "specimen", "waveform", "liftoff")):
        return " | ".join(readable(metadata[k]) for k in ("sensor", "specimen", "waveform", "liftoff"))
    parts = str(scan_id).replace("\\", "/").split("/")
    z = re.search(r"(?:^|_)z([123])(?:_|\.|$)", parts[-1], re.IGNORECASE)
    if len(parts) >= 4 and z:
        return " | ".join([*(readable(p) for p in parts[-4:-1]), "z" + z.group(1)])
    return parts[-1]


def model_label(family: str, algorithm: str = "source_only", seed: int | None = None) -> str:
    label = f"{readable(family)} | {readable(algorithm)}"
    return label if seed is None else f"{label} | seed {seed}"


def transfer_label(identifier: str) -> str:
    axis, _, direction = str(identifier).partition(":")
    for original, label in _NAMES.items():
        direction = direction.replace(original, label)
    return f"{readable(axis)}: {direction.replace('->', ' -> ')}" if direction else readable(identifier)


class ProgressDisplay:
    """Own the only Live region; completed child bars are removed immediately."""
    def __init__(self, *, console=None, stages=(), name="PECT", log_stream=None, auto_refresh=True):
        self.console = console or Console(stderr=True)
        self.stages = tuple(stages)
        self.name, self.log_stream = name, log_stream
        self.context: dict[str, str] = {}
        self.status, self.stage, self.last_result, self.error = "RUNNING", "Starting", "", ""
        self.closed = False
        self.last_refresh = 0.0
        self.bars = Progress(
            SpinnerColumn(), TextColumn("{task.description}", markup=False,
                table_column=Column(max_width=30, overflow="ellipsis")),
            BarColumn(bar_width=None), TextColumn("{task.fields[count]}", markup=False),
            TimeElapsedColumn(), TimeRemainingColumn(),
            console=self.console, expand=True,
        )
        self.campaign_id = self.bars.add_task("Campaign (stages)", total=len(self.stages), count=f"0/{len(self.stages)}") if self.stages else None
        self.work_id = None
        self.handles: list[TaskProgress] = []
        self.live = Live(self, console=self.console, refresh_per_second=4,
                         auto_refresh=auto_refresh and self.console.is_terminal,
                         redirect_stdout=False, redirect_stderr=False)

    def start(self):
        global _display
        if _display is not None:
            raise RuntimeError("A PECT progress display is already active.")
        _display = self
        if self.console.is_terminal:
            self.live.start(refresh=True)
        return self

    def __rich__(self):
        heading = Text(f"PECT | {self.name}", style="bold cyan")
        heading.append(f"   {self.status}", style="green" if self.status == "COMPLETE" else "red" if self.error else "")
        heading.append(f"\nStage: {self.stage}")
        if self.context:
            heading.append("\n" + "\n".join(f"{k}: {v}" for k, v in self.context.items() if v))
        active = next((h for h in reversed(self.handles) if not h.closed and h.metrics), None)
        metrics = Text(active.metrics if active else "")
        if self.last_result:
            metrics.append("\nLast: " + self.last_result, style="dim")
        if self.error:
            metrics.append("\n" + self.error, style="bold red")
        tasks = self.bars.tasks
        campaign = [task for task in tasks if task.id == self.campaign_id]
        children = [task for task in tasks if task.id != self.campaign_id]
        pieces = [self.bars.make_tasks_table(campaign)] if campaign else []
        pieces.append(Panel(heading, border_style="cyan"))
        if children:
            pieces.append(self.bars.make_tasks_table(children))
        pieces.append(metrics)
        return Group(*pieces)

    def event(self, message: str, *, terminal=False):
        if self.log_stream is not None:
            self.log_stream.write(message + "\n")
            self.log_stream.flush()
        if terminal or not self.console.is_terminal:
            self.console.print(Text(message), highlight=False, soft_wrap=True)

    def set_context(self, **fields):
        self.context.update({key: str(value) for key, value in fields.items() if value is not None})

    def set_stage(self, stage: str, detail: str = ""):
        self.stage = readable(stage)
        self.context.clear()
        self.last_result = ""
        if self.work_id is not None:
            self.bars.remove_task(self.work_id)
            self.work_id = None
        if self.campaign_id is not None:
            done = len(self.stages) if stage == "complete" else self.stages.index(stage) if stage in self.stages else 0
            self.bars.update(self.campaign_id, completed=done, count=f"{done}/{len(self.stages)}")
        self.event(f"STAGE | {self.stage}")
        self.refresh()

    def set_work(self, completed: int, total: int, label: str):
        if self.work_id is None:
            self.work_id = self.bars.add_task(label, total=total, count="")
        self.bars.update(self.work_id, description=label, total=total, completed=completed, count=f"{completed:,}/{total:,}")

    def refresh(self):
        now = time.monotonic()
        if self.console.is_terminal and now - self.last_refresh >= 0.2:
            self.live.refresh()
            self.last_refresh = now

    def close(self, status="COMPLETE"):
        global _display
        if self.closed:
            return
        self.closed = True
        self.status = status
        if status == "COMPLETE" and self.campaign_id is not None:
            self.bars.update(self.campaign_id, completed=len(self.stages), count=f"{len(self.stages)}/{len(self.stages)}")
        elif status != "COMPLETE" and not self.error:
            self.error = f"{status} during {self.stage}"
        for handle in list(self.handles):
            handle.close(status="STOPPED" if status == "COMPLETE" else status)
        self.event(f"{'CAMPAIGN' if self.stages else 'TASK'} | {status} | {self.stage}")
        try:
            if self.console.is_terminal:
                self.live.stop()
        finally:
            if _display is self:
                _display = None


class TaskProgress:
    """Iterator adapter for pipeline loops, backed by the shared Rich display."""
    def __init__(self, iterable=None, *, desc="Working", total=None, unit="item", initial=0, context=None, **kwargs):
        self.iterable, self.unit, self.n = iterable, unit, initial
        self.total = total if total is not None else len(iterable) if hasattr(iterable, "__len__") else None
        self.desc, self.metrics, self.closed = desc, "", False
        self.owner = _display is None
        self.display = _display or ProgressDisplay().start()
        if self.owner:
            self.display.stage = str(desc)
        self.display.set_context(**dict(context or {}))
        self.announce = len(self.display.handles) <= 1
        self.task_id = self.display.bars.add_task(desc, total=self.total, completed=initial, count=self._count())
        self.display.handles.append(self)
        self.epoch_view = None
        if self.announce:
            context = " | ".join(v for k, v in self.display.context.items() if v and k in {"Model", "Transfer", "File"})
            self.display.event(f"START | {desc}" + (f" | {context}" if context else ""))
        self.display.refresh()

    def _count(self):
        return f"{int(self.n):,}/{int(self.total):,} {self.unit}" if self.total is not None else self.unit

    def __iter__(self):
        try:
            for item in self.iterable:
                if isinstance(item, str) and item.lower().endswith(".tdms"):
                    self.display.set_context(File=file_label(item))
                elif isinstance(item, Mapping):
                    if item.get("arm_id"):
                        self.display.set_context(Transfer=transfer_label(item["arm_id"]))
                    elif item.get("source_group_id"):
                        self.display.set_context(Source=transfer_label(item["source_group_id"]))
                before = self.n
                yield item
                if self.n == before:
                    self.update()
        except GeneratorExit:
            self.close(status="STOPPED")
            raise
        except BaseException as exc:
            self.close(status="INTERRUPTED" if isinstance(exc, KeyboardInterrupt) else "FAILED", error=str(exc))
            raise
        else:
            self.close()

    def update(self, n=1):
        self.n += n
        if self.closed:
            return
        fields = dict(completed=self.n, count=self._count())
        if self.epoch_view is not None:
            epoch, epochs, batch, batches = self.epoch_view
            fields = dict(completed=batch, total=batches, count=f"{batch:,}/{batches:,} batch | epoch {epoch}/{epochs}")
        self.display.bars.update(self.task_id, **fields)

    def set_epoch(self, epoch, epochs, batch, batch_count):
        if self.epoch_view is None or self.epoch_view[0] != int(epoch):
            self.display.bars.reset(self.task_id, total=int(batch_count), completed=int(batch))
        self.epoch_view = (int(epoch), epochs or "?", int(batch), int(batch_count))
        self.update(0)

    def set_description(self, desc, refresh=True):
        self.desc = str(desc)
        self.display.bars.update(self.task_id, description=self.desc)
        if refresh:
            self.refresh()

    def set_postfix(self, values=None, refresh=True, **kwargs):
        self.metrics = " | ".join(f"{key}={value}" for key, value in {**dict(values or {}), **kwargs}.items())
        if refresh:
            self.refresh()

    def set_postfix_str(self, text, refresh=True):
        self.metrics = file_label(text) if str(text).lower().endswith(".tdms") else str(text)
        if refresh:
            self.refresh()

    def refresh(self):
        self.display.refresh()

    def close(self, status="COMPLETE", error=""):
        if error:
            self.display.error = f"{self.desc} ({self._count()}): {error}"
        if self.closed:
            if error:
                self.display.event(f"{status} | {self.display.error}", terminal=True)
            return
        self.closed = True
        self.display.bars.remove_task(self.task_id)
        self.display.handles.remove(self)
        if self.announce or error:
            self.display.event(f"{status} | {self.desc} | {self._count()}" + (f" | {error}" if error else ""), terminal=bool(error))
        if self.owner:
            self.display.close(status)

    def __enter__(self):
        return self

    def __exit__(self, kind, value, traceback):
        self.close(status="INTERRUPTED" if kind is KeyboardInterrupt else "FAILED" if kind else "COMPLETE", error=str(value) if value else "")


def progress(iterable=None, *, desc="Working", total=None, unit="item", **kwargs):
    return TaskProgress(iterable, desc=desc, total=total, unit=unit, **kwargs)


def set_context(**fields):
    if _display is not None:
        _display.set_context(**fields)


def set_work_progress(completed, total, label):
    if _display is not None:
        _display.set_work(int(completed), int(total), str(label))


def result_summary(message):
    if _display is not None:
        _display.last_result = str(message)
        _display.event(str(message))


def show_scores(scan_id, metrics):
    """Display only values already produced by the artifact scorer, including NA."""
    if _display is None:
        return
    values = []
    for key, label in (("pr_auc", "PR-AUC"), ("iou", "IoU"), ("dice", "Dice")):
        value = metrics.get(key)
        if key in metrics:
            values.append(f"{label}={value:.4f}" if isinstance(value, (int, float)) else f"{label}=NA")
    sizing = metrics.get("sizing", {})
    if isinstance(sizing, Mapping) and sizing:
        mae = sizing.get("mae_mm")
        values.append(f"sizing MAE={mae:.3f}mm" if isinstance(mae, (int, float)) else "sizing=NA")
    result_summary("EVAL | " + " | ".join([_display.context.get("Model", ""), file_label(scan_id), *values]))


@contextmanager
def activity(description, **context):
    with progress(desc=description, total=None, unit="working", context=context):
        yield


def emit_progress(phase, current, total, detail="", **extra):
    """Preserve optional progress artifacts without printing alive messages."""
    now = time.monotonic()
    if current < total and now - _last_emit.get(phase, -1000) < 1.0:
        return
    _last_emit[phase] = now
    destination = os.environ.get("PECT_PROGRESS_PATH")
    if not destination:
        return
    path = Path(destination)
    payload = dict(phase=phase, current=int(current), total=int(total), unit=extra.pop("unit", "update"),
                   detail=str(detail), updated=time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), **extra)
    temporary = path.with_suffix(".tmp")
    temporary.write_text(json.dumps(payload), encoding="utf-8")
    temporary.replace(path)

__all__ = [
    "ProgressDisplay",
    "TaskProgress",
    "activity",
    "emit_progress",
    "file_label",
    "model_label",
    "progress",
    "readable",
    "result_summary",
    "set_context",
    "set_work_progress",
    "show_scores",
    "transfer_label",
]