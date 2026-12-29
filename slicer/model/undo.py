"""Low-RAM command-pattern Undo/Redo stack for slicer."""
from __future__ import annotations

import copy
from abc import ABC, abstractmethod
from contextlib import contextmanager
from typing import TYPE_CHECKING, Any, Callable, Iterator

import numpy as np

from .contracts import ModifierKind, ModifierSpec, SupportGraph, SupportNodeKind, SupportProfile, Transform

if TYPE_CHECKING:
    from .scene import ModelNode, Project


class Command(ABC):
    """Reversible delta command (must never duplicate source `trimesh.Trimesh`)."""

    label: str = "Action"

    @abstractmethod
    def execute(self) -> None:
        """Apply the command to the model."""

    @abstractmethod
    def undo(self) -> None:
        """Revert the command from the model."""

    def redo(self) -> None:
        """Re-apply after undo (defaults to `execute`)."""
        self.execute()

    def can_merge(self, other: Command) -> bool:
        return False

    def merge(self, other: Command) -> None:
        raise NotImplementedError


class CommandStack:
    """Bounded undo/redo history (`max_steps=200`) with transaction grouping."""

    def __init__(
        self,
        max_steps: int = 200,
        on_change: Callable[[], None] | None = None,
    ) -> None:
        self.max_steps = max(1, int(max_steps))
        self._undo: list[Command] = []
        self._redo: list[Command] = []
        self._on_change = on_change
        self._tx_depth = 0
        self._tx_label = "Action"
        self._tx_commands: list[Command] = []

    def _notify(self) -> None:
        if self._on_change is not None:
            self._on_change()

    def push(self, cmd: Command, execute: bool = True, allow_merge: bool = False) -> None:
        """Execute (optional) and push `cmd` onto the undo stack."""
        if execute:
            cmd.execute()

        if self._tx_depth > 0:
            self._tx_commands.append(cmd)
            return

        if allow_merge and self._undo and self._undo[-1].can_merge(cmd):
            self._undo[-1].merge(cmd)
        else:
            self._undo.append(cmd)
            if len(self._undo) > self.max_steps:
                self._undo.pop(0)
        self._redo.clear()
        self._notify()

    def amend(self, cmd: Command) -> None:
        """Выполнить `cmd` и присоединить к последнему шагу: отменяются они вместе."""
        if self._tx_depth > 0:
            self.push(cmd)
            return
        cmd.execute()
        if not self._undo:
            return  # отменять нечего: до этого в открытом проекте ничего не делали
        last = self._undo[-1]
        if isinstance(last, CompositeCommand):
            last.commands.append(cmd)
        else:
            self._undo[-1] = CompositeCommand([last, cmd], label=last.label)
        self._notify()

    def undo(self) -> Command | None:
        if not self._undo:
            return None
        cmd = self._undo.pop()
        cmd.undo()
        self._redo.append(cmd)
        self._notify()
        return cmd

    def redo(self) -> Command | None:
        if not self._redo:
            return None
        cmd = self._redo.pop()
        cmd.redo()
        self._undo.append(cmd)
        if len(self._undo) > self.max_steps:
            self._undo.pop(0)
        self._notify()
        return cmd

    def clear(self) -> None:
        self._undo.clear()
        self._redo.clear()
        self._notify()

    @contextmanager
    def transaction(self, label: str = "Action") -> Iterator[None]:
        """Group multiple `push()` calls into a single `CompositeCommand`."""
        if self._tx_depth == 0:
            self._tx_label = label
            self._tx_commands = []
        self._tx_depth += 1
        try:
            yield
        except Exception:
            self._tx_depth -= 1
            if self._tx_depth == 0:
                # Roll back already-executed commands in reverse order
                for cmd in reversed(self._tx_commands):
                    cmd.undo()
                self._tx_commands = []
            raise
        else:
            self._tx_depth -= 1
            if self._tx_depth == 0:
                cmds = self._tx_commands
                self._tx_commands = []
                if len(cmds) == 1:
                    self.push(cmds[0], execute=False)
                elif len(cmds) > 1:
                    self.push(CompositeCommand(cmds, label=self._tx_label), execute=False)

    @property
    def can_undo(self) -> bool:
        return bool(self._undo)

    @property
    def can_redo(self) -> bool:
        return bool(self._redo)

    @property
    def undo_count(self) -> int:
        return len(self._undo)

    @property
    def redo_count(self) -> int:
        return len(self._redo)

    @property
    def undo_label(self) -> str:
        return self._undo[-1].label if self._undo else ""

    @property
    def redo_label(self) -> str:
        return self._redo[-1].label if self._redo else ""


# ---------------------------------------------------------------------------
# Concrete Low-RAM Delta Commands
# ---------------------------------------------------------------------------


class TransformCommand(Command):
    """Delta transform command for one or more nodes (never copies `source_mesh`)."""

    def __init__(
        self,
        project: Project,
        plate_id: str,
        before: dict[str, Transform],
        after: dict[str, Transform],
        label: str = "Transform",
    ) -> None:
        self.project = project
        self.plate_id = plate_id
        self.before = {nid: copy.deepcopy(tf) for nid, tf in before.items()}
        self.after = {nid: copy.deepcopy(tf) for nid, tf in after.items()}
        self.label = label
        self._before_stale: dict[str, bool] = {}

        plate = self.project.get_plate(self.plate_id)
        if plate is not None:
            for nid in self.before:
                node = plate.get_node(nid)
                if node is not None:
                    self._before_stale[nid] = node.supports_stale

    def _apply(self, transforms: dict[str, Transform], restore_stale: bool) -> None:
        plate = self.project.get_plate(self.plate_id)
        if plate is None:
            return
        changed: list[str] = []
        for nid, tf in transforms.items():
            node = plate.get_node(nid)
            if node is None:
                continue
            node.set_transform(copy.deepcopy(tf))
            if restore_stale and nid in self._before_stale:
                if self._before_stale[nid]:
                    node.supports_stale = True
                else:
                    node.mark_supports_fresh()
            changed.append(nid)
        if changed:
            self.project.mark_dirty(True)
            self.project.signals.transform_changed.emit(changed)
            self.project.signals.estimate_changed.emit(self.project.estimate_plate(self.plate_id))

    def execute(self) -> None:
        self._apply(self.after, restore_stale=False)

    def undo(self) -> None:
        self._apply(self.before, restore_stale=True)

    def can_merge(self, other: Command) -> bool:
        return (
            isinstance(other, TransformCommand)
            and other.plate_id == self.plate_id
            and other.label == self.label
            and set(other.before.keys()) == set(self.before.keys())
        )

    def merge(self, other: Command) -> None:
        assert isinstance(other, TransformCommand)
        self.after = {nid: copy.deepcopy(tf) for nid, tf in other.after.items()}


class AddNodeCommand(Command):
    """Add an existing `ModelNode` to a plate (reuses same node/source_mesh on redo)."""

    def __init__(
        self,
        project: Project,
        plate_id: str,
        node: ModelNode,
        select: bool = True,
        label: str = "Add Model",
    ) -> None:
        self.project = project
        self.plate_id = plate_id
        self.node = node
        self.select = select
        self.label = label
        self._prev_selection: set[str] = set()

    def execute(self) -> None:
        plate = self.project.get_plate(self.plate_id)
        if plate is None:
            return
        self._prev_selection = set(plate.selected_ids)
        if plate.get_node(self.node.node_id) is None:
            plate.add_node(self.node)
        if self.select:
            plate.select([self.node.node_id], replace=True)
        self.project.mark_dirty(True)
        self.project.signals.scene_changed.emit(self.plate_id)
        if self.select:
            self.project.signals.selection_changed.emit(sorted(plate.selected_ids))
        self.project.signals.estimate_changed.emit(self.project.estimate_plate(self.plate_id))

    def undo(self) -> None:
        plate = self.project.get_plate(self.plate_id)
        if plate is None:
            return
        plate.remove_node(self.node.node_id)
        plate.selected_ids = {
            nid for nid in self._prev_selection if plate.get_node(nid) is not None
        }
        self.project.mark_dirty(True)
        self.project.signals.scene_changed.emit(self.plate_id)
        self.project.signals.selection_changed.emit(sorted(plate.selected_ids))
        self.project.signals.estimate_changed.emit(self.project.estimate_plate(self.plate_id))


class RenameNodeCommand(Command):
    """Rename a model."""

    def __init__(self, project: Project, plate_id: str, node_id: str, name: str) -> None:
        self.project = project
        self.plate_id = plate_id
        self.node_id = node_id
        self.name = name
        self.label = "Переименовать"

    def execute(self) -> None:
        plate = self.project.get_plate(self.plate_id)
        node = plate.get_node(self.node_id) if plate is not None else None
        if node is None:
            return
        node.name, self.name = self.name, node.name  # прежнее имя ждёт отмены
        self.project.mark_dirty(True)
        self.project.signals.scene_changed.emit(self.plate_id)

    undo = execute


class RemoveNodeCommand(Command):
    """Remove one or more nodes by ID, preserving original order and references for undo."""

    def __init__(
        self,
        project: Project,
        plate_id: str,
        node_ids: list[str],
        label: str = "Remove Model",
    ) -> None:
        self.project = project
        self.plate_id = plate_id
        self.node_ids = list(node_ids)
        self.label = label
        self._removed: list[tuple[int, ModelNode]] = []
        self._prev_selection: set[str] = set()

    def execute(self) -> None:
        plate = self.project.get_plate(self.plate_id)
        if plate is None:
            return
        self._prev_selection = set(plate.selected_ids)
        target = set(self.node_ids)
        self._removed = [(i, n) for i, n in enumerate(plate.nodes) if n.node_id in target]
        plate.remove_nodes(target)
        self.project.mark_dirty(True)
        self.project.signals.scene_changed.emit(self.plate_id)
        self.project.signals.selection_changed.emit(sorted(plate.selected_ids))
        self.project.signals.estimate_changed.emit(self.project.estimate_plate(self.plate_id))

    def undo(self) -> None:
        plate = self.project.get_plate(self.plate_id)
        if plate is None:
            return
        for idx, node in sorted(self._removed, key=lambda pair: pair[0]):
            if plate.get_node(node.node_id) is None:
                plate.nodes.insert(min(idx, len(plate.nodes)), node)
        plate.selected_ids = {
            nid for nid in self._prev_selection if plate.get_node(nid) is not None
        }
        self.project.mark_dirty(True)
        self.project.signals.scene_changed.emit(self.plate_id)
        self.project.signals.selection_changed.emit(sorted(plate.selected_ids))
        self.project.signals.estimate_changed.emit(self.project.estimate_plate(self.plate_id))


class ModifierCommand(Command):
    """Replace a node's non-destructive `modifier_stack` with delta before/after lists."""

    def __init__(
        self,
        project: Project,
        plate_id: str,
        node_id: str,
        before: list[ModifierSpec],
        after: list[ModifierSpec],
        label: str = "Edit Modifiers",
    ) -> None:
        self.project = project
        self.plate_id = plate_id
        self.node_id = node_id
        self.before = [copy.deepcopy(m) for m in before]
        self.after = [copy.deepcopy(m) for m in after]
        self.label = label
        self._unchecked: list | None = None  # что было не проверено у опор до этой правки

    def _apply(self, stack: list[ModifierSpec], undoing: bool = False) -> None:
        plate = self.project.get_plate(self.plate_id)
        if plate is None:
            return
        node = plate.get_node(self.node_id)
        if node is None:
            return
        node.modifier_stack = [copy.deepcopy(m) for m in stack]
        if undoing:  # вместе с отверстиями вернулись и прежние опоры
            if self._unchecked is None and node.only_holes_changed():
                node.mark_supports_fresh()
            else:
                node.hole_spots = self._unchecked
        else:
            self._unchecked = node.hole_spots
            old, new = ({m.id: m for m in s if m.enabled and m.kind == ModifierKind.HOLE} for s in (self.before, self.after))
            if old.keys() != new.keys():
                node.recheck_supports(
                    (tuple(node.to_source(m.params["pos_xyz"])), float(m.params.get("diameter_mm", 3.0)) / 2)
                    for i, m in old.items()
                    if i not in new
                )
        self.project.mark_dirty(True)
        self.project.signals.modifiers_changed.emit(self.node_id)
        self.project.signals.estimate_changed.emit(self.project.estimate_plate(self.plate_id))

    def execute(self) -> None:
        self._apply(self.after)

    def undo(self) -> None:
        self._apply(self.before, undoing=True)


class SupportsCommand(Command):
    """Replace a node's `SupportGraph` with delta before/after graphs."""

    def __init__(
        self,
        project: Project,
        plate_id: str,
        node_id: str,
        before: SupportGraph,
        after: SupportGraph,
        before_stale: bool | None = None,
        after_stale: bool | None = None,
        label: str = "Edit Supports",
        auto_profile: SupportProfile | None = None,
        origin: tuple[Any, Any] | None = None,
    ) -> None:
        """`auto_profile` — настройки авто-опор: по ним опоры добираются после поворота модели.

        `origin` — положение модели (`ModelNode.pose`), для которого посчитаны опоры `after`: пока их
        считали в фоне, модель могли сдвинуть или повернуть.
        """
        self.project = project
        self.plate_id = plate_id
        self.node_id = node_id
        self.before = copy.deepcopy(before)
        self.after = copy.deepcopy(after)
        self.label = label
        plate = project.get_plate(plate_id)
        node = plate.get_node(node_id) if plate is not None else None
        self._before_origin = node.support_origin() if node is not None else (None, None)
        self._after_origin = origin or self._before_origin
        self._before_auto = node.auto_profile if node is not None else None
        self._unchecked = node.hole_spots if node is not None else None  # отверстия, у которых опоры не проверены
        if auto_profile is not None:
            self._after_auto = copy.deepcopy(auto_profile)
        else:  # правка руками: все авто-опоры удалены — сами они больше не вернутся
            left = any(n.kind == SupportNodeKind.TIP and not n.id.startswith("m") for n in after.nodes)
            self._after_auto = self._before_auto if left else None
        if before_stale is None:
            self.before_stale = bool(node.supports_stale) if node is not None else False
        else:
            self.before_stale = bool(before_stale)
        old_ids = {n.id for n in before.nodes}
        if after_stale is None:
            # Правка части опор не делает остальные годными: пока старые стоят, пометка остаётся
            after_stale = self.before_stale and any(n.id in old_ids for n in after.nodes)
        self.after_stale = bool(after_stale) or origin is not None
        delta = node.supports_delta() if node is not None else None
        if self.after_stale and origin is None and delta is not None:
            # Старые опоры ещё стоят по прежнему положению модели, а новую поставили по нынешнему.
            # Она переносится к старым, и перестройка вернёт все вместе на свои места.
            back = np.linalg.inv(delta)
            for n in self.after.nodes:
                if n.id not in old_ids:
                    p = back @ (*n.pos, 1.0)
                    n.pos = (float(p[0]), float(p[1]), float(p[2]))

    def _apply(self, graph: SupportGraph, stale: bool, auto: SupportProfile | None, origin: tuple[Any, Any]) -> None:
        plate = self.project.get_plate(self.plate_id)
        if plate is None:
            return
        node = plate.get_node(self.node_id)
        if node is None:
            return
        node.supports = copy.deepcopy(graph)
        node.auto_profile = auto
        if not stale:
            node.mark_supports_fresh()
        else:
            node.hole_spots = self._unchecked
            node.set_support_origin(origin)
        self.project.mark_dirty(True)
        self.project.signals.supports_changed.emit(self.node_id)
        self.project.signals.estimate_changed.emit(self.project.estimate_plate(self.plate_id))

    def execute(self) -> None:
        self._apply(self.after, self.after_stale, self._after_auto, self._after_origin)

    def undo(self) -> None:
        self._apply(self.before, self.before_stale, self._before_auto, self._before_origin)


class CompositeCommand(Command):
    """Groups multiple commands into a single atomic Undo/Redo step."""

    def __init__(self, commands: list[Command], label: str = "Composite Action") -> None:
        self.commands = list(commands)
        self.label = label

    def execute(self) -> None:
        for cmd in self.commands:
            cmd.execute()

    def undo(self) -> None:
        for cmd in reversed(self.commands):
            cmd.undo()

    def redo(self) -> None:
        for cmd in self.commands:
            cmd.redo()
