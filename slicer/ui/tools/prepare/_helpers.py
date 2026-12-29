"""Internal helpers shared across Prepare, Repair, and Analysis tools."""
from __future__ import annotations

import copy
from typing import Any

import numpy as np
import trimesh
from PySide6.QtWidgets import QMessageBox, QWidget

from slicer.model.contracts import ModifierSpec, SupportGraph, Transform
from slicer.model.scene import ModelNode, Project, compute_mesh_sha256
from slicer.model.undo import Command
from slicer.ui.tools.tool_base import ToolContext


def world_mesh_to_node_transform(mesh: trimesh.Trimesh) -> Transform:
    """Return a `Transform` that keeps an already world-positioned mesh at its exact world bounds.

    `ModelNode._ensure_matrix_and_bbox` centers `source_mesh` XY at `pos_xyz[:2]` and places
    `min_z` at `lift_mm + pos_xyz[2]`. This helper computes the matching `Transform`.
    """
    verts = np.asarray(mesh.vertices, dtype=np.float64)
    if verts.size == 0:
        return Transform()
    lo = verts.min(axis=0)
    hi = verts.max(axis=0)
    cx = 0.5 * float(lo[0] + hi[0])
    cy = 0.5 * float(lo[1] + hi[1])
    z_min = float(lo[2])
    if z_min >= 0.0:
        return Transform(pos_xyz=(cx, cy, 0.0), lift_mm=z_min)
    return Transform(pos_xyz=(cx, cy, z_min), lift_mm=0.0)


def catch_up(node: ModelNode, start_m: np.ndarray, mesh: trimesh.Trimesh) -> bool:
    """Сетку посчитали в фоне для положения `start_m`, а модель тем временем сдвинули или повернули:
    поставить сетку на нынешнее место. `False` — модель растянули, посчитанное уже не подходит."""
    delta = node.world_matrix_f64() @ np.linalg.inv(start_m)
    turn = delta[:3, :3]
    if not np.allclose(turn @ turn.T, np.eye(3), atol=1e-4):
        return False
    if not np.allclose(delta, np.eye(4), atol=1e-9):
        mesh.apply_transform(delta)
    return True


def agree_to_lose_cavities(parent: QWidget, nodes: list[ModelNode], title: str, after: str) -> bool:
    """Предупредить, что полость, заполнение и отверстия этих моделей пропадут. Да — продолжать."""
    carved = [n.name for n in nodes if n.active_modifiers()]
    if not carved:
        return True
    answer = QMessageBox.question(
        parent,
        title,
        f"У этих моделей есть полость, заполнение или отверстия, {after} они пропадут:\n"
        + "\n".join(f"• {name}" for name in carved[:6])
        + "\n\nПродолжить?",
        QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No,
        QMessageBox.StandardButton.No,
    )
    return answer == QMessageBox.StandardButton.Yes


def selected_or_first_node(project: Project) -> ModelNode | None:
    """Return first selected visible node on active plate, or first visible node if none selected."""
    plate = project.active_plate()
    sel = plate.selected_nodes()
    if sel:
        return sel[0]
    for node in plate.nodes:
        if node.visible:
            return node
    return plate.nodes[0] if plate.nodes else None


def about(ctx: ToolContext, node: ModelNode) -> str:
    """Начало сообщения о готовом расчёте: имя модели, если за это время выбрали другую."""
    return "" if selected_or_first_node(ctx.project) is node else f"{node.name}: "


def model_state(node: ModelNode) -> tuple:
    """По чему видно, что модель стала другой. Сдвиг не в счёт: за ним готовая сетка едет сама (`catch_up`)."""
    return node.mesh_sha256, [m.id for m in node.active_modifiers()]


def outdated(ctx: ToolContext, plate_id: str, node_id: str, before: tuple) -> str:
    """Почему готовый расчёт уже нельзя приложить: модель удалили или Ctrl+Z сделал её другой. Пусто — можно."""
    plate = ctx.project.get_plate(plate_id)
    node = plate.get_node(node_id) if plate is not None else None
    if node is None:
        return "Модели на этом столе уже нет, расчёт не понадобился"
    return "" if model_state(node) == before else "Модель изменили, пока шёл расчёт, — запустите его ещё раз"


def sync_viewport(ctx: ToolContext) -> None:
    """Safely synchronize the viewport with the active build plate if a viewport is attached."""
    vp = ctx.viewport
    if vp is not None:
        vp.sync_plate(ctx.project.active_plate())


def safe_vp_call(ctx: ToolContext, method: str, *args: Any, **kwargs: Any) -> Any:
    """Call an optional method on `ctx.viewport` when present."""
    vp = ctx.viewport
    if vp is None:
        return None
    fn = getattr(vp, method, None)
    if callable(fn):
        return fn(*args, **kwargs)
    return None


class ReplaceMeshCommand(Command):
    """Undoable command replacing a `ModelNode`'s mesh, transform, and optional modifiers."""

    def __init__(
        self,
        project: Project,
        plate_id: str,
        node_id: str,
        new_mesh: trimesh.Trimesh,
        new_transform: Transform | None = None,
        new_modifiers: list[ModifierSpec] | None = None,
        clear_supports: bool = False,
        label: str = "Изменить геометрию",
        own_cavity: bool = False,
    ) -> None:
        """`own_cavity` — в новой сетке есть полость, стенку которой выбрал пользователь (`ModelNode.own_cavity`)."""
        self.project = project
        self.plate_id = plate_id
        self.node_id = node_id
        self.label = label

        plate = project.get_plate(plate_id)
        node = plate.get_node(node_id) if plate is not None else None
        if node is None:
            raise KeyError(f"Node {node_id!r} not found on plate {plate_id!r}")

        self._before_mesh = node.source_mesh
        self._before_sha = node.mesh_sha256
        self._before_tf = copy.deepcopy(node.transform)
        self._before_mods = [copy.deepcopy(m) for m in node.modifier_stack]
        self._before_supports = copy.deepcopy(node.supports)
        self._before_stale = bool(node.supports_stale)
        self._before_origin = node.support_origin()
        self._before_auto = node.auto_profile
        self._before_own = node.own_cavity
        self._after_own = node.own_cavity or own_cavity

        self._after_mesh = new_mesh
        self._after_sha = compute_mesh_sha256(new_mesh)
        self._after_tf = copy.deepcopy(new_transform) if new_transform is not None else copy.deepcopy(node.transform)
        self._after_mods = (
            [copy.deepcopy(m) for m in new_modifiers]
            if new_modifiers is not None
            else [copy.deepcopy(m) for m in node.modifier_stack]
        )
        self._clear_supports = bool(clear_supports)
        self._world_mesh = new_transform is not None  # новая сетка уже стоит на месте модели

    def _node(self) -> ModelNode | None:
        plate = self.project.get_plate(self.plate_id)
        return plate.get_node(self.node_id) if plate is not None else None

    def _apply(
        self, node: ModelNode, mesh: trimesh.Trimesh, sha: str, tf: Transform, mods: list[ModifierSpec],
        supports: SupportGraph,
    ) -> None:
        node.source_mesh = mesh
        node.mesh_sha256 = sha
        node.transform = copy.deepcopy(tf)
        node.modifier_stack = [copy.deepcopy(m) for m in mods]
        node.supports = copy.deepcopy(supports)
        node.invalidate_cache()

    def _notify(self) -> None:
        self.project.mark_dirty(True)
        self.project.signals.scene_changed.emit(self.plate_id)
        self.project.signals.modifiers_changed.emit(self.node_id)
        self.project.signals.estimate_changed.emit(self.project.estimate_plate(self.plate_id))

    def execute(self) -> None:
        node = self._node()
        if node is None:
            return
        sig, from_m = self._before_origin
        was = node.world_matrix_f64().copy()
        if not self._before_stale:
            sig, from_m = node.pose()
        sup = SupportGraph() if self._clear_supports else self._before_supports
        self._apply(node, self._after_mesh, self._after_sha, self._after_tf, self._after_mods, sup)
        node.own_cavity = self._after_own
        if not self._world_mesh:  # у новой сетки другие границы — модель на столе чуть сместилась
            node.carry_holes(node.world_matrix_f64() @ np.linalg.inv(was))
        if self._clear_supports:
            node.auto_profile = None
            node.supports_stale = False
        else:
            # Опоры остаются там, где касались модели, и сверяются с новой сеткой при перестройке
            if self._world_mesh and from_m is not None:
                from_m = from_m @ np.linalg.inv(was) @ node.world_matrix_f64()
            node.set_support_origin((sig, from_m))
            if sup.is_empty() and node.auto_profile is None:
                node.supports_stale = False
        self._notify()

    def undo(self) -> None:
        node = self._node()
        if node is None:
            return
        self._apply(
            node, self._before_mesh, self._before_sha, self._before_tf, self._before_mods, self._before_supports
        )
        node.auto_profile = self._before_auto
        node.own_cavity = self._before_own
        if self._before_stale:
            node.set_support_origin(self._before_origin)
        else:
            node.mark_supports_fresh()
        self._notify()
