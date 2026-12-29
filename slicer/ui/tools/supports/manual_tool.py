"""Manual Support placement tool (`SupportsManualTool`) with live ghost & spacing rings."""
from __future__ import annotations

import copy
import math
import time
from contextlib import nullcontext
from dataclasses import replace

import numpy as np
import trimesh
from PySide6.QtCore import QSize, Qt
from PySide6.QtWidgets import (
    QButtonGroup,
    QCheckBox,
    QGridLayout,
    QLabel,
    QToolButton,
    QVBoxLayout,
    QWidget,
)

from slicer.engine.contracts import hole_specs
from slicer.engine.support_builder import NoRoomForSupport, build_graph_mesh, hole_blockers, joined
from slicer.model.contracts import SupportGraph, SupportProfile
from slicer.model.scene import ModelNode
from slicer.model.undo import SupportsCommand, TransformCommand
from slicer.ui.common.icons import icon as load_icon
from slicer.ui.common.theme import TOKENS
from slicer.ui.common.widgets import CollapsibleSection, LabeledRow, SegmentedControl, SliderSpin
from slicer.ui.tools.tool_base import ToolBase, ToolContext
from slicer.ui.viewport.interface import PickKind, PickResult

from ._common import (
    TINT_BAD,
    TINT_CLOSE,
    TINT_OK,
    active_plate,
    close_note,
    commit_support_graph,
    contact_spots,
    current_profile,
    delete_support_selection,
    gaps_to,
    inside_circle,
    kind_str,
    new_support,
    node_mesh_arrays,
    sync_viewport,
)
from .profile_box import SupportProfileBox

_GHOST_KEY = "manual_support_ghost"
_RING_KEY = "manual_support_rings"  # круг новой опоры
_NEAR_KEY = "manual_support_rings_near"  # круги соседних
_OVER_KEY = "manual_support_rings_over"  # соседние, внутрь которых попал курсор
_HINT = "Ручные поддержки: кликните по поверхности модели"
_HOLD_S = 3.0  # столько секунд держится сообщение о щелчке, прежде чем его сменит подсказка под курсором
_BALL = trimesh.creation.icosphere(subdivisions=1)  # красная метка там, где опору не поставить

MANUAL_SUPPORT_TYPES: tuple[tuple[str, str, str], ...] = (
    ("adaptive", "Адаптивная", "support_auto"),
    ("vertical", "Вертикальная", "support_manual"),
    ("tilted", "Наклонная\n(обход)", "support_edit"),
    ("mini", "Мини", "support_batch"),
    ("tree", "Дерево", "support_tree"),
)


class SupportsManualTool(ToolBase):
    """Interactive manual support add/remove tool (`tool_id='support_manual'`)."""

    tool_id = "support_manual"
    title = "Поддержки вручную"
    category = "supports"

    def __init__(self, ctx: ToolContext, parent: QWidget | None = None) -> None:
        super().__init__(ctx, parent)
        self._support_type = "adaptive"
        self._said = ""
        self._quiet_until = 0.0

        root = QVBoxLayout(self)
        root.setContentsMargins(6, 6, 6, 6)
        root.setSpacing(6)

        self.profile_box = SupportProfileBox(
            project=ctx.project,
            show_complexity=False,
            show_actions=False,
            parent=self,
        )
        self.profile_box.profile_changed.connect(self._on_profile_changed)
        root.addWidget(self.profile_box)

        # Add / Remove toggle
        self.mode_seg = SegmentedControl(
            [("add", "Добавить"), ("remove", "Удалить")],
            parent=self,
        )
        self.mode_seg.current_changed.connect(self._on_mode_changed)
        root.addWidget(self.mode_seg)

        # Type tiles
        type_sec = CollapsibleSection("Тип поддержки", expanded=True, parent=self)
        grid = QGridLayout()
        grid.setSpacing(4)
        self._type_group = QButtonGroup(self)
        self._type_group.setExclusive(True)
        self._type_buttons: dict[str, QToolButton] = {}

        tile_qss = (
            f"QToolButton {{"
            f" background-color: {TOKENS['bg.input']};"
            f" color: {TOKENS['text.primary']};"
            f" border: 1px solid {TOKENS['border.subtle']};"
            f" border-radius: {TOKENS['radius.md']};"
            f" padding: 6px 4px; font-size: {TOKENS['font.size_dense']};"
            f"}}"
            f"QToolButton:hover {{ background-color: {TOKENS['bg.hover']}; }}"
            f"QToolButton:checked {{"
            f" background-color: {TOKENS['bg.active']};"
            f" border-color: {TOKENS['accent.primary']};"
            f" color: {TOKENS['accent.hover']};"
            f"}}"
        )

        for idx, (key, label, icon_name) in enumerate(MANUAL_SUPPORT_TYPES):
            btn = QToolButton(type_sec)
            btn.setText(label)
            btn.setCheckable(True)
            btn.setToolButtonStyle(Qt.ToolButtonStyle.ToolButtonTextUnderIcon)
            btn.setIcon(load_icon(icon_name, size=18))
            btn.setIconSize(QSize(18, 18))
            btn.setMinimumHeight(52)
            btn.setCursor(Qt.CursorShape.PointingHandCursor)
            btn.setStyleSheet(tile_qss)
            btn.clicked.connect(lambda _=False, k=key: self.set_support_type(k))
            self._type_group.addButton(btn, idx)
            self._type_buttons[key] = btn
            grid.addWidget(btn, idx // 3, idx % 3)

        self._type_buttons["adaptive"].setChecked(True)
        type_sec.add_layout(grid)
        root.addWidget(type_sec)

        # Quick overrides & helpers
        opts_sec = CollapsibleSection("Параметры клика", expanded=True, parent=self)
        prof = current_profile(ctx)
        self.sp_tip_d = SliderSpin(0.15, 2.0, prof.tip_d, step=0.05, decimals=2, suffix=" мм")
        self.sp_pillar_d = SliderSpin(0.3, 4.0, prof.pillar_d, step=0.05, decimals=2, suffix=" мм")
        self.sp_ring_r = SliderSpin(0.5, 12.0, prof.spacing, step=0.25, decimals=2, suffix=" мм")
        self.cb_show_rings = QCheckBox("Показывать кольца шага опор", opts_sec)
        self.cb_show_rings.setChecked(True)
        self.cb_auto_lift = QCheckBox("Авто-подъём модели при первом клике", opts_sec)
        self.cb_auto_lift.setChecked(True)

        opts_sec.add_widget(LabeledRow("Ø наконечника:", self.sp_tip_d, label_width=106))
        opts_sec.add_widget(LabeledRow("Ø стойки:", self.sp_pillar_d, label_width=106))
        opts_sec.add_widget(LabeledRow("Радиус кольца:", self.sp_ring_r, label_width=106))
        opts_sec.add_widget(self.cb_show_rings)
        opts_sec.add_widget(self.cb_auto_lift)
        root.addWidget(opts_sec)

        hint = QLabel(
            "Наведите на модель для предпросмотра опоры.\n"
            "ЛКМ — поставить/удалить опору.",
            self,
        )
        hint.setWordWrap(True)
        hint.setProperty("muted", True)
        root.addWidget(hint)
        root.addStretch(1)

    # ------------------------------------------------------------------
    # Properties & Controls
    # ------------------------------------------------------------------

    def mode(self) -> str:
        return self.mode_seg.current_key() or "add"

    def set_mode(self, mode: str) -> None:
        self.mode_seg.set_current_key(mode, emit=True)

    def support_type(self) -> str:
        return self._support_type

    def set_support_type(self, stype: str) -> None:
        if stype not in self._type_buttons:
            return
        self._support_type = stype
        self._type_buttons[stype].setChecked(True)

    def effective_profile(self) -> SupportProfile:
        sp = self.profile_box.current_profile()
        sp.tip_d = self.sp_tip_d.value()
        sp.pillar_d = self.sp_pillar_d.value()
        sp.spacing = self.sp_ring_r.value()
        return sp

    def _on_profile_changed(self, sp: SupportProfile) -> None:
        self.sp_tip_d.set_value(sp.tip_d, emit=False)
        self.sp_pillar_d.set_value(sp.pillar_d, emit=False)
        self.sp_ring_r.set_value(sp.spacing, emit=False)

    def _on_mode_changed(self, _mode: str) -> None:
        self._clear_overlays()

    def _clear_overlays(self) -> None:
        vp = self.ctx.viewport
        if vp is not None:
            vp.set_ghost_mesh(_GHOST_KEY, None, None)
            for key in (_RING_KEY, _NEAR_KEY, _OVER_KEY):
                vp.set_rings(key, [], [])

    def _hint(self, text: str) -> None:
        """Подсказка под курсором. Сообщение о щелчке она не перебивает, пока его не успели прочесть."""
        if text != self._said and time.monotonic() >= self._quiet_until:
            self._said = text
            self.ctx.set_status(text, 0)

    def _report(self, text: str) -> None:
        self._said, self._quiet_until = text, time.monotonic() + _HOLD_S
        self.ctx.set_status(text, 0)

    # ------------------------------------------------------------------
    # Lifecycle & Viewport Interaction
    # ------------------------------------------------------------------

    def activate(self) -> None:
        super().activate()
        if self.ctx.project is not None:
            self.profile_box.set_profile(self.ctx.project.support_profile, emit=False)
            self._on_profile_changed(self.profile_box.current_profile())
        self._quiet_until = 0.0
        self._said = _HINT
        self.ctx.set_status(_HINT, 0)

    def deactivate(self) -> None:
        self._clear_overlays()
        super().deactivate()

    def on_hover(self, result: PickResult) -> None:
        vp = self.ctx.viewport
        plate = active_plate(self.ctx)
        if vp is None:
            return
        if self.mode() == "remove":
            self._clear_overlays()
            if result.hit and result.kind in (PickKind.SUPPORT_NODE, PickKind.SUPPORT_EDGE):
                vp.set_rings(_RING_KEY, [result.pos_xyz], [1.2], (*TINT_BAD, 0.95))
            return

        on_model = result.hit and result.kind == PickKind.MODEL and result.node_id and plate is not None
        node = plate.get_node(result.node_id) if on_model else None
        if node is None:
            self._clear_overlays()
            self._hint(_HINT)
            return

        prof = self.effective_profile()
        spot, r = result.pos_xyz, max(0.5, prof.spacing)
        spots = contact_spots(node)
        gaps = gaps_to(spots, spot)
        over = inside_circle(gaps, r)
        near = close_note(gaps, r)
        lift = self._click_lift(node, prof)
        try:
            new = self._new_support(node, spot, result.normal_xyz, prof, lift)
        except NoRoomForSupport as exc:
            tint, note = TINT_BAD, f"Сюда опору не поставить: {exc}"
            verts, faces = _BALL.vertices * max(0.5, prof.pillar_d * 0.7) + spot, _BALL.faces
        else:
            tint = TINT_CLOSE if near else TINT_OK
            note = f"Щелчок поднимет модель на {lift:.1f} мм и поставит опору" if lift else _HINT
            note = f"Опора встанет, но {near}" if near else note
            mesh = build_graph_mesh(new, prof, include_raft=False)
            verts, faces = mesh.vertices, mesh.faces
            if lift:  # до подъёма модели видна только та часть опоры, что над столом
                verts = np.maximum(verts, (-np.inf, -np.inf, 0.0))
        vp.set_ghost_mesh(_GHOST_KEY, verts.astype(np.float32), faces.astype(np.uint32), (*tint, 0.42))
        self._hint(note)

        shown = self.cb_show_rings.isChecked()
        calm = spots[(gaps <= 2.0 * r) & ~over]  # круги, которые задевает круг новой опоры
        for key, centers, rgba in (
            (_RING_KEY, [spot], (*tint, 0.9)),
            (_NEAR_KEY, [tuple(c) for c in calm.tolist()], (0.58, 0.64, 0.72, 0.6)),
            (_OVER_KEY, [tuple(c) for c in spots[over].tolist()], (*TINT_CLOSE, 0.9)),
        ):
            vp.set_rings(key, centers if shown else [], [r] * len(centers), rgba)

    def on_pick(self, result: PickResult) -> None:
        if not result.hit:
            return
        plate = active_plate(self.ctx)
        if plate is None:
            return

        if self.mode() == "remove":
            self._handle_remove_pick(plate, result)
            return

        if result.kind != PickKind.MODEL or not result.node_id:
            return

        node = plate.get_node(result.node_id)
        if node is None:
            return

        prof = self.effective_profile()
        lift = self._click_lift(node, prof)
        near = close_note(gaps_to(contact_spots(node), result.pos_xyz), max(0.5, prof.spacing))
        try:
            new = self._new_support(node, result.pos_xyz, result.normal_xyz, prof, lift)
        except NoRoomForSupport as exc:
            self._report(f"Сюда опору не поставить: {exc}")
            return

        undo = self.ctx.undo_stack
        push = undo.push if undo is not None else lambda cmd: cmd.execute()
        group = undo.transaction("Поднять модель и добавить поддержку") if undo is not None and lift else nullcontext()
        with group:
            if lift:  # модель лежит на столе: опоре под ней нужно место
                before_tf = copy.deepcopy(node.transform)
                after_tf = replace(before_tf, lift_mm=before_tf.lift_mm + lift)
                push(
                    TransformCommand(
                        self.ctx.project,
                        plate.plate_id,
                        {node.node_id: before_tf},
                        {node.node_id: after_tf},
                        label="Авто-подъём модели",
                    )
                )
                for n in new.nodes:
                    n.pos = (n.pos[0], n.pos[1], n.pos[2] + lift)
            before = copy.deepcopy(node.supports)
            after = joined(prof.empty_graph() if before.is_empty() else before, new)
            if self._support_type == "tree":
                after = self._into_tree(node, after, prof)
            push(
                SupportsCommand(
                    self.ctx.project,
                    plate.plate_id,
                    node.node_id,
                    before,
                    after,
                    label=f"Ручная поддержка ({self._support_type})",
                )
            )
        sync_viewport(self.ctx)
        self._report(
            (f"Опора поставлена, но {near}" if near else f"Поддержка добавлена ({len(node.supports.edges)} сегм.)")
            + (f" · модель поднята на +{lift:.1f} мм" if lift else "")
        )

    def _click_lift(self, node: ModelNode, prof: SupportProfile) -> float:
        """На сколько щелчок поднимет модель, которая лежит на столе."""
        if not self.cb_auto_lift.isChecked() or node.bbox()[0][2] >= 0.5 or node.transform.lift_mm >= 0.5:
            return 0.0
        lift = max(3.0, float(prof.lift)) - float(node.transform.lift_mm)
        return lift if lift > 0.1 else 0.0

    def _new_support(
        self,
        node: ModelNode,
        pos: tuple[float, float, float],
        normal: tuple[float, float, float],
        prof: SupportProfile,
        lift: float,
    ) -> SupportGraph:
        """Опора, которую поставит щелчок, отдельно от уже стоящих. Её же рисует предпросмотр.

        Модель здесь ещё не поднята, вместо этого на `lift` опущен стол. Если места нет, `NoRoomForSupport`."""
        raft = copy.copy((prof.empty_graph() if node.supports.is_empty() else node.supports).raft)
        if lift:
            raft.thickness_mm = (raft.thickness_mm if raft.enabled else 0.0) - lift
            raft.enabled = True
        tilt, mini = self._support_type != "vertical", self._support_type == "mini"
        return new_support(node, pos, normal, prof, raft, tilt=tilt, mini=mini)

    def _into_tree(self, node: ModelNode, graph: SupportGraph, prof: SupportProfile) -> SupportGraph:
        """Собрать опоры в деревья. Если дерево закрыло бы отверстие, опора остаётся отдельной."""
        if self.ctx.engine is None:
            return graph
        verts, faces = node_mesh_arrays(node)
        try:
            merged = self.ctx.engine.merge_trees(graph, replace(prof, adaptive=True), verts=verts, faces=faces)
        except Exception:  # noqa: BLE001
            return graph
        holes = hole_specs(node)
        return graph if len(hole_blockers(merged, holes)) > len(hole_blockers(graph, holes)) else merged

    def _handle_remove_pick(self, plate, result: PickResult) -> None:
        node = plate.get_node(result.node_id) if result.node_id else None
        if node is None:
            return

        target_id = result.sub_id
        if result.kind not in (PickKind.SUPPORT_NODE, PickKind.SUPPORT_EDGE):
            # Fallback: find nearest tip within 2.0 mm of click on model
            best_d = 2.0
            for sn in node.supports.nodes:
                if kind_str(sn.kind) == "tip":
                    d = math.dist(result.pos_xyz, sn.pos)
                    if d < best_d:
                        best_d = d
                        target_id = sn.id

        if not target_id:
            return

        before = copy.deepcopy(node.supports)
        after, removed = delete_support_selection(before, {target_id})
        if removed > 0:
            commit_support_graph(self.ctx, node, before, after, label="Удалить поддержку")
            self.ctx.set_status("Поддержка удалена", 2500)
