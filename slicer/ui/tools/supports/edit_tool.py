"""Interactive Support Node/Edge Editor (`SupportsEditTool`).

Includes the CRITICAL Delete/Backspace key interception fix: pressing Delete or
Backspace while `SupportsEditTool` is active deletes ONLY selected supports via
`SupportsCommand` and returns `True`, so the model itself is never deleted.
"""
from __future__ import annotations

import copy
import math
from contextlib import suppress
from dataclasses import dataclass, replace
from functools import partial

import numpy as np
from PySide6.QtCore import Qt
from PySide6.QtGui import QKeyEvent
from PySide6.QtWidgets import (
    QHBoxLayout,
    QLabel,
    QPushButton,
    QVBoxLayout,
    QWidget,
)

from slicer.engine.support_builder import NoRoomForSupport, build_graph_mesh, contacts, joined, move_foot
from slicer.model.contracts import SupportGraph, SupportProfile
from slicer.model.profiles import builtin_support_profiles
from slicer.model.scene import ModelNode
from slicer.ui.common.icons import icon as load_icon
from slicer.ui.common.widgets import CollapsibleSection, KVRow, LabeledRow, SliderSpin
from slicer.ui.tools.tool_base import ToolBase, ToolContext
from slicer.ui.viewport.interface import GizmoMode, PickKind, PickResult

from ._common import (
    TINT_BAD,
    TINT_CLOSE,
    TINT_OK,
    active_plate,
    check_unlocked,
    clamp_foot_tilt,
    close_note,
    commit_support_graph,
    contact_spots,
    current_profile,
    delete_support_selection,
    expand_support_selection_to_unit,
    gaps_to,
    kind_str,
    new_support,
    node_mesh_arrays,
    split_supports,
    target_node,
)

_SEL_KEY = "support_edit_selection"
_DRAG_KEY = "support_edit_drag"
MAX_FOOT_TILT_DEG = 30.0
_HINT = "Правка поддержек: выберите опору щелчком, перетащите или нажмите Del"


@dataclass
class _Held:
    """Опора, которую ведут мышью."""

    before: SupportGraph  # все опоры модели, пока её не переставили
    own: SupportGraph  # она сама
    rest: SupportGraph  # остальные
    foot: str  # имя пятки, если взялись за неё: тогда едет только пятка
    spots: np.ndarray  # где модель держат остальные


def _braces(graph: SupportGraph) -> int:
    return sum(kind_str(e.kind) == "brace" for e in graph.edges)


def _lean(part: SupportGraph) -> float:
    """Наклон стойки от отвеса, в градусах."""
    at = part.node_map()
    lines = [(at[e.a].pos, at[e.b].pos) for e in part.edges if kind_str(e.kind) in ("mid", "tree")]
    return max((math.degrees(math.atan2(math.dist(a[:2], b[:2]), abs(a[2] - b[2]))) for a, b in lines), default=0.0)


class SupportsEditTool(ToolBase):
    """Click / Ctrl+click / Marquee select & drag-edit support nodes (`tool_id='support_edit'`)."""

    tool_id = "support_edit"
    title = "Редактировать поддержки"
    category = "supports"
    follows = ("selection_changed", "scene_changed", "supports_changed")

    def __init__(self, ctx: ToolContext, parent: QWidget | None = None) -> None:
        super().__init__(ctx, parent)
        self._owner_node_id: str = ""
        self._selected_ids: set[str] = set()
        self._model_choice: set[str] = set()  # какие модели выделены в списке
        self._held: _Held | None = None
        self._last_tilt_deg: float = 0.0

        self._builtins: dict[str, SupportProfile] = {
            p.name: p for p in builtin_support_profiles()
        }

        root = QVBoxLayout(self)
        root.setContentsMargins(6, 6, 6, 6)
        root.setSpacing(6)

        # Selection summary & action buttons
        sel_sec = CollapsibleSection("Выбор поддержек", expanded=True, parent=self)
        self.kv_selected = KVRow("Выбрано узлов/рёбер:", "0", tone="accent")
        self.kv_tilt = KVRow("Наклон стойки:", "0.0° (макс. 30°)", tone="muted")
        sel_sec.add_widget(self.kv_selected)
        sel_sec.add_widget(self.kv_tilt)

        row_sel = QHBoxLayout()
        row_sel.setSpacing(4)
        self.btn_select_all = QPushButton("Все", sel_sec)
        self.btn_select_all.clicked.connect(self.select_all_supports)
        self.btn_invert = QPushButton("Инвертировать", sel_sec)
        self.btn_invert.clicked.connect(self.invert_selection)
        self.btn_clear_sel = QPushButton("Снять", sel_sec)
        self.btn_clear_sel.clicked.connect(self.clear_selection)
        row_sel.addWidget(self.btn_select_all)
        row_sel.addWidget(self.btn_invert)
        row_sel.addWidget(self.btn_clear_sel)
        sel_sec.add_layout(row_sel)

        self.btn_delete = QPushButton("Удалить выбранные (Del)", sel_sec)
        self.btn_delete.setIcon(load_icon("delete", size=14))
        self.btn_delete.setProperty("danger", True)
        self.btn_delete.clicked.connect(self.delete_selected_supports)
        sel_sec.add_widget(self.btn_delete)
        root.addWidget(sel_sec)

        # Per-support overrides
        ov_sec = CollapsibleSection("Параметры выбранных опор", expanded=True, parent=self)
        self.sp_tip_d = SliderSpin(0.15, 2.0, 0.4, step=0.05, decimals=2, suffix=" мм")
        self.sp_pillar_d = SliderSpin(0.3, 4.0, 1.0, step=0.05, decimals=2, suffix=" мм")
        self.sp_bot_d = SliderSpin(0.3, 5.0, 1.2, step=0.05, decimals=2, suffix=" мм")
        ov_sec.add_widget(LabeledRow("Ø наконечника:", self.sp_tip_d, label_width=106))
        ov_sec.add_widget(LabeledRow("Ø стойки верх:", self.sp_pillar_d, label_width=106))
        ov_sec.add_widget(LabeledRow("Ø стойки низ:", self.sp_bot_d, label_width=106))

        preset_row = QHBoxLayout()
        preset_row.setSpacing(4)
        for pname in ("Лёгкий", "Средний", "Тяжёлый"):
            pb = QPushButton(pname, ov_sec)
            pb.clicked.connect(lambda _=False, n=pname: self.apply_profile_override(n))
            preset_row.addWidget(pb)
        ov_sec.add_layout(preset_row)

        self.btn_apply_ov = QPushButton("Применить диаметры", ov_sec)
        self.btn_apply_ov.setProperty("accent", True)
        self.btn_apply_ov.clicked.connect(self.apply_diameter_overrides)
        ov_sec.add_widget(self.btn_apply_ov)
        root.addWidget(ov_sec)

        hint = QLabel(
            "Клик / Ctrl+клик / Рамка — выбор поддержек.\n"
            "Потяните опору по модели: она встанет, где отпустите. Пятку ведите по столу (наклон ≤ 30°).\n"
            "Delete / Backspace удаляет ТОЛЬКО выбранные поддержки.",
            self,
        )
        hint.setWordWrap(True)
        hint.setProperty("muted", True)
        root.addWidget(hint)
        root.addStretch(1)

    # ------------------------------------------------------------------
    # Selection Introspection
    # ------------------------------------------------------------------

    @property
    def selected_ids(self) -> set[str]:
        return set(self._selected_ids)

    @property
    def owner_node_id(self) -> str:
        return self._owner_node_id

    @property
    def last_tilt_deg(self) -> float:
        return self._last_tilt_deg

    def _resolve_owner_node(self):
        plate = active_plate(self.ctx)
        if plate is None:
            return None
        if self._owner_node_id:
            node = plate.get_node(self._owner_node_id)
            if node is not None:
                return node
        node = target_node(self.ctx)
        if node is not None:
            self._owner_node_id = node.node_id
        return node

    def _update_ui_and_markers(self) -> None:
        self.kv_selected.set_value(str(len(self._selected_ids)), tone="accent" if self._selected_ids else "muted")
        self._show_tilt()

        vp = self.ctx.viewport
        if vp is None:
            return
        node = self._resolve_owner_node()
        graph = node.supports if node is not None and self._selected_ids else SupportGraph()
        lit, _edges = expand_support_selection_to_unit(graph, self._selected_ids)
        vp.set_selected_supports(self._owner_node_id, lit)
        # У распорок кубиков нет: выбранная белеет вся, для этого поверх неё рисуется такая же чуть толще
        picked = [
            replace(e, d_start=e.d_start + 0.2, d_end=e.d_end + 0.2)
            for i, e in enumerate(graph.edges)
            if kind_str(e.kind) == "brace" and (e.id or f"edge_{i}") in self._selected_ids
        ]
        ends = {i for e in picked for i in (e.a, e.b)}
        part = SupportGraph(nodes=[n for n in graph.nodes if n.id in ends], edges=picked)
        self._show_body(_SEL_KEY, part if picked else None, (1.0, 1.0, 1.0, 1.0))

    def _show_tilt(self) -> None:
        self.kv_tilt.set_value(
            f"{self._last_tilt_deg:.1f}° (макс. {MAX_FOOT_TILT_DEG:.0f}°)",
            tone="warn" if self._last_tilt_deg >= MAX_FOOT_TILT_DEG - 0.5 else "muted",
        )

    def _show_body(self, key: str, part: SupportGraph | None, rgba: tuple[float, float, float, float]) -> None:
        """Нарисовать поверх сцены тело этих опор одним цветом. `None` убирает его."""
        mesh = build_graph_mesh(part, current_profile(self.ctx), include_raft=False) if part is not None else None
        if mesh is None:
            self.ctx.viewport.set_ghost_mesh(key, None, None)
        else:
            self.ctx.viewport.set_ghost_mesh(key, mesh.vertices.astype(np.float32), mesh.faces.astype(np.uint32), rgba)

    def _sync_spinboxes_from_selection(self) -> None:
        node = self._resolve_owner_node()
        if node is None or not self._selected_ids:
            return
        sel_nodes, sel_edges = expand_support_selection_to_unit(node.supports, self._selected_ids)
        for idx, e in enumerate(node.supports.edges):
            eid = e.id or f"edge_{idx}"
            if eid in sel_edges or e.a in sel_nodes or e.b in sel_nodes:
                ek = kind_str(e.kind)
                if ek == "top":
                    self.sp_tip_d.set_value(e.d_start, emit=False)
                    self.sp_pillar_d.set_value(e.d_end, emit=False)
                elif ek == "mid":
                    self.sp_pillar_d.set_value(e.d_start, emit=False)
                    self.sp_bot_d.set_value(e.d_end, emit=False)

    # ------------------------------------------------------------------
    # Lifecycle
    # ------------------------------------------------------------------

    def activate(self) -> None:
        super().activate()
        self._owner_node_id, self._model_choice = "", set()
        if self.ctx.viewport is not None:
            self.ctx.viewport.set_gizmo_mode(GizmoMode.SUPPORT_EDIT)
        self.refresh()
        self.ctx.set_status(_HINT, 0)

    def refresh(self) -> None:
        """Выбраны только те опоры, что ещё стоят, и только у той модели, что выделена в списке."""
        plate = active_plate(self.ctx)
        chosen = set(plate.selected_ids) if plate is not None else set()
        if chosen != self._model_choice:
            self._model_choice, self._owner_node_id = chosen, ""
            self._selected_ids.clear()
        node = self._resolve_owner_node()
        graph = node.supports if node is not None else SupportGraph()
        self._selected_ids &= {n.id for n in graph.nodes} | {e.id or f"edge_{i}" for i, e in enumerate(graph.edges)}
        self._update_ui_and_markers()

    def deactivate(self) -> None:
        self._selected_ids.clear()
        self._held = None
        self._show_move(None)
        if self.ctx.viewport is not None:
            self.ctx.viewport.set_gizmo_mode(GizmoMode.NONE)
            self.ctx.viewport.set_ghost_mesh(_SEL_KEY, None, None)
            self.ctx.viewport.set_selected_supports("", ())
        super().deactivate()

    # ------------------------------------------------------------------
    # Selection Actions
    # ------------------------------------------------------------------

    def select_all_supports(self) -> int:
        node = self._resolve_owner_node()
        if node is None or node.supports.is_empty():
            self._selected_ids.clear()
            self._update_ui_and_markers()
            return 0
        self._selected_ids = {n.id for n in node.supports.nodes if kind_str(n.kind) == "tip"}
        if not self._selected_ids:
            self._selected_ids = {n.id for n in node.supports.nodes}
        self._sync_spinboxes_from_selection()
        self._update_ui_and_markers()
        return len(self._selected_ids)

    def invert_selection(self) -> int:
        """Invert selection among support tip nodes (or all nodes if no tips)."""
        node = self._resolve_owner_node()
        if node is None or node.supports.is_empty():
            return 0
        all_tips = {n.id for n in node.supports.nodes if kind_str(n.kind) == "tip"}
        universe = all_tips if all_tips else {n.id for n in node.supports.nodes}
        # Map currently selected nodes to their tip units so inverting works intuitively
        currently_covered, _ = expand_support_selection_to_unit(node.supports, self._selected_ids)
        self._selected_ids = universe - currently_covered
        self._sync_spinboxes_from_selection()
        self._update_ui_and_markers()
        return len(self._selected_ids)

    def clear_selection(self) -> None:
        self._selected_ids.clear()
        self._update_ui_and_markers()

    def delete_selected_supports(self) -> int:
        """Delete ONLY selected support nodes/edges via `SupportsCommand`."""
        node = self._resolve_owner_node()
        if node is None or not self._selected_ids or node.supports.is_empty():
            return 0
        before = copy.deepcopy(node.supports)
        after, removed = delete_support_selection(before, self._selected_ids)
        if removed <= 0:
            return 0
        self._selected_ids.clear()
        commit_support_graph(self.ctx, node, before, after, label="Удалить выбранные поддержки")
        self._update_ui_and_markers()
        lost = (len(contacts(before)) - len(contacts(after)), _braces(before) - _braces(after))
        text = " · ".join(f"{what}: {n}" for what, n in zip(("опор", "распорок"), lost) if n)
        self.ctx.set_status(f"Удалено {text}", 3000)
        return removed

    # ------------------------------------------------------------------
    # Per-Support Overrides
    # ------------------------------------------------------------------

    def apply_diameter_overrides(self) -> bool:
        node = self._resolve_owner_node()
        if node is None or not self._selected_ids or node.supports.is_empty():
            return False

        before = copy.deepcopy(node.supports)
        after = copy.deepcopy(before)
        sel_nodes, sel_edges = expand_support_selection_to_unit(after, self._selected_ids)

        tip_d = float(self.sp_tip_d.value())
        pil_d = float(self.sp_pillar_d.value())
        bot_d = float(self.sp_bot_d.value())

        changed = False
        for idx, e in enumerate(after.edges):
            eid = e.id or f"edge_{idx}"
            if eid in sel_edges or e.a in sel_nodes or e.b in sel_nodes:
                ek = kind_str(e.kind)
                if ek == "top":
                    e.d_start = tip_d
                    e.d_end = pil_d
                    changed = True
                elif ek == "mid":
                    e.d_start = pil_d
                    e.d_end = bot_d
                    changed = True
                elif ek == "mini":
                    e.d_start = tip_d
                    e.d_end = tip_d
                    changed = True

        if not changed:
            return False
        note = commit_support_graph(self.ctx, node, before, after, label="Изменить диаметры опор")
        self.ctx.set_status(f"Параметры выбранных поддержек обновлены{note}", 2500)
        return True

    def apply_profile_override(self, profile_name: str) -> bool:
        prof = self._builtins.get(profile_name)
        if prof is None:
            return False
        self.sp_tip_d.set_value(prof.tip_d, emit=False)
        self.sp_pillar_d.set_value(prof.pillar_d, emit=False)
        self.sp_bot_d.set_value(prof.pillar_bottom_d, emit=False)
        return self.apply_diameter_overrides()

    # ------------------------------------------------------------------
    # Viewport Picking, Marquee & Drag Editing (<= 30° foot tilt!)
    # ------------------------------------------------------------------

    def on_pick(self, result: PickResult) -> None:
        ctrl = bool(result.modifiers & int(Qt.KeyboardModifier.ControlModifier.value))
        shift = bool(result.modifiers & int(Qt.KeyboardModifier.ShiftModifier.value))

        if result.hit and result.kind in (PickKind.SUPPORT_NODE, PickKind.SUPPORT_EDGE) and result.sub_id:
            if result.node_id and result.node_id != self._owner_node_id:
                self._owner_node_id = result.node_id
                if not (ctrl or shift):
                    self._selected_ids.clear()
            if ctrl:
                if result.sub_id in self._selected_ids:
                    self._selected_ids.remove(result.sub_id)
                else:
                    self._selected_ids.add(result.sub_id)
            elif shift:
                self._selected_ids.add(result.sub_id)
            else:
                self._selected_ids = {result.sub_id}
            self._sync_spinboxes_from_selection()
            self._update_ui_and_markers()
            return

        if not (ctrl or shift):
            self._selected_ids.clear()
            self._update_ui_and_markers()

    def on_marquee(self, rect_xywh: tuple[int, int, int, int], hit_ids: list[str]) -> None:
        """Рамка выбирает опоры одной модели: той, с которой работают, а если её опор в рамке нет, той, где их больше."""
        inside: dict[str, set[str]] = {}
        for raw in hit_ids:
            nid, _, sub = raw.rpartition(":")
            inside.setdefault(nid or self._owner_node_id, set()).add(sub)
        if inside and self._owner_node_id not in inside:
            self._owner_node_id = max(inside, key=lambda nid: len(inside[nid]))
        node = self._resolve_owner_node()
        if node is None:
            return
        nodes, _edges = expand_support_selection_to_unit(node.supports, inside.get(node.node_id, set()))
        self._selected_ids = {n.id for n in contacts(node.supports) if n.id in nodes}
        self._sync_spinboxes_from_selection()
        self._update_ui_and_markers()

    def _take(self, start: PickResult) -> _Held | None:
        """Взяться за опору там, где нажали. Распорку и ствол дерева не ведут: внизу написано, почему."""
        plate = active_plate(self.ctx)
        node = plate.get_node(start.node_id) if plate is not None and start.node_id else None
        if node is None or start.kind not in (PickKind.SUPPORT_NODE, PickKind.SUPPORT_EDGE):
            return None
        graph = node.supports
        rest, own = split_supports(graph, {start.sub_id})
        foot = next((n.id for n in own.nodes if n.id == start.sub_id and kind_str(n.kind) == "foot"), "")
        if not foot and len(contacts(own)) != 1:
            trunk = "Это ствол дерева: потяните за кончик ветки или за пятку"
            self.ctx.set_status(trunk if contacts(own) else "Распорку не перетащить, её можно только удалить", 0)
            return None
        self._owner_node_id = node.node_id
        self._selected_ids = {start.sub_id}
        self._sync_spinboxes_from_selection()
        self._update_ui_and_markers()
        return _Held(graph, own, rest, foot, contact_spots(node, rest))

    def _moved(self, node: ModelNode, held: _Held, to: PickResult) -> tuple[SupportGraph, SupportGraph]:
        """Опоры модели, если отпустить взятую здесь, и та их часть, что встанет на новое место.

        Если ей тут не встать, `NoRoomForSupport`."""
        if held.foot:
            check_unlocked(node)
            at = held.before.node_map()
            strut = next(e for e in held.before.edges if held.foot in (e.a, e.b))
            top = strut.a if strut.b == held.foot else strut.b
            if to.kind != PickKind.BED:
                raise NoRoomForSupport("пятку можно вести только по столу")
            pos, _tilt = clamp_foot_tilt(at[top].pos, to.pos_xyz[:2], at[held.foot].pos[2], MAX_FOOT_TILT_DEG)
            after = move_foot(*node_mesh_arrays(node), held.before, held.foot, pos)
            part = replace(after, nodes=[n for n in after.nodes if n.id in (top, held.foot)], edges=[strut])
            return after, part

        if to.kind != PickKind.MODEL or to.node_id != node.node_id:
            raise NoRoomForSupport("вести её можно только по своей модели")
        # На новом месте опора остаётся такой же: те же диаметры, отвесная остаётся отвесной, короткая короткой
        prof = current_profile(self.ctx)
        for e in held.own.edges:
            kind = kind_str(e.kind)
            if kind == "top":
                prof.tip_d, prof.pillar_d = e.d_start, e.d_end
            elif kind == "mid":
                prof.pillar_bottom_d = e.d_end
            elif kind == "mini":
                prof.mini_d = e.d_start
        tip = contacts(held.own)[0]
        away = max(math.dist(n.pos[:2], tip.pos[:2]) for n in held.own.nodes)
        tilt = away > 0.01 if tip.normal[2] > -0.999 else prof.adaptive
        place = partial(new_support, node, to.pos_xyz, to.normal_xyz, prof, held.before.raft, tilt=tilt)
        new = None
        if all(kind_str(e.kind) == "mini" for e in held.own.edges):
            with suppress(NoRoomForSupport):  # дальше своей длины мини-опора не достаёт, там встанет обычная
                new = place(mini=True)
        new = new or place()
        return joined(held.rest, new), new

    def _close_note(self, held: _Held, part: SupportGraph) -> str:
        """Предупреждение, если кончик опоры на новом месте внутри круга соседней."""
        if held.foot:
            return ""
        gaps = gaps_to(held.spots, contacts(part)[0].pos)
        return close_note(gaps, max(0.5, current_profile(self.ctx).spacing))

    def _show_move(self, spot: tuple[float, float, float] | None, tint=TINT_OK, part: SupportGraph | None = None) -> None:
        """Отметка на новом месте и полупрозрачная опора, которая там встанет. Без `spot` убрать и то и другое."""
        vp = self.ctx.viewport
        if vp is None:
            return
        vp.set_markers(_DRAG_KEY, [spot] if spot is not None else [], (*tint, 1.0), size_px=12.0)
        self._show_body(_DRAG_KEY, part, (*tint, 0.42))

    def on_drag(self, start: PickResult, current: PickResult) -> None:
        """Опора стоит на месте, пока её не отпустят. Новое место показывает полупрозрачная, как в «Вручную»."""
        if self._held is None:
            self._held = self._take(start)
        held, node = self._held, self._resolve_owner_node()
        if held is None or node is None:
            return
        what = "Пятка" if held.foot else "Опора"
        try:
            _after, part = self._moved(node, held, current)
        except NoRoomForSupport as exc:
            self._show_move(current.pos_xyz if current.hit else None, TINT_BAD)
            self.ctx.set_status(f"{what} сюда не встанет: {exc}", 0)
            return
        near = self._close_note(held, part)
        spot = part.node_map()[held.foot] if held.foot else contacts(part)[0]
        self._show_move(spot.pos, TINT_CLOSE if near else TINT_OK, part)
        self._last_tilt_deg = _lean(part)
        self._show_tilt()
        lean = f", наклон стойки {self._last_tilt_deg:.0f}° из {MAX_FOOT_TILT_DEG:.0f}°" if held.foot else ""
        self.ctx.set_status(f"{what} встанет, но {near}" if near else f"{what} встанет, где отпустите{lean}", 0)

    def on_drag_end(self, start: PickResult, end: PickResult) -> None:
        held, self._held = self._held, None
        self._show_move(None)
        node = self._resolve_owner_node()
        if held is None or node is None:
            return
        what = "Пятка" if held.foot else "Опора"
        try:
            if node.supports is not held.before:
                raise NoRoomForSupport("опоры тем временем изменились")
            after, part = self._moved(node, held, end)
        except NoRoomForSupport as exc:
            self.ctx.set_status(f"{what} осталась на месте: {exc}", 0)
            return
        near = self._close_note(held, part)
        braces = _braces(held.before) - _braces(after)
        note = commit_support_graph(self.ctx, node, held.before, after, label=f"{what}: новое место")
        # После дописки об отверстии на месте этой опоры стоит уже другая, рядом с ним
        self._selected_ids = set() if note else {held.foot or contacts(part)[0].id}
        self._last_tilt_deg = _lean(part)
        self._sync_spinboxes_from_selection()
        self._update_ui_and_markers()
        text = f"{what} переставлена" + (f", наклон стойки {self._last_tilt_deg:.0f}°" if held.foot else "")
        text += f", но {near}" if near else ""
        if not held.foot and any(kind_str(e.kind) == "tree" for e in held.own.edges):
            text += " · теперь отдельно от дерева"
        text += f" · распорок снято: {braces}" if braces else ""
        self.ctx.set_status(text + note, 2500)

    # ------------------------------------------------------------------
    # CRITICAL FIX: Key Interception (Delete / Backspace)
    # ------------------------------------------------------------------

    def on_key_press(self, event: QKeyEvent) -> bool:
        """Intercept Delete / Backspace to delete ONLY selected supports (never the model!)."""
        key = event.key()
        mods = event.modifiers()

        if key in (Qt.Key.Key_Delete, Qt.Key.Key_Backspace):
            if self._selected_ids:
                self.delete_selected_supports()
            else:
                self.ctx.set_status("Нет выбранных поддержек для удаления", 2000)
            event.accept()
            return True

        if key == Qt.Key.Key_A and bool(mods & Qt.KeyboardModifier.ControlModifier):
            self.select_all_supports()
            event.accept()
            return True

        if key == Qt.Key.Key_Escape and self._selected_ids:
            self.clear_selection()
            event.accept()
            return True

        return False
