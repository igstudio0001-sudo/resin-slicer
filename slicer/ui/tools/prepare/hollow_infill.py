"""Hollow & Internal Infill tool: non-destructive ModifierCommand + async 3D mesh baking."""
from __future__ import annotations

import copy
import uuid
from typing import Literal

import numpy as np
from PySide6.QtCore import QSize
from PySide6.QtWidgets import (
    QCheckBox,
    QComboBox,
    QDoubleSpinBox,
    QHBoxLayout,
    QLabel,
    QProgressBar,
    QPushButton,
    QVBoxLayout,
    QWidget,
)

from slicer.engine.contracts import InfillSpec, JobHandle, JobLane
from slicer.engine.sdf_hollow import HollowBakeError
from slicer.model.contracts import ModifierKind, ModifierSpec
from slicer.model.scene import ModelNode
from slicer.model.undo import ModifierCommand
from slicer.ui.common.icons import icon as load_icon
from slicer.ui.common.widgets import (
    CollapsibleSection,
    KVRow,
    LabeledRow,
    SegmentedControl,
    SliderSpin,
)
from slicer.ui.tools.prepare._helpers import (
    ReplaceMeshCommand,
    about,
    catch_up,
    model_state,
    outdated,
    selected_or_first_node,
    sync_viewport,
    world_mesh_to_node_transform,
)
from slicer.ui.tools.tool_base import ToolBase, ToolContext

_QUALITY_PRESETS: tuple[tuple[str, float], ...] = (
    ("Черновое (0.40 мм)", 0.40),
    ("Среднее (0.25 мм)", 0.25),
    ("Высокое (0.15 мм)", 0.15),
    ("Ультра (0.10 мм)", 0.10),
)


_BAKE_REFUSALS: dict[str, str] = {
    "not_solid": (
        "Полость не запечена, модель не тронута: она не замкнута, и вырезать полость, не испортив поверхность, нельзя. "
        "Почините модель в «Ремонте» и запеките ещё раз или нажмите «Применить модификатор»: в слоях полость будет."
    ),
    "too_dense": (
        "Полость не запечена, модель не тронута: заполнение слишком частое, сетка получится огромной. "
        "Уменьшите плотность, сделайте рёбра толще или нажмите «Применить модификатор»: в слоях заполнение будет."
    ),
}


class HollowInfillTool(ToolBase):
    """3D SDF Hollowing + Grid/Hive/Scaffold Infill (non-destructive modifier & optional mesh bake)."""

    tool_id = "hollow_infill"
    title = "Полость и заполнение"
    category = "prepare"
    follows = ("selection_changed", "scene_changed", "modifiers_changed", "transform_changed")

    def __init__(self, ctx: ToolContext, parent: QWidget | None = None) -> None:
        super().__init__(ctx, parent)
        self._active_job: JobHandle | None = None
        self._shown: tuple | None = None  # какая модель и какая у неё полость показаны
        self._build_ui()

    def _build_ui(self) -> None:
        root = QVBoxLayout(self)
        root.setContentsMargins(6, 6, 6, 6)
        root.setSpacing(8)

        # --- Hollow parameters ---
        sec_hollow = CollapsibleSection("Параметры полости (3D SDF)", expanded=True, parent=self)

        self.wall_spin = SliderSpin(0.5, 10.0, 2.0, step=0.1, decimals=2, suffix=" мм", parent=self)
        sec_hollow.add_widget(LabeledRow("Толщина стенки", self.wall_spin, label_width=104, parent=self))

        self.mode_seg = SegmentedControl(
            [
                ("inner", "Внутрь"),
                ("outer", "Наружу"),
                ("bottom_through", "Сквозь дно"),
            ],
            parent=self,
        )
        sec_hollow.add_widget(LabeledRow("Режим", self.mode_seg, label_width=70, parent=self))

        self.quality_combo = QComboBox(self)
        for label, pitch in _QUALITY_PRESETS:
            self.quality_combo.addItem(label, pitch)
        self.quality_combo.setCurrentIndex(1)
        self.quality_combo.setPlaceholderText("Свой шаг")
        self.quality_combo.currentIndexChanged.connect(self._on_quality_changed)
        sec_hollow.add_widget(LabeledRow("Качество", self.quality_combo, label_width=104, parent=self))

        self.voxel_spin = QDoubleSpinBox(self)
        self.voxel_spin.setRange(0.08, 1.50)
        self.voxel_spin.setSingleStep(0.05)
        self.voxel_spin.setDecimals(2)
        self.voxel_spin.setValue(0.25)
        self.voxel_spin.setSuffix(" мм")
        self.voxel_spin.setToolTip(
            "Чем мельче шаг, тем острее углы полости и тем уже места, куда она заходит.\n"
            "Толщина стенки от него не зависит: она всегда такая, как задана выше."
        )
        self.quality_combo.setToolTip(self.voxel_spin.toolTip())
        sec_hollow.add_widget(LabeledRow("Шаг вокселя", self.voxel_spin, label_width=104, parent=self))

        self.keep_main_cb = QCheckBox("Только основная полость", self)
        self.keep_main_cb.setChecked(True)
        sec_hollow.add_widget(self.keep_main_cb)

        root.addWidget(sec_hollow)

        # --- Infill parameters ---
        sec_infill = CollapsibleSection("Внутреннее заполнение (Infill)", expanded=True, parent=self)

        self.pattern_seg = SegmentedControl(
            [
                ("none", "Нет"),
                ("grid", "Сетка"),
                ("hive", "Соты"),
                ("scaffold", "Каркас"),
            ],
            parent=self,
        )
        self.pattern_seg.current_changed.connect(self._on_pattern_changed)
        sec_infill.add_widget(self.pattern_seg)

        self.density_spin = SliderSpin(5.0, 80.0, 20.0, step=1.0, decimals=0, suffix=" %", parent=self)
        sec_infill.add_widget(LabeledRow("Плотность", self.density_spin, label_width=104, parent=self))

        self.infill_wall_spin = SliderSpin(0.3, 3.0, 0.8, step=0.1, decimals=2, suffix=" мм", parent=self)
        sec_infill.add_widget(LabeledRow("Толщина рёбер", self.infill_wall_spin, label_width=104, parent=self))

        root.addWidget(sec_infill)

        # --- Actions ---
        sec_act = CollapsibleSection("Применение", expanded=True, parent=self)
        self.row_status = KVRow("Модификатор", "Не задан", parent=self)
        self.row_volume = KVRow("Объём модели", "—", parent=self)
        sec_act.add_widget(self.row_status)
        sec_act.add_widget(self.row_volume)

        mod_row = QHBoxLayout()
        mod_row.setSpacing(6)
        self.btn_apply_mod = QPushButton("Применить модификатор", self)
        self.btn_apply_mod.setProperty("accent", True)
        self.btn_apply_mod.setIcon(load_icon("hollow", size=15))
        self.btn_apply_mod.setIconSize(QSize(15, 15))
        self.btn_apply_mod.clicked.connect(self.apply_modifier)
        mod_row.addWidget(self.btn_apply_mod, 1)

        self.btn_clear_mod = QPushButton("Снять", self)
        self.btn_clear_mod.clicked.connect(self.clear_modifier)
        for b in (self.btn_apply_mod, self.btn_clear_mod):
            b.setStyleSheet("padding: 5px 1px;")
        mod_row.addWidget(self.btn_clear_mod, 0)
        sec_act.add_layout(mod_row)

        bake_row = QHBoxLayout()
        bake_row.setSpacing(6)
        self.btn_bake = QPushButton("Запечь 3D-меш", self)
        self.btn_bake.setIcon(load_icon("infill", size=15))
        self.btn_bake.setIconSize(QSize(15, 15))
        self.btn_bake.clicked.connect(self.start_bake_mesh)
        bake_row.addWidget(self.btn_bake, 1)

        self.btn_cancel_bake = QPushButton("Стоп", self)
        self.btn_cancel_bake.setVisible(False)
        self.btn_cancel_bake.clicked.connect(self._cancel_job)
        bake_row.addWidget(self.btn_cancel_bake, 0)
        sec_act.add_layout(bake_row)

        self.progress_bar = QProgressBar(self)
        self.progress_bar.setRange(0, 100)
        self.progress_bar.setVisible(False)
        sec_act.add_widget(self.progress_bar)

        self.info_label = QLabel("", self)
        self.info_label.setProperty("muted", True)
        self.info_label.setWordWrap(True)
        sec_act.add_widget(self.info_label)

        root.addWidget(sec_act)
        root.addStretch(1)

        self._on_pattern_changed(self.pattern_seg.current_key())

    def activate(self) -> None:
        super().activate()
        self.sync_from_selection()

    def deactivate(self) -> None:
        self._cancel_job()
        super().deactivate()

    def _on_quality_changed(self, idx: int) -> None:
        pitch = self.quality_combo.itemData(idx)
        if pitch is not None:
            self.voxel_spin.setValue(float(pitch))

    def _on_pattern_changed(self, key: str) -> None:
        has_infill = key != "none"
        self.density_spin.setEnabled(has_infill)
        self.infill_wall_spin.setEnabled(has_infill)

    @staticmethod
    def _state_of(node: ModelNode | None) -> tuple | None:
        if node is None:
            return None
        mods = node.active_modifiers(ModifierKind.HOLLOW) + node.active_modifiers(ModifierKind.INFILL)
        return node.node_id, node.mesh_sha256, [(m.id, dict(m.params)) for m in mods]

    def refresh(self) -> None:
        """Поля заполняются заново, только если у модели появилась или сменилась полость: набранное не пропадает."""
        node = selected_or_first_node(self.ctx.project)
        state = self._state_of(node)
        if state is not None and state != self._shown and state[-1]:
            self.sync_from_selection()
        else:
            self._show_state(node)

    def _show_state(self, node: ModelNode | None) -> None:
        """Что есть у модели на самом деле, а не что набрано в полях."""
        state = self._state_of(node)
        if state != self._shown and self._active_job is None:
            self.info_label.clear()  # сообщение было о другой модели или о полости, которой уже нет
        self._shown = state
        if node is None:
            self.row_status.set_value("Нет модели", tone="muted")
            self.row_volume.set_value("—", tone="muted")
            return
        hollow_mods = node.active_modifiers(ModifierKind.HOLLOW)
        if hollow_mods:
            self.row_status.set_value(f"Стенка {float(hollow_mods[-1].params.get('wall_mm', 2.0)):.1f} мм", tone="ok")
        else:
            self.row_status.set_value("Не задан", tone="muted")
        self.row_volume.set_value(f"{node.estimate_volume_mm3() / 1000.0:.2f} мл", tone="accent")

    def sync_from_selection(self) -> None:
        """Populate UI widgets from currently selected node's HOLLOW/INFILL modifiers."""
        node = selected_or_first_node(self.ctx.project)
        self._show_state(node)
        if node is None:
            return

        hollow_mods = node.active_modifiers(ModifierKind.HOLLOW)
        if hollow_mods:
            p = hollow_mods[-1].params
            voxel = float(p.get("voxel_mm", 0.25))
            self.wall_spin.set_value(float(p.get("wall_mm", 2.0)), emit=False)
            self.mode_seg.set_current_key(str(p.get("mode", "inner")), emit=False)
            self.quality_combo.setCurrentIndex(self.quality_combo.findData(voxel))
            self.voxel_spin.setValue(voxel)
            self.keep_main_cb.setChecked(bool(p.get("keep_main_cavity", True)))

        infill_mods = node.active_modifiers(ModifierKind.INFILL)
        if infill_mods:
            ip = infill_mods[-1].params
            pat = str(ip.get("pattern", "none"))
            self.pattern_seg.set_current_key(pat, emit=False)
            self.density_spin.set_value(float(ip.get("density_pct", 20.0)), emit=False)
            self.infill_wall_spin.set_value(float(ip.get("wall_mm", 0.8)), emit=False)
            self._on_pattern_changed(pat)
        else:
            self.pattern_seg.set_current_key("none", emit=False)
            self._on_pattern_changed("none")

    def _current_infill_spec(self) -> InfillSpec | None:
        pat = self.pattern_seg.current_key()
        if pat == "none":
            return None
        return InfillSpec(
            pattern=pat,  # type: ignore[arg-type]
            density_pct=float(self.density_spin.value()),
            wall_mm=float(self.infill_wall_spin.value()),
        )

    def apply_modifier(self) -> bool:
        """Apply non-destructive HOLLOW (+ optional INFILL) modifiers via `ModifierCommand`."""
        node = selected_or_first_node(self.ctx.project)
        if node is None:
            self.ctx.set_status("Выберите модель для полости", 3000)
            return False

        plate = self.ctx.project.active_plate()
        before = [copy.deepcopy(m) for m in node.modifier_stack]
        kept = [m for m in before if m.kind not in (ModifierKind.HOLLOW, ModifierKind.INFILL)]

        wall_mm = float(self.wall_spin.value())
        mode = self.mode_seg.current_key() or "inner"
        voxel_mm = float(self.voxel_spin.value())
        keep_main = bool(self.keep_main_cb.isChecked())

        kept.append(
            ModifierSpec(
                id=f"hollow_{uuid.uuid4().hex[:8]}",
                kind=ModifierKind.HOLLOW,
                params={
                    "wall_mm": wall_mm,
                    "mode": mode,
                    "voxel_mm": voxel_mm,
                    "keep_main_cavity": keep_main,
                },
                enabled=True,
                label=f"Полость {wall_mm:.1f} мм ({mode})",
            )
        )

        pat = self.pattern_seg.current_key()
        if pat and pat != "none":
            density = float(self.density_spin.value())
            iwall = float(self.infill_wall_spin.value())
            kept.append(
                ModifierSpec(
                    id=f"infill_{uuid.uuid4().hex[:8]}",
                    kind=ModifierKind.INFILL,
                    params={
                        "pattern": pat,
                        "density_pct": density,
                        "wall_mm": iwall,
                    },
                    enabled=True,
                    label=f"Заполнение {pat} {density:.0f}%",
                )
            )

        self.ctx.undo_stack.push(
            ModifierCommand(
                self.ctx.project,
                plate.plate_id,
                node.node_id,
                before,
                kept,
                label="Полость и заполнение",
            )
        )
        self.sync_from_selection()
        msg = f"Модификатор полости применён (стенка {wall_mm:.1f} мм, заполнение: {pat})"
        self.info_label.setText(msg)
        self.ctx.set_status(msg, 3500)
        return True

    def clear_modifier(self) -> None:
        node = selected_or_first_node(self.ctx.project)
        if node is None:
            return
        plate = self.ctx.project.active_plate()
        before = [copy.deepcopy(m) for m in node.modifier_stack]
        kept = [m for m in before if m.kind not in (ModifierKind.HOLLOW, ModifierKind.INFILL)]
        if len(kept) == len(before):
            return
        self.ctx.undo_stack.push(
            ModifierCommand(
                self.ctx.project,
                plate.plate_id,
                node.node_id,
                before,
                kept,
                label="Убрать полость",
            )
        )
        self.sync_from_selection()
        self.info_label.setText("Модификатор полости удалён.")
        self.ctx.set_status("Модификатор полости удалён", 3000)

    def _cancel_job(self) -> None:
        if self._active_job is not None:
            self._active_job.cancel()
            self._active_job = None
        self._set_busy(False)

    def _set_busy(self, busy: bool) -> None:
        self.btn_bake.setEnabled(not busy)
        self.btn_apply_mod.setEnabled(not busy)
        self.btn_cancel_bake.setVisible(busy)
        self.progress_bar.setVisible(busy)
        if not busy:
            self.progress_bar.setValue(0)

    def start_bake_mesh(self) -> JobHandle | None:
        """Asynchronously bake the 3D SDF hollow shell (+ infill) into a real 3D mesh."""
        self._cancel_job()
        node = selected_or_first_node(self.ctx.project)
        if node is None:
            self.ctx.set_status("Выберите модель для запекания", 3000)
            return None

        plate = self.ctx.project.active_plate()
        plate_id = plate.plate_id
        node_id = node.node_id

        placed = node.placed_mesh()
        before, start_m = model_state(node), node.world_matrix_f64().copy()
        verts = np.asarray(placed.vertices, dtype=np.float64).copy()
        faces = np.asarray(placed.faces, dtype=np.int64).copy()
        wall_mm = float(self.wall_spin.value())
        mode: Literal["inner", "outer", "bottom_through"] = self.mode_seg.current_key() or "inner"  # type: ignore[assignment]
        voxel_mm = float(self.voxel_spin.value())
        keep_main = bool(self.keep_main_cb.isChecked())
        infill_spec = self._current_infill_spec()
        engine = self.ctx.engine

        def _worker(progress_cb, cancel_flag):
            grid = engine.build_sdf_hollow(
                verts,
                faces,
                wall_mm=wall_mm,
                mode=mode,
                voxel_mm=voxel_mm,
                keep_main_cavity=keep_main,
                progress_cb=lambda f, m: progress_cb(0.6 * f, m),
                cancel_flag=cancel_flag,
            )
            if grid is None:
                return None, 0.0
            if cancel_flag is not None and cancel_flag.is_set():
                return None, 0.0
            progress_cb(0.65, "Вырезаю полость…")
            baked = grid.bake_hollow_mesh(infill=infill_spec, cancel_flag=cancel_flag)
            progress_cb(1.0, "Готово")
            return baked, grid.cavity_volume_ml()

        def _on_done(res):
            self._active_job = None
            self._set_busy(False)
            why = outdated(self.ctx, plate_id, node_id, before)
            if why:
                msg = about(self.ctx, node) + why
                self.info_label.setText(msg)
                self.ctx.set_status(msg, 4000)
                return
            baked, cav_ml = res
            if baked is None or len(baked.faces) == 0:
                msg = f"{about(self.ctx, node)}Не удалось создать полость: модель слишком тонкая для выбранной стенки."
                self.info_label.setText(msg)
                self.ctx.set_status(msg, 4000)
                return

            nd = self.ctx.project.get_plate(plate_id).get_node(node_id)
            if not catch_up(nd, start_m, baked):
                msg = f"{about(self.ctx, nd)}Модель растянули, пока считалась полость, — запеките её ещё раз"
                self.info_label.setText(msg)
                self.ctx.set_status(msg, 4000)
                return
            remaining_mods = [m for m in nd.modifier_stack if m.kind not in (ModifierKind.HOLLOW, ModifierKind.INFILL)]
            new_tf = world_mesh_to_node_transform(baked)
            self.ctx.undo_stack.push(
                ReplaceMeshCommand(
                    self.ctx.project,
                    plate_id,
                    node_id,
                    baked,
                    new_transform=new_tf,
                    new_modifiers=remaining_mods,
                    clear_supports=False,
                    label="Запечь полость (3D-меш)",
                    own_cavity=True,
                )
            )
            sync_viewport(self.ctx)
            self.sync_from_selection()
            msg = f"{about(self.ctx, nd)}3D-меш полости запечён ({len(baked.faces)} граней, полость {cav_ml:.2f} мл)"
            self.info_label.setText(msg)
            self.ctx.set_status(msg, 4500)

        def _on_err(exc: Exception):
            self._active_job = None
            self._set_busy(False)
            refusal = isinstance(exc, HollowBakeError)
            msg = about(self.ctx, node) + (_BAKE_REFUSALS[exc.reason] if refusal else f"Ошибка запекания полости: {exc}")
            self.info_label.setText(msg)
            self.ctx.set_status(msg, 5000)

        def _on_cancel():
            if self._active_job is not None and not self._active_job.is_cancelled:
                return  # после «Стоп» сразу запекли снова: на экране уже следующий расчёт
            self._active_job = None
            self._set_busy(False)
            self.info_label.setText("Запекание отменено.")

        self._set_busy(True)
        self.info_label.setText(f"Считаю полость: {node.name}…")
        self._active_job = self.ctx.job_manager.submit(
            JobLane.COMPUTE,
            _worker,
            label="Запечь полость",
            on_progress=lambda f, m: self.progress_bar.setValue(int(round(f * 100))),
            on_finished=_on_done,
            on_error=_on_err,
            on_cancelled=_on_cancel,
        )
        return self._active_job

    def apply(self) -> None:
        self.apply_modifier()
