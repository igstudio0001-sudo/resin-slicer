"""Transform inspector panel (`TransformPanel`).

Provides numeric Move X/Y/Z, Rotate X/Y/Z, Scale % + Size mm (with aspect-lock
toggle), Mirror X/Y/Z, Drop to Bed, Center, and Reset Transform. Every edit
pushes a low-RAM undoable `TransformCommand` onto `CommandStack`, updating
`GPUViewport` strictly via uniform matrix updates without rebuilding mesh VBOs.
"""
from __future__ import annotations

import copy
from typing import Literal

from PySide6.QtCore import QSize, Qt, Signal
from PySide6.QtWidgets import (
    QButtonGroup,
    QDoubleSpinBox,
    QGridLayout,
    QHBoxLayout,
    QLabel,
    QPushButton,
    QToolButton,
    QVBoxLayout,
    QWidget,
)

from slicer.model.contracts import Transform
from slicer.model.scene import ModelNode, Project
from slicer.model.undo import CommandStack, TransformCommand
from slicer.ui.common.icons import icon as load_icon
from slicer.ui.common.theme import TOKENS
from slicer.ui.common.widgets import CollapsibleSection
from slicer.ui.viewport.gizmos import euler_matrix, matrix_to_euler_deg

FIT_MARGIN_MM = 1.0  # «По размеру стола»: столько остаётся до края экрана с каждой стороны

_AXIS_COLORS = {
    "X": "#EF4444",
    "Y": "#2ECC71",
    "Z": "#3B82F6",
}


def _axis_spin(
    minimum: float,
    maximum: float,
    step: float,
    decimals: int = 2,
    suffix: str = "",
    parent: QWidget | None = None,
) -> QDoubleSpinBox:
    sb = QDoubleSpinBox(parent)
    sb.setRange(minimum, maximum)
    sb.setSingleStep(step)
    sb.setDecimals(decimals)
    if suffix:
        sb.setSuffix(suffix)
    sb.setKeyboardTracking(False)
    sb.setMinimumWidth(84)  # иначе Qt требует место под самое длинное число диапазона
    return sb


def _axis_badge(axis: str, parent: QWidget | None = None) -> QLabel:
    lbl = QLabel(axis, parent)
    lbl.setAlignment(Qt.AlignmentFlag.AlignCenter)
    lbl.setFixedWidth(16)
    lbl.setStyleSheet(f"color: {_AXIS_COLORS.get(axis, TOKENS['text.muted'])}; font-weight: 700;")
    return lbl


class TransformPanel(QWidget):
    """Numeric Transform inspector pushing undoable `TransformCommand`s."""

    transform_applied = Signal(list)  # list[str] changed node_ids

    def __init__(
        self,
        project: Project | None = None,
        undo_stack: CommandStack | None = None,
        parent: QWidget | None = None,
    ) -> None:
        super().__init__(parent)
        self._project: Project | None = None
        self._undo_stack: CommandStack | None = undo_stack
        self._syncing: bool = False
        self._aspect_locked: bool = True

        root = QVBoxLayout(self)
        root.setContentsMargins(6, 4, 6, 4)
        root.setSpacing(6)

        self._section = CollapsibleSection("Трансформация", expanded=True, parent=self)
        body = self._section.content_layout()
        body.setSpacing(6)

        # --- Move + Rotate: строка на ось — три поля в ряд не помещаются в узкую панель ---
        pr_grid = QGridLayout()
        pr_grid.setContentsMargins(0, 0, 0, 0)
        pr_grid.setSpacing(4)
        pr_grid.setColumnStretch(1, 1)
        pr_grid.setColumnStretch(2, 1)
        pr_grid.addWidget(self._sub_header("Позиция (мм)"), 0, 1)
        pr_grid.addWidget(self._sub_header("Поворот (°)"), 0, 2)
        self.pos_spins: list[QDoubleSpinBox] = []
        self.rot_spins: list[QDoubleSpinBox] = []
        for idx, ax in enumerate(("X", "Y", "Z")):
            pr_grid.addWidget(_axis_badge(ax, self), idx + 1, 0)
            sb = _axis_spin(-1000.0, 1000.0, 0.5, decimals=2, parent=self)
            sb.valueChanged.connect(lambda val, i=idx: self._on_pos_changed(i, val))
            pr_grid.addWidget(sb, idx + 1, 1)
            self.pos_spins.append(sb)

            sb = _axis_spin(-360.0, 360.0, 5.0, decimals=1, suffix="°", parent=self)
            sb.setWrapping(True)
            sb.valueChanged.connect(lambda val, i=idx: self._on_rot_changed(i, val))
            pr_grid.addWidget(sb, idx + 1, 2)
            self.rot_spins.append(sb)
        body.addLayout(pr_grid)

        # --- Поворот на ровный угол вокруг оси стола, а не самой модели ---
        turn_row = QHBoxLayout()
        turn_row.setContentsMargins(0, 0, 0, 0)
        turn_row.setSpacing(3)
        self.turn_axis_btns: list[QPushButton] = []
        self._turn_axes = QButtonGroup(self)
        for idx, ax in enumerate(("X", "Y", "Z")):
            btn = QPushButton(ax, self)
            btn.setCheckable(True)
            btn.setFixedSize(24, 24)
            btn.setStyleSheet("QPushButton { padding: 0px; }")
            btn.setToolTip(f"Вокруг какой оси стола поворачивают кнопки справа: {ax}")
            self._turn_axes.addButton(btn, idx)
            turn_row.addWidget(btn, 0)
            self.turn_axis_btns.append(btn)
        self.turn_axis_btns[2].setChecked(True)  # вокруг вертикали опоры остаются годными
        self.turn_btns: dict[int, QPushButton] = {}
        for deg in (-90, -45, 45, 90):
            btn = QPushButton(f"{deg:+d}°".replace("-", "−"), self)
            btn.setFixedHeight(24)
            btn.setStyleSheet("QPushButton { padding: 2px 4px; }")
            btn.setToolTip("Повернуть выбранные модели на этот угол")
            btn.clicked.connect(lambda _=False, d=deg: self.rotate_by(self._turn_axes.checkedId(), d))
            turn_row.addWidget(btn, 1)
            self.turn_btns[deg] = btn
        body.addLayout(turn_row)

        # --- Scale % + Aspect Lock ---
        scale_hdr_row = QHBoxLayout()
        scale_hdr_row.setContentsMargins(0, 0, 0, 0)
        scale_hdr_row.addWidget(self._sub_header("Масштаб (%) / Размер (мм)"), 1)
        self.lock_aspect_btn = QToolButton(self)
        self.lock_aspect_btn.setCheckable(True)
        self.lock_aspect_btn.setChecked(True)
        self.lock_aspect_btn.setFixedSize(24, 22)
        self.lock_aspect_btn.setIconSize(QSize(14, 14))
        self.lock_aspect_btn.setToolTip("Сохранять пропорции (Aspect Lock)")
        self.lock_aspect_btn.toggled.connect(self._on_aspect_toggled)
        self._sync_aspect_icon()
        scale_hdr_row.addWidget(self.lock_aspect_btn, 0)
        body.addLayout(scale_hdr_row)

        scale_grid = QGridLayout()
        scale_grid.setContentsMargins(0, 0, 0, 0)
        scale_grid.setSpacing(4)
        scale_grid.setColumnStretch(1, 1)
        scale_grid.setColumnStretch(2, 1)
        self.scale_spins: list[QDoubleSpinBox] = []
        self.size_spins: list[QDoubleSpinBox] = []
        for idx, ax in enumerate(("X", "Y", "Z")):
            scale_grid.addWidget(_axis_badge(ax, self), idx, 0)
            sb_pct = _axis_spin(1.0, 5000.0, 5.0, decimals=1, suffix="%", parent=self)
            sb_pct.valueChanged.connect(lambda val, i=idx: self._on_scale_pct_changed(i, val))
            scale_grid.addWidget(sb_pct, idx, 1)
            self.scale_spins.append(sb_pct)

            sb_mm = _axis_spin(0.05, 2000.0, 1.0, decimals=2, suffix=" мм", parent=self)
            sb_mm.valueChanged.connect(lambda val, i=idx: self._on_size_mm_changed(i, val))
            scale_grid.addWidget(sb_mm, idx, 2)
            self.size_spins.append(sb_mm)
        body.addLayout(scale_grid)

        self.fit_btn = QPushButton("По размеру стола", self)
        self.fit_btn.setIcon(load_icon("fit", size=14))
        self.fit_btn.setToolTip("Увеличить или уменьшить с сохранением пропорций так, чтобы занять всю область печати")
        self.fit_btn.setStyleSheet("QPushButton { padding: 4px 6px; }")
        self.fit_btn.clicked.connect(self.apply_fit_to_bed)
        body.addWidget(self.fit_btn)

        # --- Mirror X/Y/Z ---
        mirror_row = QHBoxLayout()
        mirror_row.setContentsMargins(0, 2, 0, 0)
        mirror_row.setSpacing(4)
        m_lbl = QLabel("Зеркало:", self)
        m_lbl.setProperty("muted", True)
        mirror_row.addWidget(m_lbl, 0)
        self.mirror_btns: list[QPushButton] = []
        for idx, ax in enumerate(("X", "Y", "Z")):
            btn = QPushButton(ax, self)
            btn.setCheckable(True)
            btn.setFixedHeight(24)
            btn.clicked.connect(lambda _=False, i=idx: self.apply_mirror(i))
            mirror_row.addWidget(btn, 1)
            self.mirror_btns.append(btn)
        body.addLayout(mirror_row)

        # --- Quick Actions: Drop to Bed / Center / Reset ---
        quick_row = QHBoxLayout()
        quick_row.setContentsMargins(0, 2, 0, 0)
        quick_row.setSpacing(4)

        self.drop_btn = QPushButton("На стол", self)
        self.drop_btn.setIcon(load_icon("drop_bed", size=14))
        self.drop_btn.setToolTip("Поставить выбранные модели на стол (Z = 0)")
        self.drop_btn.clicked.connect(self.apply_drop_to_bed)

        self.center_btn = QPushButton("Центр", self)
        self.center_btn.setIcon(load_icon("center", size=14))
        self.center_btn.setToolTip("Отцентрировать на столе (X=0, Y=0)")
        self.center_btn.clicked.connect(self.apply_center)

        self.reset_btn = QPushButton("Сброс", self)
        self.reset_btn.setIcon(load_icon("reset", size=14))
        self.reset_btn.setToolTip("Сбросить трансформацию")
        self.reset_btn.clicked.connect(self.apply_reset)

        for btn in (self.drop_btn, self.center_btn, self.reset_btn):
            btn.setStyleSheet("QPushButton { padding: 5px 6px; }")  # иначе ряд шире узкой панели
        quick_row.addWidget(self.drop_btn, 1)
        quick_row.addWidget(self.center_btn, 1)
        quick_row.addWidget(self.reset_btn, 1)
        body.addLayout(quick_row)

        root.addWidget(self._section)

        if project is not None:
            self.set_project(project, undo_stack)
        else:
            self._set_controls_enabled(False)

    @staticmethod
    def _sub_header(text: str) -> QLabel:
        lbl = QLabel(text)
        lbl.setProperty("muted", True)
        lbl.setProperty("dense", True)
        return lbl

    def set_project(
        self,
        project: Project | None,
        undo_stack: CommandStack | None = None,
    ) -> None:
        if self._project is not None:
            self._disconnect_project(self._project)
        self._project = project
        if undo_stack is not None:
            self._undo_stack = undo_stack
        if self._project is not None:
            self._connect_project(self._project)
        self.refresh()

    def _connect_project(self, project: Project) -> None:
        sig = project.signals
        sig.selection_changed.connect(self._on_refresh)
        sig.transform_changed.connect(self._on_refresh)
        sig.plate_changed.connect(self._on_refresh)
        sig.scene_changed.connect(self._on_refresh)

    def _disconnect_project(self, project: Project) -> None:
        sig = project.signals
        for s in (sig.selection_changed, sig.transform_changed, sig.plate_changed, sig.scene_changed):
            try:
                s.disconnect(self._on_refresh)
            except (RuntimeError, TypeError):
                pass

    def _on_refresh(self, *_args: object) -> None:
        self.refresh()

    def _target_nodes(self) -> list[ModelNode]:
        if self._project is None:
            return []
        plate = self._project.active_plate()
        return [n for n in plate.selected_nodes() if not n.locked]

    def _set_controls_enabled(self, enabled: bool) -> None:
        for sb in (*self.pos_spins, *self.rot_spins, *self.scale_spins, *self.size_spins):
            sb.setEnabled(enabled)
        for btn in (*self.mirror_btns, *self.turn_btns.values(), self.fit_btn, self.drop_btn, self.center_btn, self.reset_btn):
            btn.setEnabled(enabled)

    def _sync_aspect_icon(self) -> None:
        if self._aspect_locked:
            self.lock_aspect_btn.setIcon(load_icon("lock", TOKENS["accent.primary"], size=14))
        else:
            self.lock_aspect_btn.setIcon(load_icon("unlock", TOKENS["text.muted"], size=14))

    def _on_aspect_toggled(self, checked: bool) -> None:
        self._aspect_locked = bool(checked)
        self._sync_aspect_icon()

    def refresh(self) -> None:
        targets = self._target_nodes()
        if not targets:
            self._set_controls_enabled(False)
            self._section.set_badge("")
            return

        self._set_controls_enabled(True)
        self._section.set_badge(f"{len(targets)} шт." if len(targets) > 1 else "")

        primary = targets[0]
        tf = primary.transform
        ext = primary.extents_xyz()

        self._syncing = True
        try:
            pos_z = tf.pos_xyz[2] + tf.lift_mm
            self.pos_spins[0].setValue(tf.pos_xyz[0])
            self.pos_spins[1].setValue(tf.pos_xyz[1])
            self.pos_spins[2].setValue(pos_z)

            for i in range(3):
                self.rot_spins[i].setValue(tf.rot_deg_xyz[i])
                self.scale_spins[i].setValue(tf.scale_pct_xyz[i])
                self.size_spins[i].setValue(max(0.05, ext[i]))
                self.mirror_btns[i].setChecked(bool(tf.mirror_xyz[i]))
        finally:
            self._syncing = False

    def _commit_transforms(
        self,
        before: dict[str, Transform],
        after: dict[str, Transform],
        label: str,
        allow_merge: bool = False,
    ) -> None:
        if self._project is None or not after:
            return
        plate_id = self._project.active_plate_id
        cmd = TransformCommand(
            self._project,
            plate_id,
            before=before,
            after=after,
            label=label,
        )
        if self._undo_stack is not None:
            self._undo_stack.push(cmd, execute=True, allow_merge=allow_merge)
        else:
            cmd.execute()
        self.transform_applied.emit(list(after.keys()))

    def _on_pos_changed(self, axis: int, value: float) -> None:
        if self._syncing:
            return
        targets = self._target_nodes()
        if not targets:
            return
        before: dict[str, Transform] = {}
        after: dict[str, Transform] = {}
        for node in targets:
            before[node.node_id] = copy.deepcopy(node.transform)
            tf = copy.deepcopy(node.transform)
            px, py, pz = tf.pos_xyz
            if axis == 0:
                tf.pos_xyz = (float(value), py, pz)
            elif axis == 1:
                tf.pos_xyz = (px, float(value), pz)
            else:
                tf.lift_mm = 0.0
                tf.pos_xyz = (px, py, float(value))
            after[node.node_id] = tf
        self._commit_transforms(before, after, f"Move {'XYZ'[axis]}", allow_merge=True)

    def _on_rot_changed(self, axis: int, value: float) -> None:
        if self._syncing:
            return
        targets = self._target_nodes()
        if not targets:
            return
        before: dict[str, Transform] = {}
        after: dict[str, Transform] = {}
        for node in targets:
            before[node.node_id] = copy.deepcopy(node.transform)
            tf = copy.deepcopy(node.transform)
            r = list(tf.rot_deg_xyz)
            r[axis] = float(value)
            tf.rot_deg_xyz = (r[0], r[1], r[2])
            after[node.node_id] = tf
        self._commit_transforms(before, after, f"Rotate {'XYZ'[axis]}", allow_merge=True)

    def rotate_by(self, axis: int, degrees: float) -> None:
        """Повернуть каждую выбранную модель вокруг оси стола `axis`; место на столе не меняется."""
        targets = self._target_nodes()
        if not targets:
            return
        turn = [0.0, 0.0, 0.0]
        turn[axis] = float(degrees)
        before: dict[str, Transform] = {}
        after: dict[str, Transform] = {}
        for node in targets:
            before[node.node_id] = copy.deepcopy(node.transform)
            tf = copy.deepcopy(node.transform)
            tf.rot_deg_xyz = matrix_to_euler_deg(euler_matrix(*turn) @ euler_matrix(*tf.rot_deg_xyz))
            after[node.node_id] = tf
        self._commit_transforms(before, after, f"Поворот {'XYZ'[axis]} {degrees:+.0f}°")

    def _on_scale_pct_changed(self, axis: int, value: float) -> None:
        if self._syncing:
            return
        targets = self._target_nodes()
        if not targets:
            return
        new_pct = max(1.0, float(value))
        before: dict[str, Transform] = {}
        after: dict[str, Transform] = {}
        for node in targets:
            before[node.node_id] = copy.deepcopy(node.transform)
            tf = copy.deepcopy(node.transform)
            old_s = list(tf.scale_pct_xyz)
            if self._aspect_locked and old_s[axis] > 1e-6:
                ratio = new_pct / old_s[axis]
                tf.scale_pct_xyz = (
                    max(1.0, old_s[0] * ratio),
                    max(1.0, old_s[1] * ratio),
                    max(1.0, old_s[2] * ratio),
                )
            else:
                old_s[axis] = new_pct
                tf.scale_pct_xyz = (old_s[0], old_s[1], old_s[2])
            after[node.node_id] = tf
        self._commit_transforms(before, after, "Scale", allow_merge=True)

    def _on_size_mm_changed(self, axis: int, value: float) -> None:
        if self._syncing:
            return
        targets = self._target_nodes()
        if not targets:
            return
        primary = targets[0]
        cur_ext = primary.extents_xyz()[axis]
        if cur_ext <= 1e-6:
            return
        factor = max(0.01, float(value) / cur_ext)
        before: dict[str, Transform] = {}
        after: dict[str, Transform] = {}
        for node in targets:
            before[node.node_id] = copy.deepcopy(node.transform)
            tf = copy.deepcopy(node.transform)
            s = list(tf.scale_pct_xyz)
            if self._aspect_locked:
                tf.scale_pct_xyz = (
                    max(1.0, s[0] * factor),
                    max(1.0, s[1] * factor),
                    max(1.0, s[2] * factor),
                )
            else:
                s[axis] = max(1.0, s[axis] * factor)
                tf.scale_pct_xyz = (s[0], s[1], s[2])
            after[node.node_id] = tf
        self._commit_transforms(before, after, "Resize", allow_merge=True)

    def apply_mirror(self, axis: int | Literal["x", "y", "z"]) -> None:
        idx = {"x": 0, "y": 1, "z": 2}[axis.lower()] if isinstance(axis, str) else int(axis)
        targets = self._target_nodes()
        if not targets:
            return
        before: dict[str, Transform] = {}
        after: dict[str, Transform] = {}
        for node in targets:
            before[node.node_id] = copy.deepcopy(node.transform)
            tf = copy.deepcopy(node.transform)
            m = list(tf.mirror_xyz)
            m[idx] = not m[idx]
            tf.mirror_xyz = (m[0], m[1], m[2])
            after[node.node_id] = tf
        self._commit_transforms(before, after, f"Mirror {'XYZ'[idx]}", allow_merge=False)

    def apply_drop_to_bed(self) -> None:
        targets = self._target_nodes()
        if not targets:
            return
        before: dict[str, Transform] = {}
        after: dict[str, Transform] = {}
        for node in targets:
            before[node.node_id] = copy.deepcopy(node.transform)
            tf = copy.deepcopy(node.transform)
            tf.lift_mm = 0.0
            tf.pos_xyz = (tf.pos_xyz[0], tf.pos_xyz[1], 0.0)
            after[node.node_id] = tf
        self._commit_transforms(before, after, "Drop to Bed", allow_merge=False)

    def apply_center(self) -> None:
        targets = self._target_nodes()
        if not targets:
            return
        import numpy as np

        mins = [n.bbox()[0] for n in targets]
        maxs = [n.bbox()[1] for n in targets]
        glo = np.min(np.vstack(mins), axis=0)
        ghi = np.max(np.vstack(maxs), axis=0)
        dx = -0.5 * float(glo[0] + ghi[0])
        dy = -0.5 * float(glo[1] + ghi[1])

        before: dict[str, Transform] = {}
        after: dict[str, Transform] = {}
        for node in targets:
            before[node.node_id] = copy.deepcopy(node.transform)
            tf = copy.deepcopy(node.transform)
            tf.pos_xyz = (tf.pos_xyz[0] + dx, tf.pos_xyz[1] + dy, tf.pos_xyz[2])
            after[node.node_id] = tf
        self._commit_transforms(before, after, "Center", allow_merge=False)

    def apply_fit_to_bed(self) -> None:
        """Во всю область печати: пропорции и взаимное расположение выбранных моделей сохраняются."""
        targets = self._target_nodes()
        if not targets or self._project is None:
            return
        import numpy as np

        lo, hi = (np.array([n.bbox()[i] for n in targets]) for i in (0, 1))
        glo, ghi = lo.min(axis=0), hi.max(axis=0)
        p = self._project.printer
        size = np.maximum(np.append(ghi[:2] - glo[:2], (hi - lo)[:, 2]), 1e-6)
        # По высоте свободно то, что выше нынешнего низа: под моделью могут стоять опоры
        room = np.append([p.size_x_mm - 2 * FIT_MARGIN_MM, p.size_y_mm - 2 * FIT_MARGIN_MM], p.size_z_mm - lo[:, 2])
        k = float((room / size).min())
        pcts = np.array([n.transform.scale_pct_xyz for n in targets])
        k = min(k, 5000.0 / float(pcts.max()))
        if k <= 0.0 or k * float(pcts.min()) < 1.0:
            return
        middle = 0.5 * (glo + ghi)
        before: dict[str, Transform] = {}
        after: dict[str, Transform] = {}
        for node in targets:
            before[node.node_id] = copy.deepcopy(node.transform)
            tf = copy.deepcopy(node.transform)
            tf.scale_pct_xyz = tuple(float(s) * k for s in tf.scale_pct_xyz)
            x, y, z = tf.pos_xyz
            tf.pos_xyz = ((x - float(middle[0])) * k, (y - float(middle[1])) * k, z)
            after[node.node_id] = tf
        self._commit_transforms(before, after, "По размеру стола")

    def apply_reset(self) -> None:
        targets = self._target_nodes()
        if not targets:
            return
        before: dict[str, Transform] = {}
        after: dict[str, Transform] = {}
        for node in targets:
            before[node.node_id] = copy.deepcopy(node.transform)
            after[node.node_id] = Transform()
        self._commit_transforms(before, after, "Reset Transform", allow_merge=False)


__all__ = ["TransformPanel"]
