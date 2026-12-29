"""Copy & Auto-Arrange interactive tool with multi-plate overflow support."""
from __future__ import annotations

import copy

from PySide6.QtCore import QSize
from PySide6.QtWidgets import (
    QCheckBox,
    QHBoxLayout,
    QLabel,
    QPushButton,
    QSpinBox,
    QVBoxLayout,
    QWidget,
)

from slicer.model.contracts import Transform
from slicer.model.undo import AddNodeCommand, CompositeCommand, TransformCommand
from slicer.ui.common.icons import icon as load_icon
from slicer.ui.common.widgets import CollapsibleSection, KVRow, LabeledRow, SliderSpin
from slicer.ui.tools.prepare._helpers import selected_or_first_node, sync_viewport
from slicer.ui.tools.tool_base import ToolBase, ToolContext


class CopyArrangeTool(ToolBase):
    """Clone models N times and auto-layout across the active plate (with new-plate overflow)."""

    tool_id = "copy_arrange"
    title = "Копировать и расставить"
    category = "prepare"
    follows = ("scene_changed", "transform_changed", "plate_changed", "profile_changed")

    def __init__(self, ctx: ToolContext, parent: QWidget | None = None) -> None:
        super().__init__(ctx, parent)
        self._build_ui()

    def _build_ui(self) -> None:
        root = QVBoxLayout(self)
        root.setContentsMargins(6, 6, 6, 6)
        root.setSpacing(8)

        # --- Copy section ---
        sec_copy = CollapsibleSection("Копирование", expanded=True, parent=self)

        self.copies_spin = QSpinBox(self)
        self.copies_spin.setRange(1, 100)
        self.copies_spin.setValue(1)
        sec_copy.add_widget(LabeledRow("Число копий", self.copies_spin, label_width=115, parent=self))

        self.auto_arrange_after_copy_cb = QCheckBox("Расставить после копирования", self)
        self.auto_arrange_after_copy_cb.setChecked(True)
        sec_copy.add_widget(self.auto_arrange_after_copy_cb)

        self.btn_copy = QPushButton("Создать копии", self)
        self.btn_copy.setIcon(load_icon("copy", size=15))
        self.btn_copy.setIconSize(QSize(15, 15))
        self.btn_copy.clicked.connect(self.copy_selected)
        sec_copy.add_widget(self.btn_copy)

        root.addWidget(sec_copy)

        # --- Auto-layout section ---
        sec_arr = CollapsibleSection("Авто-расстановка на столе", expanded=True, parent=self)

        self.spacing_spin = SliderSpin(
            minimum=0.5,
            maximum=30.0,
            value=4.0,
            step=0.5,
            decimals=1,
            suffix=" мм",
            parent=self,
        )
        sec_arr.add_widget(LabeledRow("Зазор", self.spacing_spin, label_width=85, parent=self))

        self.allow_rot_cb = QCheckBox("Разрешить поворот 90°", self)
        self.allow_rot_cb.setChecked(True)
        sec_arr.add_widget(self.allow_rot_cb)

        self.include_raft_cb = QCheckBox("Учитывать поля рафта", self)
        self.include_raft_cb.setChecked(True)
        sec_arr.add_widget(self.include_raft_cb)

        self.overflow_cb = QCheckBox("Переносить лишние на новый стол", self)
        self.overflow_cb.setChecked(True)
        sec_arr.add_widget(self.overflow_cb)

        btn_row = QHBoxLayout()
        btn_row.setSpacing(6)
        self.btn_arrange = QPushButton("Авто-расстановка", self)
        self.btn_arrange.setProperty("accent", True)
        self.btn_arrange.setIcon(load_icon("arrange", size=15))
        self.btn_arrange.setIconSize(QSize(15, 15))
        self.btn_arrange.clicked.connect(self.arrange_plate)
        btn_row.addWidget(self.btn_arrange, 1)

        self.btn_center = QPushButton("В центр", self)
        self.btn_center.setIcon(load_icon("center", size=14))
        self.btn_center.setIconSize(QSize(14, 14))
        self.btn_center.clicked.connect(self.center_plate)
        btn_row.addWidget(self.btn_center, 0)
        sec_arr.add_layout(btn_row)

        root.addWidget(sec_arr)

        # --- Summary ---
        sec_info = CollapsibleSection("Сводка стола", expanded=True, parent=self)
        self.row_count = KVRow("Моделей на столе", "0", parent=self)
        self.row_fit = KVRow("Помещаются на стол", "—", parent=self)
        sec_info.add_widget(self.row_count)
        sec_info.add_widget(self.row_fit)
        self.hint_label = QLabel("", self)
        self.hint_label.setProperty("muted", True)
        self.hint_label.setWordWrap(True)
        sec_info.add_widget(self.hint_label)
        root.addWidget(sec_info)

        root.addStretch(1)

    def activate(self) -> None:
        super().activate()
        self.refresh_summary()

    def refresh(self) -> None:
        self.hint_label.clear()  # сообщение было о том, как модели стояли до этого
        self.refresh_summary()

    def refresh_summary(self) -> None:
        self._refresh_timer.stop()  # после своих кнопок обновлять ещё раз незачем
        plate = self.ctx.project.active_plate()
        n = len(plate.nodes)
        oob = plate.out_of_bounds_ids(self.ctx.project.printer)
        self.row_count.set_value(str(n))
        if n == 0:
            self.row_fit.set_value("—", tone="muted")
        elif not oob:
            self.row_fit.set_value("Да", tone="ok")
        else:
            self.row_fit.set_value(f"Вне границ: {len(oob)}", tone="warn")

    def copy_selected(self) -> list[str]:
        """Clone selected models `copies_spin.value()` times via undoable command."""
        plate = self.ctx.project.active_plate()
        targets = plate.selected_nodes()
        if not targets:
            first = selected_or_first_node(self.ctx.project)
            if first is None:
                self.ctx.set_status("Нет моделей для копирования", 3000)
                return []
            targets = [first]

        count = int(self.copies_spin.value())
        margin = float(self.spacing_spin.value())
        cmds: list[AddNodeCommand] = []
        created_ids: list[str] = []

        existing_names = {n.name for n in plate.nodes}
        for orig in targets:
            ext_x, _, _ = orig.extents_xyz()
            step_x = max(5.0, ext_x + margin)
            base = orig.name.split(" (копия")[0].split(" (copy")[0]
            seq = 1
            for k in range(1, count + 1):
                while f"{base} (копия {seq})" in existing_names:
                    seq += 1
                new_name = f"{base} (копия {seq})"
                existing_names.add(new_name)
                cloned = orig.clone(new_name=new_name, offset_xy=(step_x * k, 0.0))
                cmds.append(
                    AddNodeCommand(
                        self.ctx.project,
                        plate.plate_id,
                        cloned,
                        select=False,
                        label="Копировать модель",
                    )
                )
                created_ids.append(cloned.node_id)

        if cmds:
            self.ctx.undo_stack.push(CompositeCommand(cmds, label=f"Копировать ({len(cmds)})"))
            plate.select(created_ids, replace=True)
            self.ctx.project.signals.selection_changed.emit(sorted(plate.selected_ids))
            sync_viewport(self.ctx)

        if self.auto_arrange_after_copy_cb.isChecked() and created_ids:
            self.arrange_plate()
        else:
            self.refresh_summary()
            msg = f"Создано копий: {len(created_ids)}"
            self.hint_label.setText(msg)
            self.ctx.set_status(msg, 3000)
        return created_ids

    def arrange_plate(self) -> bool:
        """Auto-arrange visible models across active plate, overflowing extras to new plate(s)."""
        project = self.ctx.project
        plate = project.active_plate()
        printer = project.printer
        margin = float(self.spacing_spin.value())
        allow_rot = bool(self.allow_rot_cb.isChecked())
        include_raft = bool(self.include_raft_cb.isChecked())
        allow_overflow = bool(self.overflow_cb.isChecked())

        targets = [n for n in plate.nodes if n.visible and not n.locked]
        if not targets:
            self.ctx.set_status("Нет доступных моделей для расстановки", 3000)
            return True

        before: dict[str, Transform] = {n.node_id: copy.deepcopy(n.transform) for n in targets}

        all_fit = plate.arrange_plate(
            printer,
            margin_mm=margin,
            allow_rotation=allow_rot,
            include_raft_margin=include_raft,
        )

        overflow_plates_created = 0
        moved_count = 0

        if not all_fit and allow_overflow and len(targets) > 1:
            # Iteratively split out-of-bounds models onto fresh overflow plates
            cur_plate = plate
            max_new_plates = min(20, project.MAX_PLATES - len(project.plates))
            while max_new_plates > 0:
                oob = [
                    nid
                    for nid in cur_plate.out_of_bounds_ids(printer)
                    if (nd := cur_plate.get_node(nid)) is not None and not nd.locked
                ]
                movable = [n for n in cur_plate.nodes if n.visible and not n.locked]
                if not oob or len(movable) <= 1:
                    break
                # Keep at least one model on cur_plate to prevent infinite loops on oversized models
                if len(oob) >= len(movable):
                    oob = oob[1:]
                if not oob:
                    break

                new_plate = project.add_plate(activate=False)
                overflow_plates_created += 1
                max_new_plates -= 1
                for nid in oob:
                    project.move_node_to_plate(nid, new_plate.plate_id, source_plate_id=cur_plate.plate_id)
                    moved_count += 1

                cur_plate.arrange_plate(
                    printer,
                    margin_mm=margin,
                    allow_rotation=allow_rot,
                    include_raft_margin=include_raft,
                )
                fits_new = new_plate.arrange_plate(
                    printer,
                    margin_mm=margin,
                    allow_rotation=allow_rot,
                    include_raft_margin=include_raft,
                )
                cur_plate = new_plate
                if fits_new:
                    break

            all_fit = plate.all_fit_on_bed(printer)

        # Record undoable transform command for nodes still on the original plate
        remaining_before: dict[str, Transform] = {}
        remaining_after: dict[str, Transform] = {}
        for nid, old_tf in before.items():
            node = plate.get_node(nid)
            if node is not None:
                remaining_before[nid] = old_tf
                remaining_after[nid] = copy.deepcopy(node.transform)

        if remaining_before:
            self.ctx.undo_stack.push(
                TransformCommand(
                    project,
                    plate.plate_id,
                    remaining_before,
                    remaining_after,
                    label="Авто-расстановка",
                ),
                execute=False,
            )
            project.mark_dirty(True)
            project.signals.transform_changed.emit(list(remaining_after.keys()))
            project.signals.estimate_changed.emit(project.estimate_plate(plate.plate_id))

        sync_viewport(self.ctx)
        self.refresh_summary()

        if moved_count > 0:
            msg = f"Расставлено. Перенесено на новых столов ({overflow_plates_created}): {moved_count} мод."
        elif all_fit:
            msg = f"Все модели ({len(targets)}) успешно расставлены на столе"
        else:
            msg = "Часть моделей не помещается в габариты стола"
        self.hint_label.setText(msg)
        self.ctx.set_status(msg, 4000)
        return all_fit

    def center_plate(self) -> None:
        plate = self.ctx.project.active_plate()
        targets = plate.selected_nodes() or [n for n in plate.nodes if n.visible and not n.locked]
        if not targets:
            return
        before = {n.node_id: copy.deepcopy(n.transform) for n in targets}
        changed = plate.center([n.node_id for n in targets])
        if not changed:
            return
        after = {nid: copy.deepcopy(plate.get_node(nid).transform) for nid in changed if plate.get_node(nid) is not None}
        self.ctx.undo_stack.push(
            TransformCommand(self.ctx.project, plate.plate_id, before, after, label="Центрировать"),
            execute=False,
        )
        self.ctx.project.signals.transform_changed.emit(changed)
        sync_viewport(self.ctx)
        self.refresh()

    def apply(self) -> None:
        self.arrange_plate()
