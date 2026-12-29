"""Async Suction Cup / Resin Trap Analysis tool with Z-clip jump & 3D purple markers."""
from __future__ import annotations

import numpy as np
from PySide6.QtCore import QSize, Qt
from PySide6.QtWidgets import (
    QHBoxLayout,
    QLabel,
    QListWidget,
    QListWidgetItem,
    QProgressBar,
    QPushButton,
    QVBoxLayout,
    QWidget,
)

from slicer.engine.contracts import JobHandle, JobLane, hole_specs
from slicer.model.contracts import SuctionCupHit
from slicer.ui.common.icons import icon as load_icon
from slicer.ui.common.widgets import CollapsibleSection, KVRow, LabeledRow, SliderSpin
from slicer.ui.tools.tool_base import ToolBase, ToolContext

_PURPLE_RGBA = (0.66, 0.33, 0.97, 1.0)
_PURPLE_FOCUS_RGBA = (0.82, 0.45, 1.0, 1.0)


class SuctionTool(ToolBase):
    """Detects resin traps / suction cups asynchronously via `JobManager` and highlights in 3D."""

    tool_id = "suction"
    title = "Присоски и полости"
    category = "analysis"

    def __init__(self, ctx: ToolContext, parent: QWidget | None = None) -> None:
        super().__init__(ctx, parent)
        self._active_job: JobHandle | None = None
        self.hits: list[SuctionCupHit] = []
        self._build_ui()

    def _build_ui(self) -> None:
        root = QVBoxLayout(self)
        root.setContentsMargins(6, 6, 6, 6)
        root.setSpacing(8)

        sec_cfg = CollapsibleSection("Поиск присосок", expanded=True, parent=self)

        self.voxel_spin = SliderSpin(0.25, 1.50, 0.50, step=0.05, decimals=2, suffix=" мм", parent=self)
        sec_cfg.add_widget(LabeledRow("Шаг вокселя", self.voxel_spin, label_width=95, parent=self))

        btn_row = QHBoxLayout()
        btn_row.setSpacing(6)
        self.btn_scan = QPushButton("Найти присоски", self)
        self.btn_scan.setProperty("accent", True)
        self.btn_scan.setIcon(load_icon("suction", size=15))
        self.btn_scan.setIconSize(QSize(15, 15))
        self.btn_scan.clicked.connect(self.start_scan)
        btn_row.addWidget(self.btn_scan, 1)

        self.btn_cancel_job = QPushButton("Стоп", self)
        self.btn_cancel_job.setVisible(False)
        self.btn_cancel_job.clicked.connect(self._cancel_job)
        btn_row.addWidget(self.btn_cancel_job, 0)
        sec_cfg.add_layout(btn_row)

        self.progress_bar = QProgressBar(self)
        self.progress_bar.setRange(0, 100)
        self.progress_bar.setVisible(False)
        sec_cfg.add_widget(self.progress_bar)
        root.addWidget(sec_cfg)

        sec_res = CollapsibleSection("Найденные ловушки смолы", expanded=True, parent=self)
        self.row_count = KVRow("Найдено присосок", "0", parent=self)
        self.row_vol = KVRow("Суммарный объём", "0.00 мл", parent=self)
        sec_res.add_widget(self.row_count)
        sec_res.add_widget(self.row_vol)

        self.hits_list = QListWidget(self)
        self.hits_list.setMinimumHeight(140)
        self.hits_list.itemClicked.connect(self._on_hit_clicked)
        self.hits_list.currentRowChanged.connect(self._on_hit_row_changed)
        sec_res.add_widget(self.hits_list)

        self.btn_clear_clip = QPushButton("Сбросить Z-срез", self)
        self.btn_clear_clip.clicked.connect(self.clear_clip)
        sec_res.add_widget(self.btn_clear_clip)

        self.info_label = QLabel("Кликните по строке списка для перехода к Z-срезу и подсветки.", self)
        self.info_label.setProperty("muted", True)
        self.info_label.setWordWrap(True)
        sec_res.add_widget(self.info_label)

        root.addWidget(sec_res)
        root.addStretch(1)

    def deactivate(self) -> None:
        self._cancel_job()
        vp = self.ctx.viewport
        if vp is not None:
            vp.set_markers("suction_cups", [])
            vp.set_markers("suction_focus", [])
            vp.set_clip_z(None)
        super().deactivate()

    def _cancel_job(self) -> None:
        if self._active_job is not None:
            self._active_job.cancel()
            self._active_job = None
        self._set_busy(False)

    def _set_busy(self, busy: bool) -> None:
        self.btn_scan.setEnabled(not busy)
        self.btn_cancel_job.setVisible(busy)
        self.progress_bar.setVisible(busy)
        if not busy:
            self.progress_bar.setValue(0)

    def clear_clip(self) -> None:
        vp = self.ctx.viewport
        if vp is not None:
            vp.set_clip_z(None)
            vp.set_markers("suction_focus", [])

    def start_scan(self) -> JobHandle | None:
        """Asynchronously scan visible models for suction cups on `JobLane.COMPUTE`."""
        self._cancel_job()
        plate = self.ctx.project.active_plate()
        visible = [n for n in plate.nodes if n.visible]
        if not visible:
            self.ctx.set_status("Нет моделей на столе для анализа присосок", 3000)
            return None

        # Snapshot geometry & holes for worker thread
        tasks = []
        for node in visible:
            placed = node.placed_mesh()
            verts = np.asarray(placed.vertices, dtype=np.float64).copy()
            faces = np.asarray(placed.faces, dtype=np.int64).copy()
            holes = hole_specs(node)
            tasks.append((node.name, verts, faces, holes))

        layer_h = float(self.ctx.project.settings.layer_height_mm)
        voxel_mm = float(self.voxel_spin.value())
        engine = self.ctx.engine

        def _worker(progress_cb, cancel_flag):
            all_hits: list[SuctionCupHit] = []
            n_models = len(tasks)
            for i, (_name, verts, faces, holes) in enumerate(tasks):
                if cancel_flag is not None and cancel_flag.is_set():
                    return []
                sub_hits = engine.detect_suction_cups(
                    verts,
                    faces,
                    holes=holes,
                    layer_h=layer_h,
                    voxel_mm=voxel_mm,
                    progress_cb=lambda f, m, idx=i: progress_cb((idx + f) / max(1, n_models), m),
                    cancel_flag=cancel_flag,
                )
                all_hits.extend(sub_hits)
            all_hits.sort(key=lambda h: (-h.max_area_mm2, h.z_start_mm))
            return all_hits

        def _on_done(hits: list[SuctionCupHit]):
            self._active_job = None
            self._set_busy(False)
            self._populate_hits(hits or [])

        def _on_err(exc: Exception):
            self._active_job = None
            self._set_busy(False)
            msg = f"Ошибка анализа присосок: {exc}"
            self.info_label.setText(msg)
            self.ctx.set_status(msg, 5000)

        self._set_busy(True)
        self.info_label.setText("Выполняется поиск замкнутых полостей и присосок…")
        self._active_job = self.ctx.job_manager.submit(
            JobLane.COMPUTE,
            _worker,
            label="Анализ присосок",
            on_progress=lambda f, m: self.progress_bar.setValue(int(round(f * 100))),
            on_finished=_on_done,
            on_error=_on_err,
            on_cancelled=lambda: self._set_busy(False),
        )
        return self._active_job

    def _populate_hits(self, hits: list[SuctionCupHit]) -> None:
        self.hits = list(hits)
        self.hits_list.clear()

        sev_ru = {"high": "Высокий", "medium": "Средний", "low": "Низкий"}
        total_vol = sum(h.volume_ml for h in self.hits)
        self.row_count.set_value(str(len(self.hits)), tone="ok" if not self.hits else "danger")
        self.row_vol.set_value(f"{total_vol:.2f} мл")

        pts: list[tuple[float, float, float]] = []
        for idx, hit in enumerate(self.hits):
            pts.append(hit.centroid_xyz_mm)
            sev = sev_ru.get(str(hit.severity), str(hit.severity))
            label = (
                f"[{sev}] Z {hit.z_start_mm:.1f}–{hit.z_end_mm:.1f} мм · "
                f"пик {hit.max_area_mm2:.1f} мм² · {hit.volume_ml:.2f} мл"
            )
            item = QListWidgetItem(label)
            item.setData(Qt.ItemDataRole.UserRole, idx)
            self.hits_list.addItem(item)

        vp = self.ctx.viewport
        if vp is not None:
            vp.set_markers("suction_cups", pts, color_rgba=_PURPLE_RGBA, size_px=10.0)

        if self.hits:
            msg = f"Найдено присосок: {len(self.hits)}. Рекомендуется добавить дренажные отверстия."
        else:
            msg = "Присоски и замкнутые полости не обнаружены."
        self.info_label.setText(msg)
        self.ctx.set_status(msg, 4000)

    def focus_hit(self, index: int) -> None:
        if not (0 <= index < len(self.hits)):
            return
        hit = self.hits[index]
        vp = self.ctx.viewport
        if vp is not None:
            vp.set_clip_z(hit.z_start_mm)
            vp.set_markers("suction_focus", [hit.centroid_xyz_mm], color_rgba=_PURPLE_FOCUS_RGBA, size_px=14.0)
        self.ctx.set_status(
            f"Присоска #{index + 1}: Z={hit.z_start_mm:.2f}..{hit.z_end_mm:.2f} мм, пик {hit.max_area_mm2:.1f} мм²",
            4000,
        )

    def _on_hit_clicked(self, item: QListWidgetItem) -> None:
        idx = item.data(Qt.ItemDataRole.UserRole)
        if idx is not None:
            self.focus_hit(int(idx))

    def _on_hit_row_changed(self, row: int) -> None:
        if row >= 0:
            self.focus_hit(row)
