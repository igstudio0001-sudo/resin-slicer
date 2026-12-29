"""Slice Summary, Profile Picker & Pinned Cyan CTA panel (`SlicePanel`).

Displays:
- Printer profile picker + Manage button
- Resin profile picker + Settings button
- Quick Layer Height & Exposure summary strip
- Live `EstimateInfo` HUD (`Слоёв | Высота | Объём мл | Масса г | Цена | Время`)
- Async ProgressBar + Cancel button
- Pinned cyan primary CTA: `НАРЕЗАТЬ (SLICE)`, switching to `ЭКСПОРТ` + `ОТПРАВИТЬ ПО LAN (SDCP)` once sliced.
"""
from __future__ import annotations

from PySide6.QtCore import QSize, Qt, Signal
from PySide6.QtWidgets import (
    QComboBox,
    QFrame,
    QHBoxLayout,
    QLabel,
    QProgressBar,
    QPushButton,
    QToolButton,
    QVBoxLayout,
    QWidget,
)

from slicer.engine.slice_state import slice_is_fresh
from slicer.model.contracts import EstimateInfo
from slicer.model.profiles import ProfileStore
from slicer.model.scene import Project
from slicer.ui.common.icons import icon as load_icon
from slicer.ui.common.theme import TOKENS, mono_font, ui_font
from slicer.ui.common.widgets import CollapsibleSection, KVRow


def format_duration_ru(seconds: float) -> str:
    """Format seconds as human-readable Russian print duration (`2ч 14м` or `4м 20с`)."""
    sec = max(0, int(round(float(seconds))))
    hours = sec // 3600
    minutes = (sec % 3600) // 60
    rem_s = sec % 60
    if hours > 0:
        return f"{hours}ч {minutes:02d}м"
    if minutes > 0:
        return f"{minutes}м {rem_s:02d}с"
    return f"{rem_s}с"


class SlicePanel(QWidget):
    """Profile pickers, live Estimate HUD, progress bar, and pinned cyan SLICE / EXPORT CTA."""

    slice_requested = Signal()
    cancel_requested = Signal()
    export_requested = Signal()
    sdcp_requested = Signal()
    manage_printers_requested = Signal()
    open_settings_requested = Signal()

    def __init__(
        self,
        project: Project | None = None,
        profile_store: ProfileStore | None = None,
        parent: QWidget | None = None,
    ) -> None:
        super().__init__(parent)
        self._project: Project | None = None
        self._store: ProfileStore = profile_store if profile_store is not None else ProfileStore()
        self._syncing: bool = False
        self._is_sliced: bool = False
        self._last_issues: tuple[int, int, int] = (0, 0, 0)  # опасные острова, все острова, присоски
        self._is_busy: bool = False

        root = QVBoxLayout(self)
        root.setContentsMargins(6, 4, 6, 6)
        root.setSpacing(6)

        # --- Profiles & Quick Summary Card ---
        self.profile_section = CollapsibleSection("Принтер и смола", expanded=True, parent=self)
        pf = self.profile_section.content_layout()
        pf.setSpacing(5)

        # Printer picker row
        pr_row = QHBoxLayout()
        pr_row.setContentsMargins(0, 0, 0, 0)
        pr_row.setSpacing(4)
        self.printer_combo = QComboBox(self)
        self.printer_combo.currentIndexChanged.connect(self._on_printer_selected)
        self.manage_printers_btn = QToolButton(self)
        self.manage_printers_btn.setIcon(load_icon("settings", size=15))
        self.manage_printers_btn.setFixedSize(26, 26)
        self.manage_printers_btn.setToolTip("Менеджер принтеров...")
        self.manage_printers_btn.clicked.connect(self.manage_printers_requested.emit)
        pr_row.addWidget(self.printer_combo, 1)
        pr_row.addWidget(self.manage_printers_btn, 0)
        pf.addLayout(pr_row)

        # Resin picker row
        rs_row = QHBoxLayout()
        rs_row.setContentsMargins(0, 0, 0, 0)
        rs_row.setSpacing(4)
        self.resin_combo = QComboBox(self)
        self.resin_combo.currentIndexChanged.connect(self._on_resin_selected)
        self.settings_btn = QToolButton(self)
        self.settings_btn.setIcon(load_icon("support_profiles", size=15))
        self.settings_btn.setFixedSize(26, 26)
        self.settings_btn.setToolTip("Настройки печати и смолы...")
        self.settings_btn.clicked.connect(self.open_settings_requested.emit)
        rs_row.addWidget(self.resin_combo, 1)
        rs_row.addWidget(self.settings_btn, 0)
        pf.addLayout(rs_row)

        # Quick layer height & exposure strip
        self.summary_label = QLabel("Слой: 0.05 мм · Экспоз.: 2.40 с · Дно: 5×28.0 с", self)
        self.summary_label.setFont(mono_font(8.0))
        self.summary_label.setStyleSheet(
            f"background-color: {TOKENS['bg.input']}; color: {TOKENS['text.muted']};"
            f" border: 1px solid {TOKENS['border.subtle']}; border-radius: {TOKENS['radius.sm']};"
            f" padding: 4px 6px;"
        )
        self.summary_label.setWordWrap(True)
        pf.addWidget(self.summary_label)

        root.addWidget(self.profile_section)

        # --- Live EstimateInfo HUD ---
        self._est_card = QFrame(self)
        self._est_card.setProperty("surface", "card")
        est_layout = QVBoxLayout(self._est_card)
        est_layout.setContentsMargins(8, 6, 8, 6)
        est_layout.setSpacing(2)

        est_title = QLabel("Оценка печати", self._est_card)
        est_title.setFont(ui_font(8.5, bold=True))
        est_title.setProperty("muted", True)
        est_layout.addWidget(est_title)

        self.kv_layers = KVRow("Слоёв", "0", parent=self._est_card)
        self.kv_height = KVRow("Высота", "0.00 мм", parent=self._est_card)
        self.kv_volume = KVRow("Объём", "0.00 мл", parent=self._est_card)
        self.kv_weight = KVRow("Масса", "0.0 г", parent=self._est_card)
        self.kv_cost = KVRow("Цена", "$0.00", parent=self._est_card)
        self.kv_time = KVRow("Время", "0с", tone="accent", parent=self._est_card)
        self.kv_issues = KVRow("Острова / Присоски", "0 / 0", tone="muted", parent=self._est_card)

        for row in (
            self.kv_layers,
            self.kv_height,
            self.kv_volume,
            self.kv_weight,
            self.kv_cost,
            self.kv_time,
            self.kv_issues,
        ):
            est_layout.addWidget(row)

        root.addWidget(self._est_card)

        # --- Progress Bar + Cancel (shown when busy) ---
        self._progress_box = QWidget(self)
        prog_layout = QVBoxLayout(self._progress_box)
        prog_layout.setContentsMargins(0, 0, 0, 0)
        prog_layout.setSpacing(4)

        self.progress_label = QLabel("", self._progress_box)
        self.progress_label.setProperty("dense", True)
        self.progress_label.setProperty("muted", True)

        prog_row = QHBoxLayout()
        prog_row.setContentsMargins(0, 0, 0, 0)
        prog_row.setSpacing(4)
        self.progress_bar = QProgressBar(self._progress_box)
        self.progress_bar.setRange(0, 100)
        self.progress_bar.setValue(0)
        self.cancel_btn = QPushButton("Отмена", self._progress_box)
        self.cancel_btn.setProperty("danger", True)
        self.cancel_btn.setFixedWidth(72)
        self.cancel_btn.clicked.connect(self.cancel_requested.emit)
        prog_row.addWidget(self.progress_bar, 1)
        prog_row.addWidget(self.cancel_btn, 0)

        prog_layout.addWidget(self.progress_label)
        prog_layout.addLayout(prog_row)
        self._progress_box.setVisible(False)
        root.addWidget(self._progress_box)

        # --- Pinned Primary CTA Footer ---
        self.slice_cta_btn = QPushButton("НАРЕЗАТЬ (SLICE)", self)
        self.slice_cta_btn.setProperty("accent", True)
        self.slice_cta_btn.setFixedHeight(38)
        self.slice_cta_btn.setIcon(load_icon("slice", TOKENS["text.on_accent"], size=18))
        self.slice_cta_btn.setIconSize(QSize(18, 18))
        self.slice_cta_btn.setCursor(Qt.CursorShape.PointingHandCursor)
        self.slice_cta_btn.clicked.connect(self.slice_requested.emit)
        root.addWidget(self.slice_cta_btn)

        # Post-slice Export + SDCP actions
        self._post_slice_box = QWidget(self)
        ps_layout = QVBoxLayout(self._post_slice_box)
        ps_layout.setContentsMargins(0, 0, 0, 0)
        ps_layout.setSpacing(5)

        self.export_cta_btn = QPushButton("ЭКСПОРТ", self._post_slice_box)
        self.export_cta_btn.setProperty("accent", True)
        self.export_cta_btn.setFixedHeight(36)
        self.export_cta_btn.setIcon(load_icon("export", TOKENS["text.on_accent"], size=17))
        self.export_cta_btn.setCursor(Qt.CursorShape.PointingHandCursor)
        self.export_cta_btn.clicked.connect(self.export_requested.emit)

        self.sdcp_cta_btn = QPushButton("ОТПРАВИТЬ ПО LAN (SDCP)", self._post_slice_box)
        self.sdcp_cta_btn.setProperty("secondary", True)
        self.sdcp_cta_btn.setFixedHeight(32)
        self.sdcp_cta_btn.setIcon(load_icon("lan_send", "#FFFFFF", size=16))
        self.sdcp_cta_btn.setCursor(Qt.CursorShape.PointingHandCursor)
        self.sdcp_cta_btn.clicked.connect(self.sdcp_requested.emit)

        self.reslice_btn = QPushButton("Нарезать заново", self._post_slice_box)
        self.reslice_btn.setFixedHeight(26)
        self.reslice_btn.setIcon(load_icon("slice", size=14))
        self.reslice_btn.clicked.connect(self.slice_requested.emit)

        ps_layout.addWidget(self.export_cta_btn)
        ps_layout.addWidget(self.sdcp_cta_btn)
        ps_layout.addWidget(self.reslice_btn)
        self._post_slice_box.setVisible(False)
        root.addWidget(self._post_slice_box)

        if project is not None:
            self.set_project(project, profile_store)
        else:
            self.refresh_profiles()

    def set_project(
        self,
        project: Project | None,
        profile_store: ProfileStore | None = None,
    ) -> None:
        if self._project is not None:
            self._disconnect_project(self._project)
        self._project = project
        if profile_store is not None:
            self._store = profile_store
        if self._project is not None:
            self._connect_project(self._project)
        self.refresh_profiles()
        self.refresh_summary()
        if self._project is not None:
            self.update_estimate(self._project.estimate_plate())
            self.sync_slice_state()

    def set_compact(self, compact: bool) -> None:
        """Краткая оценка (объём и время) — чтобы отдать место открытому инструменту."""
        for row in (self.kv_layers, self.kv_height, self.kv_weight, self.kv_cost, self.kv_issues):
            row.setVisible(not compact)

    def _connect_project(self, project: Project) -> None:
        sig = project.signals
        sig.profile_changed.connect(self._on_profile_changed)
        sig.estimate_changed.connect(self.update_estimate)
        sig.plate_changed.connect(self._on_plate_or_slice_changed)
        sig.slice_changed.connect(self._on_plate_or_slice_changed)

    def _disconnect_project(self, project: Project) -> None:
        sig = project.signals
        for s, slot in (
            (sig.profile_changed, self._on_profile_changed),
            (sig.estimate_changed, self.update_estimate),
            (sig.plate_changed, self._on_plate_or_slice_changed),
            (sig.slice_changed, self._on_plate_or_slice_changed),
        ):
            try:
                s.disconnect(slot)
            except (RuntimeError, TypeError):
                pass

    def _on_profile_changed(self, _kind: str) -> None:
        self.refresh_profiles()
        self.refresh_summary()

    def _on_plate_or_slice_changed(self, _plate_id: str) -> None:
        if self._project is None:
            return
        self.sync_slice_state()
        self.update_estimate(self._project.estimate_plate())

    def refresh_profiles(self) -> None:
        """Reload Printer and Resin combo boxes from `ProfileStore`."""
        self._syncing = True
        try:
            self.printer_combo.clear()
            printers = self._store.list_printers()
            cur_pid = self._project.printer.id if self._project is not None else ""
            cur_pname = self._project.printer.name if self._project is not None else ""
            sel_p_idx = -1
            for idx, p in enumerate(printers):
                self.printer_combo.addItem(f"{p.name} ({p.res_x}×{p.res_y})", p.id)
                if p.id == cur_pid or (sel_p_idx < 0 and p.name == cur_pname):
                    sel_p_idx = idx
            if sel_p_idx < 0 and self._project is not None:
                p = self._project.printer
                self.printer_combo.addItem(f"{p.name} ({p.res_x}×{p.res_y})", p.id)
                sel_p_idx = self.printer_combo.count() - 1
            if sel_p_idx >= 0:
                self.printer_combo.setCurrentIndex(sel_p_idx)

            self.resin_combo.clear()
            resins = self._store.list_resins()
            cur_rid = self._project.resin.id if self._project is not None else ""
            cur_rname = self._project.resin.name if self._project is not None else ""
            sel_r_idx = -1
            for idx, r in enumerate(resins):
                self.resin_combo.addItem(f"{r.name} ({r.density_g_ml:.2f} г/мл)", r.id)
                if r.id == cur_rid or (sel_r_idx < 0 and r.name == cur_rname):
                    sel_r_idx = idx
            if sel_r_idx < 0 and self._project is not None:
                r = self._project.resin
                self.resin_combo.addItem(f"{r.name} ({r.density_g_ml:.2f} г/мл)", r.id)
                sel_r_idx = self.resin_combo.count() - 1
            if sel_r_idx >= 0:
                self.resin_combo.setCurrentIndex(sel_r_idx)
        finally:
            self._syncing = False

    def refresh_summary(self) -> None:
        if self._project is None:
            return
        opened = self._project.get_slice_stack()
        if opened is not None and opened.loaded_from and slice_is_fresh(self._project):
            self.summary_label.setText(opened.file_summary)
            self.summary_label.setToolTip(opened.loaded_from)
            return
        self.summary_label.setToolTip("")
        s = self._project.settings
        p = self._project.printer
        px_x, px_y = p.pixel_um
        z_tag = " · Z-диапазоны" if (s.multi_param_enabled and s.height_ranges) else ""
        aa_tag = f" · AA×{s.aa_level}" if s.aa_enabled else ""
        self.summary_label.setText(
            f"Слой: {s.layer_height_mm:.3f} мм · Экспоз.: {s.exposure_s:.2f} с\n"
            f"Дно: {s.bottom_layer_count}×{s.bottom_exposure_s:.1f} с · {px_x:.1f}×{px_y:.1f} мкм{aa_tag}{z_tag}"
        )

    def update_estimate(self, info: EstimateInfo | object) -> None:
        if not isinstance(info, EstimateInfo):
            return
        self.kv_layers.set_value(f"{info.layer_count:,}")
        self.kv_height.set_value(f"{info.height_mm:.2f} мм")
        self.kv_volume.set_value(f"{info.total_volume_ml:.2f} мл")
        self.kv_weight.set_value(f"{info.weight_g:.1f} г")
        curr = "$" if info.currency == "USD" else f"{info.currency} "
        self.kv_cost.set_value(f"{curr}{info.cost:.2f}")
        self.kv_time.set_value(format_duration_ru(info.print_time_s), tone="accent")
        self._last_issues = (info.island_danger, info.island_count, info.suction_count)
        self._show_issues()

    def _show_issues(self) -> None:
        danger, islands, cups = self._last_issues
        if not self._is_sliced:  # без свежей нарезки «0 / 0» выглядело бы как «всё проверено»
            self.kv_issues.set_value("после нарезки", tone="muted")
            self.kv_issues.setToolTip("")
            return
        issue_tone = "danger" if danger > 0 else ("warn" if cups > 0 else "ok")
        opened = self._project.get_slice_stack() if self._project is not None else None
        from_file = opened is not None and bool(opened.loaded_from)
        self.kv_issues.set_value(f"{danger} / {'—' if from_file else cups}", tone=issue_tone)
        self.kv_issues.setToolTip(
            f"Опасных островов: {danger} — без опоры они не напечатаются.\n"
            f"Ещё мелких: {islands - danger} — срастаются с деталью сами, опора не нужна."
            + ("\nПрисоски в открытом файле не проверялись." if from_file else "")
        )

    def sync_slice_state(self) -> None:
        """Экспорт доступен, только пока нарезка сделана по нынешней сцене."""
        if self._project is None:
            return
        fresh = slice_is_fresh(self._project)
        stale = not fresh and self._project.get_slice_stack() is not None
        self.slice_cta_btn.setText("НАРЕЗАТЬ ЗАНОВО" if stale else "НАРЕЗАТЬ (SLICE)")
        self.slice_cta_btn.setToolTip("После нарезки сцена изменилась" if stale else "")
        self.set_sliced(fresh)
        self.refresh_summary()

    def set_sliced(self, is_sliced: bool) -> None:
        self._is_sliced = bool(is_sliced)
        self._show_issues()
        self._sync_cta_visibility()

    def set_busy(self, busy: bool, fraction: float = 0.0, message: str = "") -> None:
        self._is_busy = bool(busy)
        self._progress_box.setVisible(self._is_busy)
        if self._is_busy:
            pct = max(0, min(100, int(round(float(fraction) * 100.0))))
            self.progress_bar.setValue(pct)
            self.progress_label.setText(message or "Выполняется...")
        else:
            self.progress_bar.setValue(0)
            self.progress_label.setText("")
        self.slice_cta_btn.setEnabled(not self._is_busy)
        self.export_cta_btn.setEnabled(not self._is_busy)
        self.sdcp_cta_btn.setEnabled(not self._is_busy)
        self.reslice_btn.setEnabled(not self._is_busy)
        self._sync_cta_visibility()

    def _sync_cta_visibility(self) -> None:
        show_post = self._is_sliced and not self._is_busy
        self.slice_cta_btn.setVisible(not show_post)
        self._post_slice_box.setVisible(show_post)

    def _on_printer_selected(self, index: int) -> None:
        if self._syncing or self._project is None or index < 0:
            return
        pid = self.printer_combo.itemData(index)
        if not pid:
            return
        prof = self._store.get_printer(str(pid))
        if prof is not None:
            self._project.set_printer(prof)

    def _on_resin_selected(self, index: int) -> None:
        if self._syncing or self._project is None or index < 0:
            return
        rid = self.resin_combo.itemData(index)
        if not rid:
            return
        resin = self._store.get_resin(str(rid))
        if resin is not None:
            self._project.set_resin(resin)


__all__ = ["SlicePanel", "format_duration_ru"]
