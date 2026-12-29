"""Dialog Suite (`slicer/ui/shell/dialogs.py`).

Contains:
- `SettingsDialog`: 6-tab settings modal (`Принтер`, `Смола`, `Печать`, `Движение (TSMC & Паузы)`,
  `Оптика и компенсации`, `Диапазоны Z (Multi-Parameter Pro)`).
- `PrinterManagerDialog`: Browse/add/clone/edit/delete/import/export built-in & Custom R&D
  printers (resolution, build size, auto-calc pixel pitch, mirror/invert, PWM, TSMC, format,
  SDCP IP, custom G-code hooks).
- `ExportDialog`: Format picker from `ExporterRegistry` with capability badges, path picker,
  and async export with progress + cancellation.
- `SDCPDialog`: LAN SDCP v3.0.0 discovery, manual IP, chunked upload with progress + cancel,
  and Start/Pause/Resume/Stop remote controls.
- `RDCalibratorDialog`: All 7 full-resolution LCD optical test patterns + R_E_R_F
  multi-exposure calibration plate generator, previewer & exporter.
"""
from __future__ import annotations

import copy
from pathlib import Path
from typing import Any

import numpy as np
from PySide6.QtCore import Qt, Signal
from PySide6.QtGui import QImage, QPixmap
from PySide6.QtWidgets import (
    QAbstractItemView,
    QCheckBox,
    QComboBox,
    QDialog,
    QDialogButtonBox,
    QDoubleSpinBox,
    QFileDialog,
    QFormLayout,
    QGridLayout,
    QGroupBox,
    QHBoxLayout,
    QHeaderView,
    QLabel,
    QLineEdit,
    QListWidget,
    QListWidgetItem,
    QMessageBox,
    QPlainTextEdit,
    QProgressBar,
    QPushButton,
    QScrollArea,
    QSpinBox,
    QSplitter,
    QTableWidget,
    QTableWidgetItem,
    QTabWidget,
    QVBoxLayout,
    QWidget,
)

from slicer.engine.contracts import JobHandle, JobLane
from slicer.engine.jobs import JobManager
from slicer.exporters.contracts import ExportRequest
from slicer.exporters.rd_calibrator import (
    LCDPattern,
    RERFPlateResult,
    SUPPORTED_PATTERNS,
    generate_lcd_test_pattern,
    generate_rerf_plate,
)
from slicer.exporters.registry import ExporterRegistry, default_registry
from slicer.exporters.sdcp import SDCPClient, SDCPPrinter
from slicer.model.contracts import (
    HeightRange,
    PrinterProfile,
    PrintSettings,
)
from slicer.model.profiles import (
    ProfileStore,
    layer_motion_params,
)
from slicer.model.scene import Project
from slicer.model.slice_data import SliceStack, encode_layer_image
from slicer.ui.common.icons import icon as load_icon
from slicer.ui.common.theme import TOKENS, mono_font, ui_font


def _dspin(
    lo: float,
    hi: float,
    val: float,
    step: float = 0.1,
    decimals: int = 2,
    suffix: str = "",
    parent: QWidget | None = None,
) -> QDoubleSpinBox:
    sb = QDoubleSpinBox(parent)
    sb.setRange(lo, hi)
    sb.setSingleStep(step)
    sb.setDecimals(decimals)
    if suffix:
        sb.setSuffix(suffix)
    sb.setValue(val)
    return sb


def _ispin(
    lo: int,
    hi: int,
    val: int,
    step: int = 1,
    suffix: str = "",
    parent: QWidget | None = None,
) -> QSpinBox:
    sb = QSpinBox(parent)
    sb.setRange(lo, hi)
    sb.setSingleStep(step)
    if suffix:
        sb.setSuffix(suffix)
    sb.setValue(val)
    return sb


def _make_badge(text: str, active: bool) -> QLabel:
    lbl = QLabel(text)
    lbl.setFont(mono_font(8.0, bold=True))
    bg = TOKENS["accent.primary"] if active else TOKENS["bg.input"]
    fg = TOKENS["text.on_accent"] if active else TOKENS["text.disabled"]
    border = TOKENS["accent.primary"] if active else TOKENS["border.subtle"]
    lbl.setStyleSheet(
        f"background-color: {bg}; color: {fg}; border: 1px solid {border};"
        f" border-radius: 4px; padding: 2px 7px;"
    )
    return lbl


def _u8_to_qpixmap(img_u8: np.ndarray, max_w: int = 440, max_h: int = 280) -> QPixmap:
    arr = np.ascontiguousarray(img_u8, dtype=np.uint8)
    h, w = arr.shape[:2]
    qimg = QImage(arr.data, w, h, w, QImage.Format.Format_Grayscale8).copy()
    return QPixmap.fromImage(qimg).scaled(
        max_w,
        max_h,
        Qt.AspectRatioMode.KeepAspectRatio,
        Qt.TransformationMode.SmoothTransformation,
    )


# ---------------------------------------------------------------------------
# 1. SettingsDialog (6 tabs)
# ---------------------------------------------------------------------------


class _HeightRangeDialog(QDialog):
    """Small modal to add or edit a single Multi-Parameter Z `HeightRange`."""

    def __init__(
        self,
        hr: HeightRange | None = None,
        base_settings: PrintSettings | None = None,
        parent: QWidget | None = None,
    ) -> None:
        super().__init__(parent)
        self.setWindowTitle("Диапазон Z (Multi-Parameter)")
        self.setMinimumWidth(340)
        base = base_settings or PrintSettings()
        ov = hr.overrides if hr is not None else {}

        layout = QVBoxLayout(self)
        form = QFormLayout()

        self.z_min = _dspin(0.0, 500.0, hr.z_min_mm if hr else 0.0, 0.5, 2, " мм", self)
        self.z_max = _dspin(0.05, 500.0, hr.z_max_mm if hr else 5.0, 0.5, 2, " мм", self)
        self.lh_spin = _dspin(
            0.005, 0.3, float(ov.get("layer_height_mm", base.layer_height_mm)), 0.01, 3, " мм", self
        )
        self.exp_spin = _dspin(
            0.1, 120.0, float(ov.get("exposure_s", base.exposure_s)), 0.1, 2, " с", self
        )
        self.pwm_spin = _ispin(1, 255, int(ov.get("normal_pwm", base.normal_pwm)), 5, "", self)
        self.rest_spin = _dspin(
            0.0, 60.0, float(ov.get("rest_after_retract_s", base.rest_after_retract_s)), 0.1, 2, " с", self
        )

        form.addRow("Z от (мм):", self.z_min)
        form.addRow("Z до (мм):", self.z_max)
        form.addRow("Высота слоя:", self.lh_spin)
        form.addRow("Экспозиция:", self.exp_spin)
        form.addRow("UV PWM (1–255):", self.pwm_spin)
        form.addRow("Пауза после возврата:", self.rest_spin)
        layout.addLayout(form)

        btns = QDialogButtonBox(
            QDialogButtonBox.StandardButton.Ok | QDialogButtonBox.StandardButton.Cancel,
            self,
        )
        btns.accepted.connect(self.accept)
        btns.rejected.connect(self.reject)
        layout.addWidget(btns)

    def build_range(self) -> HeightRange:
        z0 = float(self.z_min.value())
        z1 = max(z0 + 0.01, float(self.z_max.value()))
        return HeightRange(
            z_min_mm=round(z0, 4),
            z_max_mm=round(z1, 4),
            overrides={
                "layer_height_mm": round(float(self.lh_spin.value()), 4),
                "exposure_s": round(float(self.exp_spin.value()), 3),
                "normal_pwm": int(self.pwm_spin.value()),
                "rest_after_retract_s": round(float(self.rest_spin.value()), 3),
            },
        )


class SettingsDialog(QDialog):
    """6-tab Print/Machine/Resin/TSMC/Optics/Z-Ranges Settings Dialog."""

    def __init__(
        self,
        project: Project,
        profile_store: ProfileStore,
        initial_tab: int = 0,
        parent: QWidget | None = None,
    ) -> None:
        super().__init__(parent)
        self.setWindowTitle("Настройки печати")
        self.resize(740, 560)
        self._project = project
        self._store = profile_store

        self._printer = copy.deepcopy(project.printer)
        self._resin = copy.deepcopy(project.resin)
        self._settings = copy.deepcopy(project.settings)

        root = QVBoxLayout(self)
        root.setContentsMargins(10, 10, 10, 10)
        root.setSpacing(8)

        self.tabs = QTabWidget(self)
        self._build_machine_tab()
        self._build_resin_tab()
        self._build_print_tab()
        self._build_motion_tab()
        self._build_optics_tab()
        self._build_zranges_tab()
        root.addWidget(self.tabs, 1)

        if 0 <= initial_tab < self.tabs.count():
            self.tabs.setCurrentIndex(initial_tab)

        # Footer buttons
        footer = QHBoxLayout()
        self.save_preset_btn = QPushButton("Сохранить в профили", self)
        self.save_preset_btn.setIcon(load_icon("save", size=14))
        self.save_preset_btn.clicked.connect(self._save_profiles_to_store)

        self.buttons = QDialogButtonBox(
            QDialogButtonBox.StandardButton.Ok | QDialogButtonBox.StandardButton.Cancel,
            self,
        )
        ok_btn = self.buttons.button(QDialogButtonBox.StandardButton.Ok)
        if ok_btn is not None:
            ok_btn.setText("Применить")
            ok_btn.setProperty("accent", True)
        cancel_btn = self.buttons.button(QDialogButtonBox.StandardButton.Cancel)
        if cancel_btn is not None:
            cancel_btn.setText("Отмена")
        self.buttons.accepted.connect(self._on_accept)
        self.buttons.rejected.connect(self.reject)

        footer.addWidget(self.save_preset_btn)
        footer.addStretch(1)
        footer.addWidget(self.buttons)
        root.addLayout(footer)

    # --- Tab 1: Принтер (Machine) ---
    def _build_machine_tab(self) -> None:
        w = QWidget(self)
        form = QFormLayout(w)
        form.setSpacing(8)

        self.m_name = QLineEdit(self._printer.name, w)
        res_row = QHBoxLayout()
        self.m_res_x = _ispin(128, 32768, self._printer.res_x, 64, " px", w)
        self.m_res_y = _ispin(128, 32768, self._printer.res_y, 64, " px", w)
        res_row.addWidget(self.m_res_x)
        res_row.addWidget(QLabel("×"))
        res_row.addWidget(self.m_res_y)

        size_row = QHBoxLayout()
        self.m_size_x = _dspin(10.0, 1000.0, self._printer.size_x_mm, 1.0, 2, " мм", w)
        self.m_size_y = _dspin(10.0, 1000.0, self._printer.size_y_mm, 1.0, 2, " мм", w)
        self.m_size_z = _dspin(10.0, 1000.0, self._printer.size_z_mm, 5.0, 1, " мм", w)
        size_row.addWidget(self.m_size_x)
        size_row.addWidget(self.m_size_y)
        size_row.addWidget(self.m_size_z)

        self.m_pitch_lbl = QLabel("", w)
        self.m_pitch_lbl.setFont(mono_font(9.0, bold=True))
        self.m_pitch_lbl.setStyleSheet(f"color: {TOKENS['accent.hover']};")

        for sb in (self.m_res_x, self.m_res_y, self.m_size_x, self.m_size_y):
            sb.valueChanged.connect(self._update_machine_pitch)
        self._update_machine_pitch()

        self.m_mirror_x = QCheckBox("Отразить X (Mirror X)", w)
        self.m_mirror_x.setChecked(self._printer.mirror_x)
        self.m_mirror_y = QCheckBox("Отразить Y (Mirror Y)", w)
        self.m_mirror_y.setChecked(self._printer.mirror_y)
        self.m_invert = QCheckBox("Инвертировать маску (Invert LCD)", w)
        self.m_invert.setChecked(self._printer.invert_mask)

        self.m_pwm_max = _ispin(1, 255, self._printer.uv_pwm_max, 5, "", w)
        self.m_tsmc = QCheckBox("Поддержка TSMC (двухступенчатый подъём/опускание)", w)
        self.m_tsmc.setChecked(self._printer.supports_tsmc)
        self.m_per_layer = QCheckBox("Поддержка послойных параметров (Per-layer)", w)
        self.m_per_layer.setChecked(self._printer.supports_per_layer_params)

        self.m_format = QComboBox(w)
        for fmt in ("goo", "sl1s", "sl1", "pwmb", "png_zip", "png_stack"):
            self.m_format.addItem(fmt, fmt)
        idx = self.m_format.findData(self._printer.export_format)
        if idx >= 0:
            self.m_format.setCurrentIndex(idx)

        form.addRow("Профиль принтера:", self.m_name)
        form.addRow("Разрешение LCD (X × Y):", res_row)
        form.addRow("Область печати (X / Y / Z):", size_row)
        form.addRow("Размер пикселя (авто):", self.m_pitch_lbl)
        form.addRow("Формат экспорта:", self.m_format)
        form.addRow("Макс. UV PWM:", self.m_pwm_max)
        form.addRow("", self.m_mirror_x)
        form.addRow("", self.m_mirror_y)
        form.addRow("", self.m_invert)
        form.addRow("", self.m_tsmc)
        form.addRow("", self.m_per_layer)

        self.tabs.addTab(w, "Принтер (Machine)")

    def _update_machine_pitch(self) -> None:
        px = (self.m_size_x.value() / max(1, self.m_res_x.value())) * 1000.0
        py = (self.m_size_y.value() / max(1, self.m_res_y.value())) * 1000.0
        self.m_pitch_lbl.setText(f"{px:.2f} × {py:.2f} мкм")

    # --- Tab 2: Смола (Resin) ---
    def _build_resin_tab(self) -> None:
        w = QWidget(self)
        form = QFormLayout(w)
        form.setSpacing(8)

        self.r_preset = QComboBox(w)
        for r in self._store.list_resins():
            self.r_preset.addItem(f"{r.name} ({r.brand})", r.id)
        r_idx = self.r_preset.findData(self._resin.id)
        if r_idx >= 0:
            self.r_preset.setCurrentIndex(r_idx)
        self.r_preset.currentIndexChanged.connect(self._on_resin_preset_picked)

        self.r_name = QLineEdit(self._resin.name, w)
        self.r_brand = QLineEdit(self._resin.brand, w)
        self.r_density = _dspin(0.5, 3.0, self._resin.density_g_ml, 0.02, 3, " г/мл", w)
        self.r_cost = _dspin(0.0, 5000.0, self._resin.cost_per_liter, 1.0, 2, "", w)
        self.r_currency = QComboBox(w)
        for c in ("USD", "EUR", "RUB", "CNY"):
            self.r_currency.addItem(c, c)
        c_idx = self.r_currency.findData(self._resin.currency)
        if c_idx >= 0:
            self.r_currency.setCurrentIndex(c_idx)
        self.r_rec_lh = _dspin(0.01, 0.2, self._resin.recommended_layer_mm, 0.01, 3, " мм", w)
        self.r_notes = QPlainTextEdit(self._resin.notes, w)
        self.r_notes.setMaximumHeight(90)

        form.addRow("Загрузить пресет:", self.r_preset)
        form.addRow("Название смолы:", self.r_name)
        form.addRow("Производитель:", self.r_brand)
        form.addRow("Плотность:", self.r_density)
        form.addRow("Цена за 1 л:", self.r_cost)
        form.addRow("Валюта:", self.r_currency)
        form.addRow("Реком. высота слоя:", self.r_rec_lh)
        form.addRow("Заметки:", self.r_notes)

        self.tabs.addTab(w, "Смола (Resin)")

    def _on_resin_preset_picked(self, index: int) -> None:
        rid = self.r_preset.itemData(index)
        if not rid:
            return
        r = self._store.get_resin(str(rid))
        if r is None:
            return
        self._resin = r
        self.r_name.setText(r.name)
        self.r_brand.setText(r.brand)
        self.r_density.setValue(r.density_g_ml)
        self.r_cost.setValue(r.cost_per_liter)
        c_idx = self.r_currency.findData(r.currency)
        if c_idx >= 0:
            self.r_currency.setCurrentIndex(c_idx)
        self.r_rec_lh.setValue(r.recommended_layer_mm)
        self.r_notes.setPlainText(r.notes)

    # --- Tab 3: Печать (Print) ---
    def _build_print_tab(self) -> None:
        w = QWidget(self)
        form = QFormLayout(w)
        form.setSpacing(8)

        self.p_preset = QComboBox(w)
        for ps in self._store.list_print_settings():
            self.p_preset.addItem(ps.name, ps.id)
        p_idx = self.p_preset.findData(self._settings.id)
        if p_idx >= 0:
            self.p_preset.setCurrentIndex(p_idx)
        self.p_preset.currentIndexChanged.connect(self._on_print_preset_picked)

        self.p_name = QLineEdit(self._settings.name, w)
        self.p_layer_h = _dspin(0.005, 0.30, self._settings.layer_height_mm, 0.005, 3, " мм", w)
        self.p_bot_count = _ispin(0, 50, self._settings.bottom_layer_count, 1, " сл.", w)
        self.p_bot_exp = _dspin(0.5, 180.0, self._settings.bottom_exposure_s, 0.5, 2, " с", w)
        self.p_bot_pwm = _ispin(1, 255, self._settings.bottom_pwm, 5, "", w)
        self.p_trans_count = _ispin(0, 50, self._settings.transition_layer_count, 1, " сл.", w)
        self.p_trans_type = QComboBox(w)
        self.p_trans_type.addItem("Линейный (Linear)", "linear")
        self.p_trans_type.addItem("Кубический (Cubic)", "cubic")
        self.p_trans_type.setCurrentIndex(1 if self._settings.transition_type == "cubic" else 0)
        self.p_norm_exp = _dspin(0.1, 120.0, self._settings.exposure_s, 0.1, 2, " с", w)
        self.p_norm_pwm = _ispin(1, 255, self._settings.normal_pwm, 5, "", w)

        form.addRow("Пресет печати:", self.p_preset)
        form.addRow("Имя профиля:", self.p_name)
        form.addRow("Высота слоя:", self.p_layer_h)
        form.addRow("Нижних слоёв:", self.p_bot_count)
        form.addRow("Экспозиция дна:", self.p_bot_exp)
        form.addRow("UV PWM дна (1–255):", self.p_bot_pwm)
        form.addRow("Переходных слоёв:", self.p_trans_count)
        form.addRow("Тип перехода:", self.p_trans_type)
        form.addRow("Обычная экспозиция:", self.p_norm_exp)
        form.addRow("UV PWM обычный (1–255):", self.p_norm_pwm)

        self.tabs.addTab(w, "Печать (Print)")

    def _on_print_preset_picked(self, index: int) -> None:
        pid = self.p_preset.itemData(index)
        if not pid:
            return
        ps = self._store.get_print_settings(str(pid))
        if ps is None:
            return
        self._settings = ps
        self.p_name.setText(ps.name)
        self.p_layer_h.setValue(ps.layer_height_mm)
        self.p_bot_count.setValue(ps.bottom_layer_count)
        self.p_bot_exp.setValue(ps.bottom_exposure_s)
        self.p_bot_pwm.setValue(ps.bottom_pwm)
        self.p_trans_count.setValue(ps.transition_layer_count)
        self.p_trans_type.setCurrentIndex(1 if ps.transition_type == "cubic" else 0)
        self.p_norm_exp.setValue(ps.exposure_s)
        self.p_norm_pwm.setValue(ps.normal_pwm)

    # --- Tab 4: Движение (TSMC & Паузы) ---
    def _build_motion_tab(self) -> None:
        scroll = QScrollArea(self)
        scroll.setWidgetResizable(True)
        w = QWidget()
        layout = QVBoxLayout(w)
        layout.setSpacing(8)

        # Wait / Rest group
        wait_grp = QGroupBox("Режим пауз (Rest Time / Light-Off Delay)", w)
        wf = QFormLayout(wait_grp)
        self.t_wait_mode = QComboBox(wait_grp)
        self.t_wait_mode.addItem("Rest Time (раздельные паузы)", "rest_time")
        self.t_wait_mode.addItem("Light-Off Delay (общее время выкл. УФ)", "light_off_delay")
        self.t_wait_mode.setCurrentIndex(1 if self._settings.wait_mode == "light_off_delay" else 0)

        self.t_rest_before = _dspin(0.0, 60.0, self._settings.rest_before_lift_s, 0.1, 2, " с", wait_grp)
        self.t_rest_after_lift = _dspin(0.0, 60.0, self._settings.rest_after_lift_s, 0.1, 2, " с", wait_grp)
        self.t_rest_after_ret = _dspin(0.0, 60.0, self._settings.rest_after_retract_s, 0.1, 2, " с", wait_grp)
        self.t_lod_bot = _dspin(0.0, 120.0, self._settings.bottom_light_off_delay_s, 0.5, 2, " с", wait_grp)
        self.t_lod_norm = _dspin(0.0, 120.0, self._settings.light_off_delay_s, 0.5, 2, " с", wait_grp)

        wf.addRow("Режим ожидания:", self.t_wait_mode)
        wf.addRow("Пауза перед подъёмом:", self.t_rest_before)
        wf.addRow("Пауза после подъёма:", self.t_rest_after_lift)
        wf.addRow("Пауза после опускания:", self.t_rest_after_ret)
        wf.addRow("Light-Off Delay (дно):", self.t_lod_bot)
        wf.addRow("Light-Off Delay (обычн.):", self.t_lod_norm)
        layout.addWidget(wait_grp)

        # TSMC Two-Stage Motion Control grid
        tsmc_grp = QGroupBox("TSMC — Двухступенчатое управление осью Z (Stage 1 + Stage 2)", w)
        tg = QGridLayout(tsmc_grp)
        tg.addWidget(QLabel("Параметр"), 0, 0)
        tg.addWidget(QLabel("Этап 1 (медл.)"), 0, 1)
        tg.addWidget(QLabel("Этап 2 (быстр.)"), 0, 2)

        def _add_pair(row: int, title: str, pair: tuple[float, float], hi: float, suffix: str) -> tuple[QDoubleSpinBox, QDoubleSpinBox]:
            tg.addWidget(QLabel(title), row, 0)
            s1 = _dspin(0.0, hi, pair[0], 1.0 if hi > 50 else 0.5, 1, suffix, tsmc_grp)
            s2 = _dspin(0.0, hi, pair[1], 1.0 if hi > 50 else 0.5, 1, suffix, tsmc_grp)
            tg.addWidget(s1, row, 1)
            tg.addWidget(s2, row, 2)
            return s1, s2

        self.tsmc_bl_d = _add_pair(1, "Подъём дна (дист.):", self._settings.bottom_lift_dist_mm, 50.0, " мм")
        self.tsmc_bl_v = _add_pair(2, "Подъём дна (скор.):", self._settings.bottom_lift_speed_mm_m, 1200.0, " мм/м")
        self.tsmc_br_d = _add_pair(3, "Возврат дна (дист.):", self._settings.bottom_retract_dist_mm, 50.0, " мм")
        self.tsmc_br_v = _add_pair(4, "Возврат дна (скор.):", self._settings.bottom_retract_speed_mm_m, 1200.0, " мм/м")
        self.tsmc_nl_d = _add_pair(5, "Подъём обычн. (дист.):", self._settings.lift_dist_mm, 50.0, " мм")
        self.tsmc_nl_v = _add_pair(6, "Подъём обычн. (скор.):", self._settings.lift_speed_mm_m, 1200.0, " мм/м")
        self.tsmc_nr_d = _add_pair(7, "Возврат обычн. (дист.):", self._settings.retract_dist_mm, 50.0, " мм")
        self.tsmc_nr_v = _add_pair(8, "Возврат обычн. (скор.):", self._settings.retract_speed_mm_m, 1200.0, " мм/м")

        layout.addWidget(tsmc_grp)

        # Live cycle time readout
        self.t_cycle_lbl = QLabel("", w)
        self.t_cycle_lbl.setFont(mono_font(8.5, bold=True))
        self.t_cycle_lbl.setStyleSheet(f"color: {TOKENS['accent.hover']};")
        layout.addWidget(self.t_cycle_lbl)
        self._update_cycle_readout()
        layout.addStretch(1)

        scroll.setWidget(w)
        self.tabs.addTab(scroll, "Движение (TSMC & Паузы)")

    def _update_cycle_readout(self) -> None:
        mp = layer_motion_params(self._settings, layer_index=10, supports_tsmc=self._printer.supports_tsmc)
        self.t_cycle_lbl.setText(
            f"Расчётный цикл обычного слоя: {mp['total_layer_time_s']:.2f} с "
            f"(экспоз. {mp['exposure_s']:.2f} с + движение {mp['motion_time_s']:.2f} с + пауза {mp['wait_time_s']:.2f} с)"
        )

    # --- Tab 5: Оптика и компенсации ---
    def _build_optics_tab(self) -> None:
        w = QWidget(self)
        form = QFormLayout(w)
        form.setSpacing(8)

        self.o_aa_en = QCheckBox("Включить сглаживание (Anti-Aliasing)", w)
        self.o_aa_en.setChecked(self._settings.aa_enabled)
        self.o_aa_level = QComboBox(w)
        for lv in (1, 2, 4, 8, 16):
            self.o_aa_level.addItem(f"AA ×{lv}", lv)
        aa_idx = self.o_aa_level.findData(self._settings.aa_level)
        if aa_idx >= 0:
            self.o_aa_level.setCurrentIndex(aa_idx)

        self.o_grey = _ispin(0, 255, self._settings.grey_level, 5, "", w)
        self.o_blur_en = QCheckBox("Размытие краёв (Image Blur)", w)
        self.o_blur_en.setChecked(self._settings.image_blur_enabled)
        self.o_blur_px = _ispin(1, 8, self._settings.image_blur_px, 1, " px", w)

        self.o_tol_a = _dspin(-2.0, 2.0, self._settings.xy_tolerance_a_mm, 0.02, 3, " мм", w)
        self.o_tol_b = _dspin(-2.0, 2.0, self._settings.xy_tolerance_b_mm, 0.02, 3, " мм", w)
        self.o_btol_a = _dspin(-2.0, 2.0, self._settings.bottom_tolerance_a_mm, 0.02, 3, " мм", w)
        self.o_btol_b = _dspin(-2.0, 2.0, self._settings.bottom_tolerance_b_mm, 0.02, 3, " мм", w)

        sh_row = QHBoxLayout()
        sx, sy, sz = self._settings.shrinkage_pct
        self.o_sh_x = _dspin(80.0, 120.0, sx, 0.1, 2, "%", w)
        self.o_sh_y = _dspin(80.0, 120.0, sy, 0.1, 2, "%", w)
        self.o_sh_z = _dspin(80.0, 120.0, sz, 0.1, 2, "%", w)
        sh_row.addWidget(QLabel("X:"))
        sh_row.addWidget(self.o_sh_x)
        sh_row.addWidget(QLabel("Y:"))
        sh_row.addWidget(self.o_sh_y)
        sh_row.addWidget(QLabel("Z:"))
        sh_row.addWidget(self.o_sh_z)

        form.addRow("", self.o_aa_en)
        form.addRow("Уровень AA:", self.o_aa_level)
        form.addRow("Уровень серого (Grey Level):", self.o_grey)
        form.addRow("", self.o_blur_en)
        form.addRow("Радиус Image Blur:", self.o_blur_px)
        form.addRow("Компенсация XY (a, внешн.):", self.o_tol_a)
        form.addRow("Компенсация XY (b, внутр.):", self.o_tol_b)
        form.addRow("Компенсация дна (a, слоновья нога):", self.o_btol_a)
        form.addRow("Компенсация дна (b, внутр.):", self.o_btol_b)
        form.addRow("Компенсация усадки (Shrinkage):", sh_row)

        self.tabs.addTab(w, "Оптика и компенсации")

    # --- Tab 6: Диапазоны Z (Multi-Parameter Pro) ---
    def _build_zranges_tab(self) -> None:
        w = QWidget(self)
        layout = QVBoxLayout(w)
        layout.setSpacing(6)

        self.z_multi_en = QCheckBox("Включить мультипараметрическую нарезку по диапазонам Z (Pro)", w)
        self.z_multi_en.setChecked(self._settings.multi_param_enabled)
        layout.addWidget(self.z_multi_en)

        self.z_table = QTableWidget(0, 6, w)
        self.z_table.setHorizontalHeaderLabels(
            ["Z от (мм)", "Z до (мм)", "Слой (мм)", "Экспозиция (с)", "PWM", "Пауза (с)"]
        )
        self.z_table.horizontalHeader().setSectionResizeMode(QHeaderView.ResizeMode.Stretch)
        self.z_table.setSelectionBehavior(QAbstractItemView.SelectionBehavior.SelectRows)
        self.z_table.setEditTriggers(QAbstractItemView.EditTrigger.NoEditTriggers)
        layout.addWidget(self.z_table, 1)

        btn_row = QHBoxLayout()
        self.z_add_btn = QPushButton("+ Добавить диапазон", w)
        self.z_add_btn.clicked.connect(self._add_z_range)
        self.z_edit_btn = QPushButton("Изменить", w)
        self.z_edit_btn.clicked.connect(self._edit_z_range)
        self.z_del_btn = QPushButton("Удалить", w)
        self.z_del_btn.setProperty("danger", True)
        self.z_del_btn.clicked.connect(self._remove_z_range)
        btn_row.addWidget(self.z_add_btn)
        btn_row.addWidget(self.z_edit_btn)
        btn_row.addWidget(self.z_del_btn)
        btn_row.addStretch(1)
        layout.addLayout(btn_row)

        self._refresh_z_table()
        self.tabs.addTab(w, "Диапазоны Z (Pro)")

    def _refresh_z_table(self) -> None:
        self.z_table.setRowCount(0)
        for hr in self._settings.height_ranges:
            row = self.z_table.rowCount()
            self.z_table.insertRow(row)
            ov = hr.overrides
            vals = [
                f"{hr.z_min_mm:.2f}",
                f"{hr.z_max_mm:.2f}",
                f"{float(ov.get('layer_height_mm', self._settings.layer_height_mm)):.3f}",
                f"{float(ov.get('exposure_s', self._settings.exposure_s)):.2f}",
                f"{int(ov.get('normal_pwm', self._settings.normal_pwm))}",
                f"{float(ov.get('rest_after_retract_s', self._settings.rest_after_retract_s)):.2f}",
            ]
            for c, txt in enumerate(vals):
                item = QTableWidgetItem(txt)
                item.setTextAlignment(Qt.AlignmentFlag.AlignCenter)
                self.z_table.setItem(row, c, item)

    def _add_z_range(self) -> None:
        dlg = _HeightRangeDialog(None, self._settings, self)
        if dlg.exec() == QDialog.DialogCode.Accepted:
            self._settings.height_ranges.append(dlg.build_range())
            self.z_multi_en.setChecked(True)
            self._refresh_z_table()

    def _edit_z_range(self) -> None:
        row = self.z_table.currentRow()
        if not (0 <= row < len(self._settings.height_ranges)):
            return
        dlg = _HeightRangeDialog(self._settings.height_ranges[row], self._settings, self)
        if dlg.exec() == QDialog.DialogCode.Accepted:
            self._settings.height_ranges[row] = dlg.build_range()
            self._refresh_z_table()

    def _remove_z_range(self) -> None:
        row = self.z_table.currentRow()
        if 0 <= row < len(self._settings.height_ranges):
            self._settings.height_ranges.pop(row)
            self._refresh_z_table()

    def _collect_from_ui(self) -> None:
        # Printer
        self._printer.name = self.m_name.text().strip() or self._printer.name
        self._printer.res_xy = (int(self.m_res_x.value()), int(self.m_res_y.value()))
        self._printer.size_xyz = (
            float(self.m_size_x.value()),
            float(self.m_size_y.value()),
            float(self.m_size_z.value()),
        )
        self._printer.pixel_pitch_xy = (
            round((self._printer.size_x_mm / self._printer.res_x) * 1000.0, 3),
            round((self._printer.size_y_mm / self._printer.res_y) * 1000.0, 3),
        )
        self._printer.mirror_x = self.m_mirror_x.isChecked()
        self._printer.mirror_y = self.m_mirror_y.isChecked()
        self._printer.invert_mask = self.m_invert.isChecked()
        self._printer.uv_pwm_max = int(self.m_pwm_max.value())
        self._printer.supports_tsmc = self.m_tsmc.isChecked()
        self._printer.supports_per_layer_params = self.m_per_layer.isChecked()
        self._printer.export_format = str(self.m_format.currentData() or "goo")

        # Resin
        self._resin.name = self.r_name.text().strip() or self._resin.name
        self._resin.brand = self.r_brand.text().strip()
        self._resin.density_g_ml = float(self.r_density.value())
        self._resin.cost_per_liter = float(self.r_cost.value())
        self._resin.currency = str(self.r_currency.currentData() or "USD")
        self._resin.recommended_layer_mm = float(self.r_rec_lh.value())
        self._resin.notes = self.r_notes.toPlainText().strip()

        # Print
        self._settings.name = self.p_name.text().strip() or self._settings.name
        self._settings.layer_height_mm = float(self.p_layer_h.value())
        self._settings.bottom_layer_count = int(self.p_bot_count.value())
        self._settings.bottom_exposure_s = float(self.p_bot_exp.value())
        self._settings.bottom_pwm = int(self.p_bot_pwm.value())
        self._settings.transition_layer_count = int(self.p_trans_count.value())
        self._settings.transition_type = "cubic" if self.p_trans_type.currentData() == "cubic" else "linear"
        self._settings.exposure_s = float(self.p_norm_exp.value())
        self._settings.normal_pwm = int(self.p_norm_pwm.value())

        # Motion
        self._settings.wait_mode = (
            "light_off_delay" if self.t_wait_mode.currentData() == "light_off_delay" else "rest_time"
        )
        self._settings.rest_before_lift_s = float(self.t_rest_before.value())
        self._settings.rest_after_lift_s = float(self.t_rest_after_lift.value())
        self._settings.rest_after_retract_s = float(self.t_rest_after_ret.value())
        self._settings.bottom_light_off_delay_s = float(self.t_lod_bot.value())
        self._settings.light_off_delay_s = float(self.t_lod_norm.value())

        self._settings.bottom_lift_dist_mm = (float(self.tsmc_bl_d[0].value()), float(self.tsmc_bl_d[1].value()))
        self._settings.bottom_lift_speed_mm_m = (float(self.tsmc_bl_v[0].value()), float(self.tsmc_bl_v[1].value()))
        self._settings.bottom_retract_dist_mm = (float(self.tsmc_br_d[0].value()), float(self.tsmc_br_d[1].value()))
        self._settings.bottom_retract_speed_mm_m = (float(self.tsmc_br_v[0].value()), float(self.tsmc_br_v[1].value()))
        self._settings.lift_dist_mm = (float(self.tsmc_nl_d[0].value()), float(self.tsmc_nl_d[1].value()))
        self._settings.lift_speed_mm_m = (float(self.tsmc_nl_v[0].value()), float(self.tsmc_nl_v[1].value()))
        self._settings.retract_dist_mm = (float(self.tsmc_nr_d[0].value()), float(self.tsmc_nr_d[1].value()))
        self._settings.retract_speed_mm_m = (float(self.tsmc_nr_v[0].value()), float(self.tsmc_nr_v[1].value()))

        # Optics
        self._settings.aa_enabled = self.o_aa_en.isChecked()
        self._settings.aa_level = int(self.o_aa_level.currentData() or 4)
        self._settings.grey_level = int(self.o_grey.value())
        self._settings.image_blur_enabled = self.o_blur_en.isChecked()
        self._settings.image_blur_px = int(self.o_blur_px.value())
        self._settings.xy_tolerance_a_mm = float(self.o_tol_a.value())
        self._settings.xy_tolerance_b_mm = float(self.o_tol_b.value())
        self._settings.bottom_tolerance_a_mm = float(self.o_btol_a.value())
        self._settings.bottom_tolerance_b_mm = float(self.o_btol_b.value())
        self._settings.shrinkage_pct = (
            float(self.o_sh_x.value()),
            float(self.o_sh_y.value()),
            float(self.o_sh_z.value()),
        )

        # Multi-Param Z
        self._settings.multi_param_enabled = self.z_multi_en.isChecked()

    def _save_profiles_to_store(self) -> None:
        self._collect_from_ui()
        self._store.save_printer(self._printer)
        self._store.save_resin(self._resin)
        self._store.save_print_settings(self._settings)

    def apply_to_project(self) -> None:
        self._collect_from_ui()
        self._project.set_printer(self._printer)
        self._project.set_resin(self._resin)
        self._project.set_settings(self._settings)

    def _on_accept(self) -> None:
        self.apply_to_project()
        self.accept()


# ---------------------------------------------------------------------------
# 2. PrinterManagerDialog (Built-in + Custom R&D Printer Configurator)
# ---------------------------------------------------------------------------


class PrinterManagerDialog(QDialog):
    """Browse, add, clone, edit, import/export commercial & Custom R&D printers."""

    printer_selected = Signal(object)  # PrinterProfile

    def __init__(
        self,
        project: Project,
        profile_store: ProfileStore,
        parent: QWidget | None = None,
    ) -> None:
        super().__init__(parent)
        self.setWindowTitle("Менеджер принтеров и Custom R&D")
        self.resize(840, 580)
        self._project = project
        self._store = profile_store
        self._syncing = False
        self._current_profile: PrinterProfile | None = None

        root = QVBoxLayout(self)
        root.setContentsMargins(10, 10, 10, 10)
        root.setSpacing(8)

        splitter = QSplitter(Qt.Orientation.Horizontal, self)

        # Left pane: printer list + CRUD buttons
        left = QWidget(splitter)
        ll = QVBoxLayout(left)
        ll.setContentsMargins(0, 0, 4, 0)
        ll.setSpacing(6)

        self.list_widget = QListWidget(left)
        self.list_widget.currentRowChanged.connect(self._on_row_selected)
        ll.addWidget(self.list_widget, 1)

        crud_grid = QGridLayout()
        crud_grid.setSpacing(4)
        self.add_rd_btn = QPushButton("+ Custom R&D", left)
        self.add_rd_btn.setProperty("accent", True)
        self.add_rd_btn.clicked.connect(self._add_custom_rd)

        self.clone_btn = QPushButton("Клонировать", left)
        self.clone_btn.clicked.connect(self._clone_current)

        self.del_btn = QPushButton("Удалить", left)
        self.del_btn.setProperty("danger", True)
        self.del_btn.clicked.connect(self._delete_current)

        self.imp_btn = QPushButton("Импорт JSON", left)
        self.imp_btn.clicked.connect(self._import_json)

        self.exp_btn = QPushButton("Экспорт JSON", left)
        self.exp_btn.clicked.connect(self._export_json)

        crud_grid.addWidget(self.add_rd_btn, 0, 0, 1, 2)
        crud_grid.addWidget(self.clone_btn, 1, 0)
        crud_grid.addWidget(self.del_btn, 1, 1)
        crud_grid.addWidget(self.imp_btn, 2, 0)
        crud_grid.addWidget(self.exp_btn, 2, 1)
        ll.addLayout(crud_grid)

        # Right pane: scrollable hardware & G-code editor
        scroll = QScrollArea(splitter)
        scroll.setWidgetResizable(True)
        right = QWidget()
        form = QFormLayout(right)
        form.setSpacing(6)

        self.ed_name = QLineEdit(right)
        self.ed_vendor = QLineEdit(right)
        self.ed_machine = QLineEdit(right)

        res_row = QHBoxLayout()
        self.ed_res_x = _ispin(128, 32768, 4096, 64, " px", right)
        self.ed_res_y = _ispin(128, 32768, 2560, 64, " px", right)
        res_row.addWidget(self.ed_res_x)
        res_row.addWidget(QLabel("×"))
        res_row.addWidget(self.ed_res_y)

        sz_row = QHBoxLayout()
        self.ed_sx = _dspin(10.0, 1000.0, 143.0, 1.0, 2, " мм", right)
        self.ed_sy = _dspin(10.0, 1000.0, 89.0, 1.0, 2, " мм", right)
        self.ed_sz = _dspin(10.0, 1000.0, 165.0, 5.0, 1, " мм", right)
        sz_row.addWidget(self.ed_sx)
        sz_row.addWidget(self.ed_sy)
        sz_row.addWidget(self.ed_sz)

        pitch_row = QHBoxLayout()
        self.ed_auto_pitch = QCheckBox("Авто", right)
        self.ed_auto_pitch.setChecked(True)
        self.ed_px = _dspin(1.0, 500.0, 35.0, 0.5, 2, " мкм", right)
        self.ed_py = _dspin(1.0, 500.0, 35.0, 0.5, 2, " мкм", right)
        pitch_row.addWidget(self.ed_auto_pitch)
        pitch_row.addWidget(self.ed_px)
        pitch_row.addWidget(QLabel("×"))
        pitch_row.addWidget(self.ed_py)

        for sb in (self.ed_res_x, self.ed_res_y, self.ed_sx, self.ed_sy):
            sb.valueChanged.connect(self._recalc_pitch)
        self.ed_auto_pitch.toggled.connect(self._recalc_pitch)

        flags_row = QHBoxLayout()
        self.ed_mx = QCheckBox("Mirror X", right)
        self.ed_my = QCheckBox("Mirror Y", right)
        self.ed_inv = QCheckBox("Invert LCD", right)
        flags_row.addWidget(self.ed_mx)
        flags_row.addWidget(self.ed_my)
        flags_row.addWidget(self.ed_inv)

        caps_row = QHBoxLayout()
        self.ed_tsmc = QCheckBox("TSMC", right)
        self.ed_per_layer = QCheckBox("Per-Layer", right)
        caps_row.addWidget(self.ed_tsmc)
        caps_row.addWidget(self.ed_per_layer)

        self.ed_pwm = _ispin(1, 255, 255, 5, "", right)
        self.ed_format = QComboBox(right)
        for fmt in ("goo", "sl1s", "sl1", "pwmb", "png_zip", "png_stack"):
            self.ed_format.addItem(fmt, fmt)

        sdcp_row = QHBoxLayout()
        self.ed_sdcp_ip = QLineEdit(right)
        self.ed_sdcp_ip.setPlaceholderText("192.168.1.50")
        self.ed_sdcp_id = QLineEdit(right)
        self.ed_sdcp_id.setPlaceholderText("MainboardID")
        sdcp_row.addWidget(self.ed_sdcp_ip, 1)
        sdcp_row.addWidget(self.ed_sdcp_id, 1)

        self.ed_gcode_start = QPlainTextEdit(right)
        self.ed_gcode_start.setFont(mono_font(8.5))
        self.ed_gcode_start.setMaximumHeight(64)
        self.ed_gcode_layer = QPlainTextEdit(right)
        self.ed_gcode_layer.setFont(mono_font(8.5))
        self.ed_gcode_layer.setMaximumHeight(54)
        self.ed_gcode_end = QPlainTextEdit(right)
        self.ed_gcode_end.setFont(mono_font(8.5))
        self.ed_gcode_end.setMaximumHeight(64)
        self.ed_notes = QLineEdit(right)

        form.addRow("Название:", self.ed_name)
        form.addRow("Производитель:", self.ed_vendor)
        form.addRow("Модель машины:", self.ed_machine)
        form.addRow("Разрешение LCD:", res_row)
        form.addRow("Размер стола X/Y/Z:", sz_row)
        form.addRow("Шаг пикселя X/Y:", pitch_row)
        form.addRow("Оптика маски:", flags_row)
        form.addRow("Возможности:", caps_row)
        form.addRow("Макс. UV PWM:", self.ed_pwm)
        form.addRow("Формат экспорта:", self.ed_format)
        form.addRow("SDCP IP / ID:", sdcp_row)
        form.addRow("G-code Start:", self.ed_gcode_start)
        form.addRow("G-code Layer:", self.ed_gcode_layer)
        form.addRow("G-code End:", self.ed_gcode_end)
        form.addRow("Заметки:", self.ed_notes)

        scroll.setWidget(right)
        splitter.addWidget(left)
        splitter.addWidget(scroll)
        splitter.setSizes([250, 560])
        root.addWidget(splitter, 1)

        # Footer
        ft = QHBoxLayout()
        self.save_btn = QPushButton("Сохранить изменения", self)
        self.save_btn.setIcon(load_icon("save", size=14))
        self.save_btn.clicked.connect(self._save_current_form)

        self.use_btn = QPushButton("Выбрать и применить", self)
        self.use_btn.setProperty("accent", True)
        self.use_btn.clicked.connect(self._apply_and_close)

        close_btn = QPushButton("Закрыть", self)
        close_btn.clicked.connect(self.reject)

        ft.addWidget(self.save_btn)
        ft.addStretch(1)
        ft.addWidget(self.use_btn)
        ft.addWidget(close_btn)
        root.addLayout(ft)

        self._reload_list(select_id=project.printer.id)

    def _reload_list(self, select_id: str | None = None) -> None:
        self._syncing = True
        try:
            self.list_widget.clear()
            printers = self._store.list_printers()
            sel_row = 0
            for idx, p in enumerate(printers):
                item = QListWidgetItem(f"{p.name}\n{p.vendor} · {p.res_x}×{p.res_y} · .{p.export_format}")
                item.setData(Qt.ItemDataRole.UserRole, p.id)
                self.list_widget.addItem(item)
                if select_id and (p.id == select_id or p.name == select_id):
                    sel_row = idx
            if self.list_widget.count() > 0:
                self.list_widget.setCurrentRow(sel_row)
        finally:
            self._syncing = False
        if self.list_widget.count() > 0:
            self._on_row_selected(self.list_widget.currentRow())

    def _on_row_selected(self, row: int) -> None:
        if self._syncing or row < 0:
            return
        item = self.list_widget.item(row)
        if item is None:
            return
        pid = str(item.data(Qt.ItemDataRole.UserRole))
        prof = self._store.get_printer(pid)
        if prof is None:
            return
        self._current_profile = prof
        self._populate_form(prof)

    def _populate_form(self, p: PrinterProfile) -> None:
        self._syncing = True
        try:
            self.ed_name.setText(p.name)
            self.ed_vendor.setText(p.vendor)
            self.ed_machine.setText(p.machine_name)
            self.ed_res_x.setValue(p.res_x)
            self.ed_res_y.setValue(p.res_y)
            self.ed_sx.setValue(p.size_x_mm)
            self.ed_sy.setValue(p.size_y_mm)
            self.ed_sz.setValue(p.size_z_mm)
            px, py = p.pixel_um
            self.ed_px.setValue(px)
            self.ed_py.setValue(py)
            self.ed_mx.setChecked(p.mirror_x)
            self.ed_my.setChecked(p.mirror_y)
            self.ed_inv.setChecked(p.invert_mask)
            self.ed_tsmc.setChecked(p.supports_tsmc)
            self.ed_per_layer.setChecked(p.supports_per_layer_params)
            self.ed_pwm.setValue(p.uv_pwm_max)
            f_idx = self.ed_format.findData(p.export_format)
            if f_idx >= 0:
                self.ed_format.setCurrentIndex(f_idx)
            self.ed_sdcp_ip.setText(p.sdcp_host or "")
            self.ed_sdcp_id.setText(p.sdcp_mainboard_id or "")
            self.ed_gcode_start.setPlainText(p.gcode_start)
            self.ed_gcode_layer.setPlainText(p.gcode_layer)
            self.ed_gcode_end.setPlainText(p.gcode_end)
            self.ed_notes.setText(p.notes)
        finally:
            self._syncing = False
        self._recalc_pitch()

    def _recalc_pitch(self) -> None:
        auto = self.ed_auto_pitch.isChecked()
        self.ed_px.setEnabled(not auto)
        self.ed_py.setEnabled(not auto)
        if auto:
            px = (self.ed_sx.value() / max(1, self.ed_res_x.value())) * 1000.0
            py = (self.ed_sy.value() / max(1, self.ed_res_y.value())) * 1000.0
            self.ed_px.setValue(px)
            self.ed_py.setValue(py)

    def _build_profile_from_form(self) -> PrinterProfile:
        base_id = self._current_profile.id if self._current_profile is not None else ""
        return PrinterProfile(
            id=base_id,
            name=self.ed_name.text().strip() or "Custom R&D",
            vendor=self.ed_vendor.text().strip() or "Custom R&D",
            machine_name=self.ed_machine.text().strip() or self.ed_name.text().strip(),
            res_xy=(int(self.ed_res_x.value()), int(self.ed_res_y.value())),
            size_xyz=(float(self.ed_sx.value()), float(self.ed_sy.value()), float(self.ed_sz.value())),
            pixel_pitch_xy=(round(float(self.ed_px.value()), 3), round(float(self.ed_py.value()), 3)),
            mirror_x=self.ed_mx.isChecked(),
            mirror_y=self.ed_my.isChecked(),
            invert_mask=self.ed_inv.isChecked(),
            uv_pwm_max=int(self.ed_pwm.value()),
            supports_tsmc=self.ed_tsmc.isChecked(),
            supports_per_layer_params=self.ed_per_layer.isChecked(),
            export_format=str(self.ed_format.currentData() or "goo"),
            sdcp_host=self.ed_sdcp_ip.text().strip() or None,
            sdcp_mainboard_id=self.ed_sdcp_id.text().strip() or None,
            gcode_start=self.ed_gcode_start.toPlainText(),
            gcode_layer=self.ed_gcode_layer.toPlainText(),
            gcode_end=self.ed_gcode_end.toPlainText(),
            notes=self.ed_notes.text().strip(),
        )

    def _save_current_form(self) -> PrinterProfile:
        prof = self._build_profile_from_form()
        self._store.save_printer(prof)
        self._current_profile = prof
        self._reload_list(select_id=prof.id)
        return prof

    def _add_custom_rd(self) -> None:
        existing = len(self._store.list_printers()) + 1
        prof = PrinterProfile(
            id="",
            name=f"Custom R&D #{existing}",
            vendor="Custom R&D",
            machine_name=f"RD-MSLA-{existing}",
            res_xy=(7680, 4320),
            size_xyz=(192.0, 108.0, 220.0),
            pixel_pitch_xy=(25.0, 25.0),
            supports_tsmc=True,
            supports_per_layer_params=True,
            export_format="png_zip",
            gcode_start="; Custom R&D Start\nG21\nG90\nG28 Z0\n",
            gcode_layer="; Layer {layer_index} Z={z_mm:.3f}\n",
            gcode_end="; Custom R&D End\nM18\n",
        )
        self._store.save_printer(prof)
        self._reload_list(select_id=prof.id)

    def _clone_current(self) -> None:
        if self._current_profile is None:
            return
        cloned = copy.deepcopy(self._current_profile)
        cloned.id = ""
        cloned.name = f"{cloned.name} (Copy)"
        self._store.save_printer(cloned)
        self._reload_list(select_id=cloned.id)

    def _delete_current(self) -> None:
        if self._current_profile is None:
            return
        if len(self._store.list_printers()) <= 1:
            return
        self._store.delete_printer(self._current_profile.id)
        self._current_profile = None
        self._reload_list()

    def _import_json(self) -> None:
        path, _ = QFileDialog.getOpenFileName(self, "Импорт профиля принтера JSON", "", "JSON (*.json)")
        if not path:
            return
        try:
            prof = self._store.import_json("printer", path, save=True)
            if isinstance(prof, PrinterProfile):
                self._reload_list(select_id=prof.id)
        except Exception as exc:
            QMessageBox.warning(self, "Ошибка импорта", str(exc))

    def _export_json(self) -> None:
        if self._current_profile is None:
            return
        path, _ = QFileDialog.getSaveFileName(
            self,
            "Экспорт профиля принтера JSON",
            f"{self._current_profile.id or 'printer'}.json",
            "JSON (*.json)",
        )
        if not path:
            return
        try:
            self._store.export_json("printer", self._current_profile.id, path)
        except Exception as exc:
            QMessageBox.warning(self, "Ошибка экспорта", str(exc))

    def _apply_and_close(self) -> None:
        prof = self._save_current_form()
        self._project.set_printer(prof)
        self.printer_selected.emit(prof)
        self.accept()


# ---------------------------------------------------------------------------
# 3. ExportDialog (ExporterRegistry Format Picker + Async Progress)
# ---------------------------------------------------------------------------


class ExportDialog(QDialog):
    """Export sliced layers to `.goo`, `.sl1s`, `.sl1`, `.pwmb`, `png_stack`, `png_zip`."""

    export_completed = Signal(str)  # exported path

    def __init__(
        self,
        project: Project,
        slice_stack: SliceStack | Any,
        job_manager: JobManager,
        *,
        registry: ExporterRegistry | None = None,
        preview_rgb: np.ndarray | None = None,
        default_dir: str = "",
        parent: QWidget | None = None,
    ) -> None:
        super().__init__(parent)
        self.setWindowTitle("Экспорт файла печати")
        self.resize(540, 320)
        self._project = project
        self._slice_stack = slice_stack
        self._jobs = job_manager
        self._registry = registry if registry is not None else default_registry()
        self._preview_rgb = preview_rgb
        self._default_dir = default_dir or str(Path.cwd())
        self._active_handle: JobHandle | None = None
        self.exported_path: Path | None = None

        root = QVBoxLayout(self)
        root.setContentsMargins(12, 12, 12, 12)
        root.setSpacing(10)

        form = QFormLayout()
        self.format_combo = QComboBox(self)
        self._infos = self._registry.list_exporters()
        pre_idx = 0
        wanted_fmt = (project.printer.export_format or "goo").lower()
        for idx, info in enumerate(self._infos):
            ext_label = info.extension or "[папка]"
            self.format_combo.addItem(f"{info.name} ({ext_label})", info.id)
            if info.id.lower() == wanted_fmt:
                pre_idx = idx
        self.format_combo.setCurrentIndex(pre_idx)
        self.format_combo.currentIndexChanged.connect(self._on_format_changed)
        form.addRow("Формат файла:", self.format_combo)

        # Capabilities badges row
        self._caps_widget = QWidget(self)
        self._caps_layout = QHBoxLayout(self._caps_widget)
        self._caps_layout.setContentsMargins(0, 0, 0, 0)
        self._caps_layout.setSpacing(6)
        form.addRow("Возможности:", self._caps_widget)

        self.desc_label = QLabel("", self)
        self.desc_label.setProperty("muted", True)
        self.desc_label.setWordWrap(True)
        form.addRow("Описание:", self.desc_label)

        # Output path picker
        path_row = QHBoxLayout()
        self.path_edit = QLineEdit(self)
        self.browse_btn = QPushButton("Обзор...", self)
        self.browse_btn.clicked.connect(self._browse_path)
        self._replace_confirmed = ""
        path_row.addWidget(self.path_edit, 1)
        path_row.addWidget(self.browse_btn, 0)
        form.addRow("Путь сохранения:", path_row)

        root.addLayout(form)

        # Progress bar + status
        self.status_label = QLabel("Готов к экспорту", self)
        self.status_label.setProperty("muted", True)
        self.progress_bar = QProgressBar(self)
        self.progress_bar.setRange(0, 100)
        self.progress_bar.setValue(0)
        root.addWidget(self.status_label)
        root.addWidget(self.progress_bar)

        root.addStretch(1)

        # Footer buttons
        ft = QHBoxLayout()
        self.export_btn = QPushButton("Экспортировать", self)
        self.export_btn.setProperty("accent", True)
        self.export_btn.setIcon(load_icon("export", TOKENS["text.on_accent"], size=15))
        self.export_btn.clicked.connect(self.start_export)

        self.cancel_btn = QPushButton("Отмена", self)
        self.cancel_btn.clicked.connect(self._on_cancel)

        ft.addStretch(1)
        ft.addWidget(self.export_btn)
        ft.addWidget(self.cancel_btn)
        root.addLayout(ft)

        self._on_format_changed(self.format_combo.currentIndex())

    def _current_info(self):
        idx = self.format_combo.currentIndex()
        if 0 <= idx < len(self._infos):
            return self._infos[idx]
        return None

    def _on_format_changed(self, _index: int) -> None:
        info = self._current_info()
        if info is None:
            return
        while self._caps_layout.count():
            item = self._caps_layout.takeAt(0)
            w = item.widget()
            if w is not None:
                w.deleteLater()
        self._caps_layout.addWidget(_make_badge("TSMC", info.supports_tsmc))
        self._caps_layout.addWidget(_make_badge("Per-Layer", info.supports_per_layer))
        self._caps_layout.addWidget(_make_badge("Preview", info.supports_preview))
        self._caps_layout.addWidget(_make_badge("AA", info.supports_aa))
        self._caps_layout.addStretch(1)
        self.desc_label.setText(info.description or info.name)

        plate_nodes = [n for n in self._project.active_plate().nodes if n.visible]
        # Проект ещё без имени — называем файл по модели, иначе все файлы зовутся одинаково
        by_model = self._project.project_path is None and bool(plate_nodes)
        base_name = (plate_nodes[0].name if by_model else self._project.name) or "print_job"
        safe = "".join(c if c.isalnum() or c in "-_" else "_" for c in base_name) or "print_job"
        if info.is_directory or not info.extension:
            default_p = Path(self._default_dir) / f"{safe}_png_stack"
        else:
            default_p = Path(self._default_dir) / f"{safe}{info.extension}"
        self.path_edit.setText(str(default_p))

    def _browse_path(self) -> None:
        info = self._current_info()
        if info is None:
            return
        if info.is_directory or not info.extension:
            d = QFileDialog.getExistingDirectory(self, "Выберите папку для PNG-стека", self._default_dir)
            if d:
                self.path_edit.setText(d)
        else:
            ext = info.extension
            f, _ = QFileDialog.getSaveFileName(
                self,
                f"Сохранить как {ext}",
                self.path_edit.text(),
                f"{info.name} (*{ext});;Все файлы (*)",
            )
            if f:
                if not f.lower().endswith(ext.lower()):
                    f += ext
                else:
                    self._replace_confirmed = f
                self.path_edit.setText(f)

    def start_export(self) -> None:
        info = self._current_info()
        if info is None:
            return
        out_str = self.path_edit.text().strip()
        if not out_str:
            return
        out_path = Path(out_str)
        exporter_id = info.id
        taken = out_path.is_file() or (out_path.is_dir() and any(out_path.iterdir()))
        # В окне «Обзор» про замену файла уже спросила Windows
        if taken and out_str != self._replace_confirmed:
            what = "Папка не пустая" if out_path.is_dir() else "Такой файл уже есть"
            answer = QMessageBox.question(
                self, "Заменить?", f"{what}:\n{out_path}\n\nЗаписать поверх?",
                QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No,
                QMessageBox.StandardButton.No,
            )
            if answer != QMessageBox.StandardButton.Yes:
                return

        self.export_btn.setEnabled(False)
        self.format_combo.setEnabled(False)
        self.browse_btn.setEnabled(False)
        self.progress_bar.setValue(0)
        self.status_label.setText(f"Экспорт {info.name}...")

        def _worker(progress_cb, cancel_flag):
            req = ExportRequest(
                slice_stack=self._slice_stack,
                printer=copy.deepcopy(self._project.printer),
                resin=copy.deepcopy(self._project.resin),
                settings=copy.deepcopy(self._project.settings),
                preview_rgb=self._preview_rgb,
                output_path=out_path,
                estimate=self._project.estimate_plate(),
                job_name=self._project.name,
                progress_cb=progress_cb,
                cancel_flag=cancel_flag,
            )
            return self._registry.export(req, exporter_id=exporter_id)

        self._active_handle = self._jobs.submit(
            JobLane.SLICE,
            _worker,
            label=f"Экспорт {info.id}",
            on_progress=self._on_progress,
            on_finished=self._on_finished,
            on_error=self._on_error,
            on_cancelled=self._on_cancelled,
        )

    def _on_progress(self, frac: float, msg: str) -> None:
        self.progress_bar.setValue(int(round(max(0.0, min(1.0, frac)) * 100.0)))
        if msg:
            self.status_label.setText(msg)

    def _on_finished(self, result_path: Any) -> None:
        self._active_handle = None
        self.exported_path = Path(result_path)
        self.progress_bar.setValue(100)
        self.status_label.setText(f"Готово: {self.exported_path}")
        self.export_btn.setEnabled(True)
        self.format_combo.setEnabled(True)
        self.browse_btn.setEnabled(True)
        self.export_completed.emit(str(self.exported_path))
        self.accept()

    def _on_error(self, exc: Exception) -> None:
        self._active_handle = None
        self.status_label.setText(f"Ошибка: {exc}")
        self.export_btn.setEnabled(True)
        self.format_combo.setEnabled(True)
        self.browse_btn.setEnabled(True)
        QMessageBox.warning(self, "Ошибка экспорта", str(exc))

    def _on_cancelled(self) -> None:
        self._active_handle = None
        self.status_label.setText("Экспорт отменён")
        self.progress_bar.setValue(0)
        self.export_btn.setEnabled(True)
        self.format_combo.setEnabled(True)
        self.browse_btn.setEnabled(True)

    def _on_cancel(self) -> None:
        if self._active_handle is not None and not self._active_handle.is_done:
            self._active_handle.cancel()
        else:
            self.reject()


# ---------------------------------------------------------------------------
# 4. SDCPDialog (LAN Discovery, Chunked Upload, Remote Print Control)
# ---------------------------------------------------------------------------


class HotkeysDialog(QDialog):
    """Список горячих клавиш: `[(раздел, [(клавиши, что делают)])]`."""

    def __init__(self, groups: list[tuple[str, list[tuple[str, str]]]], parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.setWindowTitle("Горячие клавиши")
        self.resize(560, 640)
        body = QWidget()
        grid = QGridLayout(body)
        grid.setContentsMargins(8, 4, 8, 8)
        grid.setHorizontalSpacing(16)
        grid.setVerticalSpacing(6)
        grid.setColumnStretch(1, 1)
        row = 0
        for title, rows in groups:
            head = QLabel(title)
            head.setFont(ui_font(10.0, bold=True))
            head.setStyleSheet(f"color: {TOKENS['accent.primary']}; padding-top: 10px;")
            grid.addWidget(head, row, 0, 1, 2)
            row += 1
            for keys, text in rows:
                cap = QLabel(keys)
                cap.setStyleSheet(
                    f"background-color: {TOKENS['bg.active']}; border: 1px solid {TOKENS['border.subtle']};"
                    f" border-radius: 4px; padding: 2px 8px;"
                )
                grid.addWidget(cap, row, 0, Qt.AlignmentFlag.AlignLeft)
                what = QLabel(text)
                what.setWordWrap(True)
                grid.addWidget(what, row, 1)
                row += 1
        grid.setRowStretch(row, 1)
        area = QScrollArea(self)
        area.setWidgetResizable(True)
        area.setWidget(body)
        buttons = QDialogButtonBox(QDialogButtonBox.StandardButton.Close, self)
        buttons.button(QDialogButtonBox.StandardButton.Close).setText("Закрыть")
        buttons.rejected.connect(self.reject)
        root = QVBoxLayout(self)
        root.addWidget(area, 1)
        root.addWidget(buttons)


class SDCPDialog(QDialog):
    """SDCP v3.0.0 LAN Printer Discovery, File Upload, and Remote Control Dialog."""

    def __init__(
        self,
        project: Project,
        job_manager: JobManager,
        *,
        initial_file: str = "",
        client: SDCPClient | None = None,
        parent: QWidget | None = None,
    ) -> None:
        super().__init__(parent)
        self.setWindowTitle("Отправка по сети — SDCP v3.0.0 LAN")
        self.resize(640, 500)
        self._project = project
        self._jobs = job_manager
        self._client = client if client is not None else SDCPClient()
        self._printers: list[SDCPPrinter] = []
        self._upload_handle: JobHandle | None = None
        self._last_uploaded_remote_name: str = Path(initial_file).name if initial_file else ""

        root = QVBoxLayout(self)
        root.setContentsMargins(10, 10, 10, 10)
        root.setSpacing(8)

        # Discovery section
        disc_row = QHBoxLayout()
        self.discover_btn = QPushButton("Поиск принтеров в LAN (UDP:3000)", self)
        self.discover_btn.setProperty("accent", True)
        self.discover_btn.setIcon(load_icon("lan_send", TOKENS["text.on_accent"], size=15))
        self.discover_btn.clicked.connect(self.discover_printers)
        self.disc_status = QLabel("Нажмите поиск или введите IP вручную", self)
        self.disc_status.setProperty("muted", True)
        disc_row.addWidget(self.discover_btn, 0)
        disc_row.addWidget(self.disc_status, 1)
        root.addLayout(disc_row)

        self.printer_table = QTableWidget(0, 4, self)
        self.printer_table.setHorizontalHeaderLabels(["Имя", "Модель", "IP-адрес", "Mainboard ID"])
        self.printer_table.horizontalHeader().setSectionResizeMode(QHeaderView.ResizeMode.Stretch)
        self.printer_table.setSelectionBehavior(QAbstractItemView.SelectionBehavior.SelectRows)
        self.printer_table.setEditTriggers(QAbstractItemView.EditTrigger.NoEditTriggers)
        self.printer_table.setMaximumHeight(130)
        self.printer_table.itemSelectionChanged.connect(self._on_printer_row_selected)
        root.addWidget(self.printer_table)

        # Manual IP / Mainboard ID / File form
        form = QFormLayout()
        ip_row = QHBoxLayout()
        self.ip_edit = QLineEdit(project.printer.sdcp_host or "", self)
        self.ip_edit.setPlaceholderText("192.168.1.50")
        self.mb_edit = QLineEdit(project.printer.sdcp_mainboard_id or "", self)
        self.mb_edit.setPlaceholderText("MainboardID")
        ip_row.addWidget(self.ip_edit, 1)
        ip_row.addWidget(self.mb_edit, 1)
        form.addRow("IP / MainboardID:", ip_row)

        file_row = QHBoxLayout()
        self.file_edit = QLineEdit(initial_file, self)
        self.file_edit.setPlaceholderText("Выберите .goo / .ctb / .sl1s файл...")
        self.browse_btn = QPushButton("Обзор...", self)
        self.browse_btn.clicked.connect(self._browse_file)
        file_row.addWidget(self.file_edit, 1)
        file_row.addWidget(self.browse_btn, 0)
        form.addRow("Файл для загрузки:", file_row)
        root.addLayout(form)

        # Upload progress + Upload/Cancel buttons
        up_row = QHBoxLayout()
        self.upload_btn = QPushButton("Загрузить на принтер", self)
        self.upload_btn.setProperty("secondary", True)
        self.upload_btn.clicked.connect(self.start_upload)
        self.upload_cancel_btn = QPushButton("Отмена", self)
        self.upload_cancel_btn.setEnabled(False)
        self.upload_cancel_btn.clicked.connect(self._cancel_upload)
        self.upload_progress = QProgressBar(self)
        self.upload_progress.setRange(0, 100)
        up_row.addWidget(self.upload_btn)
        up_row.addWidget(self.upload_cancel_btn)
        up_row.addWidget(self.upload_progress, 1)
        root.addLayout(up_row)

        # Remote print controls
        ctrl_grp = QGroupBox("Управление печатью (WebSocket :3030)", self)
        ctrl_row = QHBoxLayout(ctrl_grp)
        self.btn_status = QPushButton("Статус", ctrl_grp)
        self.btn_start = QPushButton("Старт печати", ctrl_grp)
        self.btn_start.setProperty("accent", True)
        self.btn_pause = QPushButton("Пауза", ctrl_grp)
        self.btn_resume = QPushButton("Продолжить", ctrl_grp)
        self.btn_stop = QPushButton("Стоп", ctrl_grp)
        self.btn_stop.setProperty("danger", True)

        self.btn_status.clicked.connect(lambda: self._run_cmd("status"))
        self.btn_start.clicked.connect(lambda: self._run_cmd("start"))
        self.btn_pause.clicked.connect(lambda: self._run_cmd("pause"))
        self.btn_resume.clicked.connect(lambda: self._run_cmd("resume"))
        self.btn_stop.clicked.connect(lambda: self._run_cmd("stop"))

        for b in (self.btn_status, self.btn_start, self.btn_pause, self.btn_resume, self.btn_stop):
            ctrl_row.addWidget(b)
        root.addWidget(ctrl_grp)

        # Console log
        self.log_box = QPlainTextEdit(self)
        self.log_box.setReadOnly(True)
        self.log_box.setFont(mono_font(8.0))
        self.log_box.setMaximumHeight(110)
        root.addWidget(self.log_box, 1)

        close_row = QHBoxLayout()
        close_row.addStretch(1)
        close_btn = QPushButton("Закрыть", self)
        close_btn.clicked.connect(self.accept)
        close_row.addWidget(close_btn)
        root.addLayout(close_row)

    def _log(self, text: str) -> None:
        self.log_box.appendPlainText(text)

    def _browse_file(self) -> None:
        f, _ = QFileDialog.getOpenFileName(
            self,
            "Выберите файл печати",
            self.file_edit.text(),
            "Файлы печати (*.goo *.sl1s *.sl1 *.pwmb *.ctb *.zip);;Все файлы (*)",
        )
        if f:
            self.file_edit.setText(f)
            self._last_uploaded_remote_name = Path(f).name

    def discover_printers(self) -> None:
        self.discover_btn.setEnabled(False)
        self.disc_status.setText("Поиск в сети...")

        def _worker():
            return self._client.discover_printers(timeout_s=1.5)

        def _done(found: list[SDCPPrinter]) -> None:
            self.discover_btn.setEnabled(True)
            self._printers = list(found)
            self.printer_table.setRowCount(0)
            for p in self._printers:
                row = self.printer_table.rowCount()
                self.printer_table.insertRow(row)
                self.printer_table.setItem(row, 0, QTableWidgetItem(p.name))
                self.printer_table.setItem(row, 1, QTableWidgetItem(p.machine_name))
                self.printer_table.setItem(row, 2, QTableWidgetItem(p.mainboard_ip))
                self.printer_table.setItem(row, 3, QTableWidgetItem(p.mainboard_id))
            self.disc_status.setText(f"Найдено принтеров: {len(self._printers)}")
            self._log(f"[SDCP] Обнаружено устройств: {len(self._printers)}")
            if self._printers and not self.ip_edit.text().strip():
                self.printer_table.selectRow(0)

        def _err(exc: Exception) -> None:
            self.discover_btn.setEnabled(True)
            self.disc_status.setText(f"Ошибка поиска: {exc}")
            self._log(f"[SDCP ERROR] {exc}")

        self._jobs.submit(
            JobLane.COMPUTE,
            _worker,
            label="SDCP Discovery",
            on_finished=_done,
            on_error=_err,
        )

    def _on_printer_row_selected(self) -> None:
        row = self.printer_table.currentRow()
        if 0 <= row < len(self._printers):
            p = self._printers[row]
            self.ip_edit.setText(p.mainboard_ip)
            self.mb_edit.setText(p.mainboard_id)

    def start_upload(self) -> None:
        host = self.ip_edit.text().strip()
        fpath = self.file_edit.text().strip()
        if not host:
            self._log("[SDCP] Укажите IP-адрес принтера.")
            return
        if not fpath or not Path(fpath).is_file():
            self._log("[SDCP] Укажите существующий файл для загрузки.")
            return

        self.upload_btn.setEnabled(False)
        self.upload_cancel_btn.setEnabled(True)
        self.upload_progress.setValue(0)
        self._log(f"[SDCP] Загрузка {Path(fpath).name} -> {host}...")

        def _worker(progress_cb, cancel_flag):
            return self._client.upload_file(host, fpath, progress_cb=progress_cb, cancel_flag=cancel_flag)

        def _done(res: dict[str, Any]) -> None:
            self._upload_handle = None
            self.upload_btn.setEnabled(True)
            self.upload_cancel_btn.setEnabled(False)
            self.upload_progress.setValue(100)
            self._last_uploaded_remote_name = str(res.get("filename", Path(fpath).name))
            self._log(f"[SDCP] Загружено: {self._last_uploaded_remote_name} (MD5={res.get('md5', '')[:12]}...)")

        def _err(exc: Exception) -> None:
            self._upload_handle = None
            self.upload_btn.setEnabled(True)
            self.upload_cancel_btn.setEnabled(False)
            self._log(f"[SDCP UPLOAD ERROR] {exc}")

        def _cancelled() -> None:
            self._upload_handle = None
            self.upload_btn.setEnabled(True)
            self.upload_cancel_btn.setEnabled(False)
            self.upload_progress.setValue(0)
            self._log("[SDCP] Загрузка отменена")

        self._upload_handle = self._jobs.submit(
            JobLane.COMPUTE,
            _worker,
            label="SDCP Upload",
            on_progress=lambda f, _m: self.upload_progress.setValue(int(round(f * 100.0))),
            on_finished=_done,
            on_error=_err,
            on_cancelled=_cancelled,
        )

    def _cancel_upload(self) -> None:
        if self._upload_handle is not None:
            self._upload_handle.cancel()

    def _run_cmd(self, action: str) -> None:
        host = self.ip_edit.text().strip()
        mb_id = self.mb_edit.text().strip()
        if not host:
            self._log("[SDCP] Укажите IP-адрес принтера.")
            return
        fname = self._last_uploaded_remote_name or Path(self.file_edit.text().strip()).name

        def _worker():
            if action == "status":
                return self._client.get_status(host, mb_id)
            if action == "start":
                return self._client.start_print(host, mb_id, filename=fname, start_layer=0)
            if action == "pause":
                return self._client.pause_print(host, mb_id)
            if action == "resume":
                return self._client.resume_print(host, mb_id)
            if action == "stop":
                return self._client.stop_print(host, mb_id)
            return {}

        self._log(f"[SDCP] Отправка команды '{action}' -> {host}...")
        self._jobs.submit(
            JobLane.COMPUTE,
            _worker,
            label=f"SDCP {action}",
            on_finished=lambda resp: self._log(f"[SDCP OK] {action}: {resp}"),
            on_error=lambda exc: self._log(f"[SDCP ERROR] {action}: {exc}"),
        )


# ---------------------------------------------------------------------------
# 5. RDCalibratorDialog (7 LCD Test Patterns + R_E_R_F Calibration Suite)
# ---------------------------------------------------------------------------


_PATTERN_LABELS: dict[str, str] = {
    LCDPattern.CHECKERBOARD.value: "Шахматная доска (Checkerboard)",
    LCDPattern.PIXEL_GRID.value: "Пиксельная сетка + перекрестие (Pixel Grid)",
    LCDPattern.GRADIENT_16.value: "16-ступенчатый градиент серого (Gradient 16)",
    LCDPattern.EXPOSURE_BARS.value: "Мира разрешения + градации (Exposure Bars)",
    LCDPattern.BORDER_ALIGNMENT.value: "Рамка выравнивания + маркер TL (Border Alignment)",
    LCDPattern.WHITE_FULL.value: "Полная засветка / очистка ванны (White Full)",
    LCDPattern.BLACK_FULL.value: "Чёрный экран / тест засветки (Black Full)",
}


class RDCalibratorDialog(QDialog):
    """Custom Printer R&D Calibration Suite: 7 LCD test patterns & R_E_R_F plate generator."""

    rerf_loaded = Signal(object)  # RERFPlateResult

    def __init__(
        self,
        project: Project,
        *,
        registry: ExporterRegistry | None = None,
        parent: QWidget | None = None,
    ) -> None:
        super().__init__(parent)
        self.setWindowTitle("Калибратор R&D — LCD-паттерны и R_E_R_F")
        self.resize(780, 560)
        self._project = project
        self._registry = registry if registry is not None else default_registry()
        self._current_pattern_img: np.ndarray | None = None
        self.rerf_result: RERFPlateResult | None = None

        root = QVBoxLayout(self)
        root.setContentsMargins(10, 10, 10, 10)
        root.setSpacing(8)

        info_lbl = QLabel(
            f"Активный принтер: {project.printer.name} "
            f"({project.printer.res_x}×{project.printer.res_y} px, "
            f"{project.printer.pixel_um[0]:.1f}×{project.printer.pixel_um[1]:.1f} мкм)",
            self,
        )
        info_lbl.setFont(mono_font(8.5, bold=True))
        info_lbl.setStyleSheet(f"color: {TOKENS['accent.hover']};")
        root.addWidget(info_lbl)

        self.tabs = QTabWidget(self)
        self._build_lcd_tab()
        self._build_rerf_tab()
        root.addWidget(self.tabs, 1)

        ft = QHBoxLayout()
        ft.addStretch(1)
        close_btn = QPushButton("Закрыть", self)
        close_btn.clicked.connect(self.accept)
        ft.addWidget(close_btn)
        root.addLayout(ft)

        self.generate_pattern_preview()

    # --- Tab 1: 7 LCD Test Patterns ---
    def _build_lcd_tab(self) -> None:
        w = QWidget(self)
        layout = QVBoxLayout(w)
        layout.setSpacing(8)

        ctrl = QHBoxLayout()
        self.pat_combo = QComboBox(w)
        for p_id in SUPPORTED_PATTERNS:
            self.pat_combo.addItem(_PATTERN_LABELS.get(p_id, p_id), p_id)
        self.pat_combo.currentIndexChanged.connect(lambda _i: self.generate_pattern_preview())

        self.cell_spin = _ispin(4, 512, 32, 4, " px", w)
        self.cell_spin.valueChanged.connect(lambda _v: self.generate_pattern_preview())
        self.border_spin = _ispin(1, 128, 12, 2, " px", w)
        self.border_spin.valueChanged.connect(lambda _v: self.generate_pattern_preview())
        self.bars_spin = _ispin(2, 32, 8, 1, "", w)
        self.bars_spin.valueChanged.connect(lambda _v: self.generate_pattern_preview())

        ctrl.addWidget(QLabel("Паттерн:"))
        ctrl.addWidget(self.pat_combo, 2)
        ctrl.addWidget(QLabel("Ячейка:"))
        ctrl.addWidget(self.cell_spin)
        ctrl.addWidget(QLabel("Рамка:"))
        ctrl.addWidget(self.border_spin)
        ctrl.addWidget(QLabel("Полосы:"))
        ctrl.addWidget(self.bars_spin)
        layout.addLayout(ctrl)

        self.pat_preview = QLabel("Предпросмотр LCD", w)
        self.pat_preview.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.pat_preview.setMinimumHeight(260)
        self.pat_preview.setStyleSheet(
            f"background-color: #0B0D11; border: 1px solid {TOKENS['border.subtle']};"
            f" border-radius: {TOKENS['radius.md']};"
        )
        layout.addWidget(self.pat_preview, 1)

        btn_row = QHBoxLayout()
        self.save_png_btn = QPushButton("Сохранить PNG (полное разрешение)...", w)
        self.save_png_btn.setProperty("accent", True)
        self.save_png_btn.setIcon(load_icon("save", TOKENS["text.on_accent"], size=14))
        self.save_png_btn.clicked.connect(self._save_pattern_png)

        self.export_1layer_btn = QPushButton("Экспорт 1-слойного файла принтера...", w)
        self.export_1layer_btn.setIcon(load_icon("export", size=14))
        self.export_1layer_btn.clicked.connect(self._export_pattern_slice)

        btn_row.addWidget(self.save_png_btn)
        btn_row.addWidget(self.export_1layer_btn)
        btn_row.addStretch(1)
        layout.addLayout(btn_row)

        self.tabs.addTab(w, "LCD Тест-паттерны (7)")

    def _preview_res(self) -> tuple[int, int]:
        """Downscaled preview resolution preserving aspect ratio so huge 16K LCDs preview instantly."""
        rx, ry = self._project.printer.res_xy
        max_dim = 1024
        if max(rx, ry) <= max_dim:
            return (rx, ry)
        scale = max_dim / float(max(rx, ry))
        return (max(64, int(round(rx * scale))), max(64, int(round(ry * scale))))

    def generate_pattern_preview(self) -> np.ndarray:
        pat_id = str(self.pat_combo.currentData() or LCDPattern.CHECKERBOARD.value)
        prev_res = self._preview_res()
        img = generate_lcd_test_pattern(
            prev_res,
            pat_id,
            cell_px=int(self.cell_spin.value()),
            border_px=int(self.border_spin.value()),
            bars=int(self.bars_spin.value()),
        )
        self._current_pattern_img = img
        self.pat_preview.setPixmap(_u8_to_qpixmap(img, 680, 320))
        return img

    def generate_full_pattern(self) -> np.ndarray:
        pat_id = str(self.pat_combo.currentData() or LCDPattern.CHECKERBOARD.value)
        return generate_lcd_test_pattern(
            self._project.printer.res_xy,
            pat_id,
            cell_px=int(self.cell_spin.value()),
            border_px=int(self.border_spin.value()),
            bars=int(self.bars_spin.value()),
        )

    def _save_pattern_png(self) -> None:
        pat_id = str(self.pat_combo.currentData() or "pattern")
        path, _ = QFileDialog.getSaveFileName(
            self,
            "Сохранить LCD тест-паттерн PNG",
            f"lcd_{pat_id}_{self._project.printer.res_x}x{self._project.printer.res_y}.png",
            "PNG Image (*.png)",
        )
        if not path:
            return
        try:
            from PIL import Image

            full_img = self.generate_full_pattern()
            Image.fromarray(full_img, mode="L").save(path)
        except Exception as exc:
            QMessageBox.warning(self, "Ошибка сохранения PNG", str(exc))

    def _export_pattern_slice(self) -> None:
        pat_id = str(self.pat_combo.currentData() or "pattern")
        fmt = self._project.printer.export_format or "goo"
        exporter = self._registry.get(fmt) if self._registry.has(fmt) else self._registry.get("goo")
        ext = exporter.info.extension or ".zip"
        path, _ = QFileDialog.getSaveFileName(
            self,
            f"Экспорт 1-слойного теста ({exporter.info.name})",
            f"lcd_{pat_id}{ext}",
            f"{exporter.info.name} (*{ext});;Все файлы (*)",
        )
        if not path:
            return
        try:
            full_img = self.generate_full_pattern()
            layer = encode_layer_image(
                full_img,
                layer_index=0,
                z_mm=self._project.settings.layer_height_mm,
                layer_height_mm=self._project.settings.layer_height_mm,
                exposure_s=10.0,
            )
            stack = SliceStack(
                layers=[layer],
                res_xy=self._project.printer.res_xy,
                pixel_mm=self._project.printer.pixel_mm,
            )
            req = ExportRequest(
                slice_stack=stack,
                printer=self._project.printer,
                resin=self._project.resin,
                settings=self._project.settings,
                output_path=Path(path),
                job_name=f"lcd_{pat_id}",
            )
            self._registry.export(req, exporter_id=exporter.info.id)
        except Exception as exc:
            QMessageBox.warning(self, "Ошибка экспорта", str(exc))

    # --- Tab 2: R_E_R_F Multi-Exposure Plate ---
    def _build_rerf_tab(self) -> None:
        w = QWidget(self)
        layout = QVBoxLayout(w)
        layout.setSpacing(8)

        grid = QGridLayout()
        grid.setSpacing(6)
        self.rerf_base = _dspin(0.2, 60.0, 1.5, 0.1, 2, " с", w)
        self.rerf_step = _dspin(0.05, 10.0, 0.25, 0.05, 2, " с", w)
        self.rerf_count = _ispin(2, 16, 8, 1, " зон", w)
        self.rerf_lh = _dspin(0.01, 0.2, self._project.settings.layer_height_mm, 0.01, 3, " мм", w)
        self.rerf_h = _dspin(0.5, 15.0, 2.0, 0.5, 2, " мм", w)
        self.rerf_bot_n = _ispin(1, 20, 4, 1, " сл.", w)
        self.rerf_bot_exp = _dspin(2.0, 120.0, 25.0, 1.0, 1, " с", w)

        grid.addWidget(QLabel("Базовая экспозиция:"), 0, 0)
        grid.addWidget(self.rerf_base, 0, 1)
        grid.addWidget(QLabel("Шаг экспозиции:"), 0, 2)
        grid.addWidget(self.rerf_step, 0, 3)
        grid.addWidget(QLabel("Количество зон:"), 0, 4)
        grid.addWidget(self.rerf_count, 0, 5)

        grid.addWidget(QLabel("Высота слоя:"), 1, 0)
        grid.addWidget(self.rerf_lh, 1, 1)
        grid.addWidget(QLabel("Общая высота:"), 1, 2)
        grid.addWidget(self.rerf_h, 1, 3)
        grid.addWidget(QLabel("Дно (слои / с):"), 1, 4)
        bot_row = QHBoxLayout()
        bot_row.addWidget(self.rerf_bot_n)
        bot_row.addWidget(self.rerf_bot_exp)
        grid.addLayout(bot_row, 1, 5)
        layout.addLayout(grid)

        mid = QHBoxLayout()
        self.rerf_preview = QLabel("Нажмите «Сгенерировать R_E_R_F»", w)
        self.rerf_preview.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.rerf_preview.setMinimumSize(360, 220)
        self.rerf_preview.setStyleSheet(
            f"background-color: #0B0D11; border: 1px solid {TOKENS['border.subtle']};"
            f" border-radius: {TOKENS['radius.md']};"
        )

        self.rerf_table = QTableWidget(0, 3, w)
        self.rerf_table.setHorizontalHeaderLabels(["Зона", "Экспозиция", "Позиция (мм)"])
        self.rerf_table.horizontalHeader().setSectionResizeMode(QHeaderView.ResizeMode.Stretch)
        self.rerf_table.setEditTriggers(QAbstractItemView.EditTrigger.NoEditTriggers)
        self.rerf_table.setMaximumWidth(280)

        mid.addWidget(self.rerf_preview, 1)
        mid.addWidget(self.rerf_table, 0)
        layout.addLayout(mid, 1)

        btn_row = QHBoxLayout()
        self.gen_rerf_btn = QPushButton("Сгенерировать R_E_R_F", w)
        self.gen_rerf_btn.setProperty("accent", True)
        self.gen_rerf_btn.setIcon(load_icon("calibrator", TOKENS["text.on_accent"], size=15))
        self.gen_rerf_btn.clicked.connect(self.generate_rerf)

        self.load_rerf_btn = QPushButton("Открыть в предпросмотре слоёв", w)
        self.load_rerf_btn.setEnabled(False)
        self.load_rerf_btn.clicked.connect(self._load_rerf_into_preview)

        self.export_rerf_btn = QPushButton("Экспортировать R_E_R_F...", w)
        self.export_rerf_btn.setEnabled(False)
        self.export_rerf_btn.setIcon(load_icon("export", size=14))
        self.export_rerf_btn.clicked.connect(self._export_rerf)

        btn_row.addWidget(self.gen_rerf_btn)
        btn_row.addWidget(self.load_rerf_btn)
        btn_row.addWidget(self.export_rerf_btn)
        btn_row.addStretch(1)
        layout.addLayout(btn_row)

        self.tabs.addTab(w, "R_E_R_F Калибровка экспозиции")

    def generate_rerf(self) -> RERFPlateResult:
        res = generate_rerf_plate(
            self._project.printer,
            base_exposure_s=float(self.rerf_base.value()),
            step_s=float(self.rerf_step.value()),
            count=int(self.rerf_count.value()),
            layer_height_mm=float(self.rerf_lh.value()),
            total_height_mm=float(self.rerf_h.value()),
            bottom_layers=int(self.rerf_bot_n.value()),
            bottom_exposure_s=float(self.rerf_bot_exp.value()),
        )
        self.rerf_result = res

        # Show top embossed label layer as preview
        top_img = res.get_layer_image(max(0, res.layer_count - 1))
        self.rerf_preview.setPixmap(_u8_to_qpixmap(top_img, 420, 260))

        self.rerf_table.setRowCount(0)
        for z in res.zones:
            r = self.rerf_table.rowCount()
            self.rerf_table.insertRow(r)
            self.rerf_table.setItem(r, 0, QTableWidgetItem(f"#{z.index}"))
            self.rerf_table.setItem(r, 1, QTableWidgetItem(f"{z.exposure_s:.2f} с"))
            self.rerf_table.setItem(
                r,
                2,
                QTableWidgetItem(f"{z.bbox_mm[0]:.0f}..{z.bbox_mm[2]:.0f}, {z.bbox_mm[1]:.0f}..{z.bbox_mm[3]:.0f}"),
            )

        self.load_rerf_btn.setEnabled(True)
        self.export_rerf_btn.setEnabled(True)
        return res

    def _load_rerf_into_preview(self) -> None:
        if self.rerf_result is not None:
            self.rerf_loaded.emit(self.rerf_result)

    def _export_rerf(self) -> None:
        if self.rerf_result is None:
            return
        fmt = self._project.printer.export_format or "goo"
        exporter = self._registry.get(fmt) if self._registry.has(fmt) else self._registry.get("goo")
        ext = exporter.info.extension or ".zip"
        path, _ = QFileDialog.getSaveFileName(
            self,
            f"Экспорт R_E_R_F ({exporter.info.name})",
            f"R_E_R_F{ext}",
            f"{exporter.info.name} (*{ext});;Все файлы (*)",
        )
        if not path:
            return
        try:
            req = ExportRequest(
                slice_stack=self.rerf_result,
                printer=self._project.printer,
                resin=self._project.resin,
                settings=self.rerf_result.recommended_settings,
                output_path=Path(path),
                job_name="R_E_R_F",
            )
            self._registry.export(req, exporter_id=exporter.info.id)
        except Exception as exc:
            QMessageBox.warning(self, "Ошибка экспорта R_E_R_F", str(exc))


__all__ = [
    "ExportDialog",
    "HotkeysDialog",
    "PrinterManagerDialog",
    "RDCalibratorDialog",
    "SDCPDialog",
    "SettingsDialog",
]
