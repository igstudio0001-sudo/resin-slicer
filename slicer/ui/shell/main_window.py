"""Main Application Shell (`MainWindow`).

Integrates:
- Top MenuBar (`Файл`, `Правка`, `Вид`, `Инструменты`, `Принтер`, `Справка`)
- Top 5-Workspace Tab Bar (`Подготовка` | `Ремонт` | `Поддержки` | `Анализ` | `Нарезка`) +
  Contextual Ribbon mapped to canonical tool IDs with graceful `ToolRegistry` integration
- Multi-Plate Tab Bar (`Стол 1`, `Стол 2`, `+`, object count & out-of-bed warning dot,
  right-click Rename / Duplicate / Delete)
- Left 48px Tool Rail (`Select Q`, `Move W`, `Rotate E`, `Scale R`, `Mirror`, `Lay Flat`,
  `Drop to Bed`, `Camera Presets`)
- Center Viewport Split Stack (`GPUViewport` + `LayerPreviewPanel` + `LayerScrubber` with
  toggleable `3D Clipped` / `2D Pixel Editor` / `Split View` in Slice mode, live Z-clip,
  slice overlay sync, and 2D pixel edit write-back into `SliceStack`)
- Bottom View & Status Bar (ViewMode `SegmentedControl`, support eye toggle, transparency
  slider, live `ProcessBar`, `EngineDispatcher.backend_name` badge)
- Right Resizable `QSplitter` Dock (`SceneTreePanel` top, `QStackedWidget` switching
  between `TransformPanel` and `ToolHost` with Back arrow, plus pinned `SlicePanel` CTA)
- Full `.rproj` open/save, drag-and-drop `.stl`/`.obj`/`.3mf`/`.rproj`, undoable
  commands, and async slicing via `JobManager` (`JobLane.SLICE`).
"""
from __future__ import annotations

import contextlib
import copy
import threading
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Any

import numpy as np
import trimesh
from PySide6.QtCore import QEventLoop, QPoint, QSize, Qt, QTimer, Signal
from PySide6.QtGui import QAction, QColor, QDragEnterEvent, QDropEvent, QImage, QKeySequence
from PySide6.QtWidgets import (
    QApplication,
    QFileDialog,
    QFrame,
    QHBoxLayout,
    QInputDialog,
    QLabel,
    QMainWindow,
    QMenu,
    QMessageBox,
    QPushButton,
    QScrollArea,
    QSlider,
    QSplitter,
    QStackedWidget,
    QTabBar,
    QToolButton,
    QVBoxLayout,
    QWidget,
)

from slicer.algorithms.mesh_files import load_mesh
from slicer.engine.contracts import (
    HoleSpec,
    InfillSpec,
    JobHandle,
    JobLane,
    SliceInput,
    SliceOpts,
    SliceResult,
    hole_specs,
)
from slicer.engine.dispatcher import EngineDispatcher
from slicer.engine.jobs import JobManager
from slicer.exporters.pwmb_reader import load_pwmb
from slicer.exporters.rd_calibrator import RERFPlateResult
from slicer.exporters.registry import ExporterRegistry, default_registry
from slicer.engine.slice_state import plate_signature, refresh_exposures, slice_is_fresh
from slicer.model.contracts import (
    EstimateInfo,
    ModifierKind,
    SupportGraph,
    SupportNodeKind,
    SupportProfile,
    Transform,
)
from slicer.model.profiles import ProfileStore
from slicer.model.project_io import load_project, read_project_manifest, save_project
from slicer.model.scene import BuildPlate, ModelNode, Project, keeps_supports
from slicer.model.slice_data import SliceStack, encode_layer_image
from slicer.model.undo import (
    RenameNodeCommand,
    AddNodeCommand,
    CommandStack,
    CompositeCommand,
    RemoveNodeCommand,
    SupportsCommand,
    TransformCommand,
)
from slicer.ui.common.i18n import get_language, set_language, tr_ru
from slicer.ui.common.icons import icon as load_icon
from slicer.ui.common.saving import DROP_EXTS as _DROP_EXTS
from slicer.ui.common.saving import MESH_EXTS as _MESH_EXTS
from slicer.ui.common.saving import carved_note
from slicer.ui.common.saving import file_stem as _file_stem
from slicer.ui.common.theme import TOKENS, mono_font, ui_font
from slicer.ui.common.widgets import (
    ProcessBar,
    RailButton,
    RibbonButton,
    SegmentedControl,
    ToastBanner,
)
from slicer.ui.panels.layer_preview import LayerPreviewPanel, LayerScrubber
from slicer.ui.panels.scene_tree import SceneTreePanel
from slicer.ui.panels.slice_panel import SlicePanel
from slicer.ui.panels.transform_panel import TransformPanel
from slicer.ui.shell.actions import ActionRegistry
from slicer.ui.shell.app_state import AppState
from slicer.ui.shell.autosave import AutoSaver
from slicer.ui.tools.supports._common import hole_note
from slicer.ui.shell.dialogs import (
    HotkeysDialog,
    ExportDialog,
    PrinterManagerDialog,
    RDCalibratorDialog,
    SDCPDialog,
    SettingsDialog,
)
from slicer.ui.tools.repair.quad_obj import export_quad_obj
from slicer.ui.tools.tool_base import ToolBase, ToolContext, ToolHost
from slicer.ui.viewport.interface import (
    CameraPreset,
    GizmoMode,
    PickKind,
    PickResult,
    ViewMode,
)
from slicer.ui.viewport.mesh_gpu import _build_mesh_gpu_data
from slicer.ui.viewport.widget import GPUViewport

_RECENT_ICONS = {".rproj": "save_project", ".pwmb": "slice"}
_AUTOSAVE_CHOICES = ((0, "Выключено"), (1, "Каждую минуту"), (3, "Каждые 3 минуты"), (10, "Каждые 10 минут"))
SOURCE_URL = "https://github.com/igstudio0001-sudo/resin-slicer"

WORKSPACE_MODES: tuple[tuple[str, str], ...] = (
    ("prepare", "Подготовка"),
    ("repair", "Ремонт"),
    ("support", "Поддержки"),
    ("analyze", "Анализ"),
    ("slice", "Нарезка"),
)


def _qimage_to_rgb_array(img: QImage) -> np.ndarray:
    """Convert a Qt `QImage` into a contiguous `(H, W, 3)` uint8 RGB NumPy array."""
    rgb = img.convertToFormat(QImage.Format.Format_RGB888)
    w, h = rgb.width(), rgb.height()
    if w <= 0 or h <= 0:
        return np.zeros((16, 16, 3), dtype=np.uint8)
    ptr = rgb.constBits()
    bpl = rgb.bytesPerLine()
    buf = np.frombuffer(ptr, dtype=np.uint8, count=h * bpl).reshape((h, bpl))
    # Именно копия: память `rgb` освобождается при выходе из функции
    return buf[:, : w * 3].reshape((h, w, 3)).copy()


def _load_model_node(path: Path) -> tuple[ModelNode, Any]:
    """Прочитать файл и заранее посчитать всё тяжёлое. Окна не касается — можно из потока."""
    mesh = load_mesh(path)
    node = ModelNode(name=path.stem, source_mesh=mesh, source_path=str(path))
    node.estimate_volume_mm3()  # trimesh запоминает объём, и окно потом берёт его готовым
    return node, _build_mesh_gpu_data(node.mesh_sha256, mesh)


def _build_slice_inputs_for_plate(
    plate: BuildPlate,
    engine: EngineDispatcher,
    support_profile,
    deferred_supports: list[tuple[str, SupportGraph]] | None = None,
) -> list[SliceInput]:
    """Convert visible `ModelNode`s (and their modifiers & supports) into `SliceInput`s.

    С `deferred_supports` сетка опор не строится (это до секунды), а их копии складываются туда.
    """
    inputs: list[SliceInput] = []
    for node in plate.nodes:
        if not node.visible:
            continue
        placed = node.placed_mesh()
        verts = np.ascontiguousarray(placed.vertices, dtype=np.float32)
        faces = np.ascontiguousarray(placed.faces, dtype=np.uint32)
        if len(faces) == 0:
            continue

        hollow_wall = 0.0
        hollow_mode: Any = "none"
        hollow_voxel, hollow_keep_main = 0.25, False
        hollow_mods = node.active_modifiers(ModifierKind.HOLLOW)
        if hollow_mods:
            hm = hollow_mods[-1]
            hollow_wall = float(hm.params.get("wall_mm", hm.params.get("thickness", 2.0)))
            raw_m = str(hm.params.get("mode", "inner"))
            hollow_mode = raw_m if raw_m in ("inner", "outer", "bottom_through") else "inner"
            hollow_voxel = float(hm.params.get("voxel_mm", 0.25))
            hollow_keep_main = bool(hm.params.get("keep_main_cavity", False))

        infill_spec: InfillSpec | None = None
        infill_mods = node.active_modifiers(ModifierKind.INFILL)
        if infill_mods:
            im = infill_mods[-1]
            pat = str(im.params.get("pattern", "none"))
            if pat in ("grid", "hive", "scaffold"):
                infill_spec = InfillSpec(
                    pattern=pat,  # type: ignore[arg-type]
                    density_pct=float(im.params.get("density_pct", 20.0)),
                    wall_mm=float(im.params.get("wall_mm", 0.8)),
                    cell_mm=float(im.params.get("cell_mm", 4.0)),
                    angle_deg=float(im.params.get("angle_deg", 0.0)),
                )

        holes = hole_specs(node)

        inputs.append(
            SliceInput(
                node_id=node.node_id,
                verts=verts,
                faces=faces,
                consistent_winding=bool(placed.is_winding_consistent),
                is_support=False,
                hollow_wall_mm=hollow_wall,
                hollow_mode=hollow_mode,
                hollow_voxel_mm=hollow_voxel,
                hollow_keep_main=hollow_keep_main,
                infill=infill_spec,
                holes=holes,
            )
        )

        # Include support geometry if present
        if not node.supports.is_empty() and deferred_supports is not None:
            deferred_supports.append((node.node_id, copy.deepcopy(node.supports)))
        elif not node.supports.is_empty():
            sv, sf = engine.build_support_mesh(node.supports, support_profile)
            if len(sf) > 0:
                inputs.append(
                    SliceInput(
                        node_id=f"{node.node_id}__supports",
                        verts=sv,
                        faces=sf,
                        consistent_winding=True,
                        is_support=True,
                    )
                )
    return inputs


@dataclass
class _SupportJob:
    """Что нужно, чтобы перестроить опоры одной модели в фоне."""

    plate_id: str
    node: ModelNode
    key: tuple
    graph: SupportGraph
    verts: np.ndarray
    faces: np.ndarray
    delta: np.ndarray
    profile: SupportProfile
    auto: bool  # есть авто-опоры: их нужно добирать
    holes: list[HoleSpec]
    only_holes: bool  # модель на месте, изменились только отверстия
    spots: list[tuple[tuple[float, float, float], float]]  # где отверстия были: (точка на столе, радиус)


def _recheck_holes(engine: Any, job: _SupportJob, progress_cb: Any, cancel_flag: Any) -> tuple[SupportGraph, dict[str, int]]:
    """Отверстие просверлили или убрали: трогаем только опоры рядом с ним."""
    graph, added = job.graph, 0
    if job.spots and job.auto:
        graph, added = engine.fill_near(
            job.verts, job.faces, graph, job.spots, job.profile, progress_cb=progress_cb, cancel_flag=cancel_flag
        )
    graph, info = engine.clear_holes(job.verts, job.faces, graph, job.holes, job.profile)
    return graph, {**info, "added": added}


def _support_note(name: str, info: dict[str, int]) -> str:
    if "kept" not in info:  # менялись только опоры у отверстий
        added = f" · добавлено на месте отверстия: {info['added']}" if info["added"] else ""
        return name + added + hole_note(info)
    text = f"{name}: {info['kept'] + info['added']} шт."
    if info["added"]:
        text += f", добавлено {info['added']}"
    gone = info["removed"] - info["dup"]
    if gone:
        by_hand = f", из них ручных {info['removed_manual']}" if info["removed_manual"] else ""
        text += f", убрано {gone} (смотрят вверх или нет места{by_hand})"
    if info["dup"]:
        text += f", слилось {info['dup']}"
    return text + hole_note(info)


def _slice_stack_to_result(stack: SliceStack, fallback_lh: float = 0.05) -> SliceResult:
    """Adapt a `SliceStack` into a `SliceResult` for `LayerPreviewPanel`."""
    lh = stack.layer_heights_mm[0] if stack.layer_heights_mm else fallback_lh
    return SliceResult(
        layers=stack.layers,
        res_xy=stack.res_xy,
        pixel_mm=stack.pixel_mm,
        crop=stack.crop,
        layer_height_mm=float(lh),
        z_heights_mm=stack.z_heights_mm,
        islands=stack.islands,
        suction_cups=stack.suction_cups,
        estimate=stack.estimate,
        backend=stack.backend,
    )


class _SnugTabBar(QTabBar):
    """Не бережёт место под стрелки прокрутки, пока они не нужны: иначе «+» стоял далеко от вкладки."""

    def minimumSizeHint(self) -> QSize:
        return QSize(60, super().minimumSizeHint().height())


class _PlateTabBar(QFrame):
    """Multi-plate tab bar above the viewport (`Стол 1`, `Стол 2`, `+`, right-click menu)."""

    plate_selected = Signal(str)
    add_plate_requested = Signal()
    rename_plate_requested = Signal(str)
    duplicate_plate_requested = Signal(str)
    delete_plate_requested = Signal(str)

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.setObjectName("PlateTabBar")
        self.setFixedHeight(30)
        self.setStyleSheet(
            f"#PlateTabBar {{"
            f" background-color: {TOKENS['bg.panel']};"
            f" border-bottom: 1px solid {TOKENS['border.subtle']};"
            f"}}"
        )
        self._syncing = False
        self._plate_ids: list[str] = []

        layout = QHBoxLayout(self)
        layout.setContentsMargins(6, 2, 6, 0)
        layout.setSpacing(4)

        self.tab_bar = _SnugTabBar(self)
        self.tab_bar.setExpanding(False)
        self.tab_bar.setMovable(False)
        self.tab_bar.setDrawBase(False)
        self.tab_bar.setContextMenuPolicy(Qt.ContextMenuPolicy.CustomContextMenu)
        self.tab_bar.customContextMenuRequested.connect(self._on_context_menu)
        self.tab_bar.currentChanged.connect(self._on_tab_changed)

        self.add_btn = QToolButton(self)
        self.add_btn.setIcon(load_icon("plus", TOKENS["accent.primary"], size=14))
        self.add_btn.setFixedSize(24, 24)
        self.add_btn.setToolTip(tr_ru("plate.add"))
        self.add_btn.setCursor(Qt.CursorShape.PointingHandCursor)
        self.add_btn.clicked.connect(self.add_plate_requested.emit)

        layout.addWidget(self.tab_bar, 0)
        layout.addWidget(self.add_btn, 0)
        layout.addStretch(1)

    def sync_project(self, project: Project) -> None:
        self._syncing = True
        try:
            while self.tab_bar.count():
                self.tab_bar.removeTab(0)
            self._plate_ids.clear()

            active_idx = 0
            for idx, plate in enumerate(project.plates):
                oob = bool(plate.out_of_bounds_ids(project.printer))
                dot = " ●" if oob else ""
                label = f"{plate.name} ({len(plate.nodes)}){dot}"
                self.tab_bar.addTab(label)
                if oob:
                    self.tab_bar.setTabTextColor(idx, QColor(TOKENS["status.danger"]))
                    self.tab_bar.setTabToolTip(idx, f"{plate.name} — есть модели за пределами стола!")
                else:
                    self.tab_bar.setTabToolTip(idx, f"{plate.name} ({len(plate.nodes)} мод.)")
                self._plate_ids.append(plate.plate_id)
                if plate.plate_id == project.active_plate_id:
                    active_idx = idx
            if self.tab_bar.count() > 0:
                self.tab_bar.setCurrentIndex(active_idx)
        finally:
            self._syncing = False

    def _on_tab_changed(self, idx: int) -> None:
        if self._syncing or not (0 <= idx < len(self._plate_ids)):
            return
        self.plate_selected.emit(self._plate_ids[idx])

    def _on_context_menu(self, pos: QPoint) -> None:
        idx = self.tab_bar.tabAt(pos)
        if not (0 <= idx < len(self._plate_ids)):
            return
        pid = self._plate_ids[idx]
        menu = QMenu(self)
        act_ren = QAction("Переименовать стол...", menu)
        act_ren.triggered.connect(lambda: self.rename_plate_requested.emit(pid))
        act_dup = QAction("Дублировать стол", menu)
        act_dup.triggered.connect(lambda: self.duplicate_plate_requested.emit(pid))
        act_del = QAction("Удалить стол", menu)
        act_del.setEnabled(len(self._plate_ids) > 1)
        act_del.triggered.connect(lambda: self.delete_plate_requested.emit(pid))
        menu.addAction(act_ren)
        menu.addAction(act_dup)
        menu.addSeparator()
        menu.addAction(act_del)
        menu.exec(self.tab_bar.mapToGlobal(pos))


class MainWindow(QMainWindow):
    """Application Shell."""

    workspace_changed = Signal(str)

    def __init__(
        self,
        *,
        project: Project | None = None,
        profile_store: ProfileStore | None = None,
        engine: EngineDispatcher | None = None,
        job_manager: JobManager | None = None,
        exporter_registry: ExporterRegistry | None = None,
        state: AppState | None = None,
        parent: QWidget | None = None,
    ) -> None:
        super().__init__(parent)
        self.setWindowTitle("Resin Slicer v2")
        self.resize(1440, 900)
        self.setAcceptDrops(True)

        self.state = state if state is not None else AppState()
        folder = self.state.path.parent / "autosave" if self.state.path is not None else None
        minutes = self.state.get("autosave_min", 3)
        self.autosaver = AutoSaver(self, folder, minutes if isinstance(minutes, int) else 3)

        # Core services
        self.profile_store = profile_store if profile_store is not None else ProfileStore()
        if project is None:
            self.project = Project(
                name="Новый проект",
                printer=self.profile_store.default_printer(),
                resin=self.profile_store.default_resin(),
                settings=self.profile_store.default_print_settings(),
                support_profile=self.profile_store.default_support_profile(),
                plates=[BuildPlate(plate_id="plate_1", name="Стол 1")],
                active_plate_id="plate_1",
            )
        else:
            self.project = project

        self.engine = engine if engine is not None else EngineDispatcher()
        self.job_manager = job_manager if job_manager is not None else JobManager(self)
        self.exporter_registry = exporter_registry if exporter_registry is not None else default_registry()
        self._space_before_tool: tuple[list[int], bool] | None = None
        self._loading = False
        self._load_queue: list[str] = []
        self._clipboard: list[ModelNode] = []  # снимки скопированных моделей
        self.undo_stack = CommandStack(max_steps=200, on_change=self._on_undo_stack_changed)

        self._workspace_mode: str = "prepare"
        self._slice_view_mode: str = "split"  # "3d" | "2d" | "split"
        self._slice_handle: JobHandle | None = None
        # Опоры повёрнутых моделей перестраиваются сами: в фоне, чуть позже последнего поворота
        self._sup_timer = QTimer(self)
        self._sup_timer.setSingleShot(True)
        self._sup_timer.setInterval(350)
        self._sup_timer.timeout.connect(self._rebuild_supports)
        self._sup_handle: JobHandle | None = None
        self._sup_key: tuple = ()
        self._slice_after_supports = ""  # платформа, которую нарежем, когда опоры будут готовы
        self._last_exported_file: str = ""
        self._last_export_state: tuple | None = None
        self._ribbon_buttons: dict[str, RibbonButton] = {}
        self._tool_registry: Any = None
        self._tool_registry_loaded: bool = False
        self._syncing_scrubber: bool = False

        # Action registry
        self.actions = ActionRegistry(self)
        self._register_actions()
        self._build_menubar()
        self._build_ui()
        self._init_tool_context_and_registry()

        # Bind context-aware shortcuts
        self.actions.bind_context(
            tool_host=self.tool_host,
            layer_canvas=self.layer_preview.canvas,
            viewport=self.viewport,
        )
        self.actions.install_on(self)
        self.actions.install_on(self.scene_tree.tree)  # список сам забирает буквы и Ctrl+C

        # Wire signals
        self._connect_project_signals(self.project)
        self._connect_viewport_signals()
        self._sync_all_from_project()
        self._update_window_title()

    # ------------------------------------------------------------------
    # Actions & MenuBar
    # ------------------------------------------------------------------

    def _register_actions(self) -> None:
        reg = self.actions
        reg.register("file.open", "Открыть модель / проект...", self.open_file_dialog, shortcut="Ctrl+O", icon_name="open")
        reg.register("file.open_project", "Открыть проект (.rproj)...", self.open_project_dialog, icon_name="open")
        reg.register("file.save", "Сохранить проект", self.save_project_action, shortcut="Ctrl+S", icon_name="save_project")
        reg.register("file.save_as", "Сохранить проект как...", self.save_project_as_dialog, shortcut="Ctrl+Shift+S", icon_name="save")
        reg.register("file.open_slice", "Открыть готовый слайс (.pwmb)...", self.open_slice_dialog, icon_name="slice")
        reg.register("file.save_stl", "Сохранить стол как STL...", self.export_plate_stl, icon_name="export")
        reg.register("file.screenshot", "Снимок 3D-вида...", self.save_screenshot, icon_name="camera")
        reg.register("file.export", "Экспорт слайса...", self.open_export_dialog, icon_name="export")
        reg.register("file.exit", "Выход", self.close)

        reg.register("edit.undo", "Отменить", self.undo_action, shortcut="Ctrl+Z", icon_name="undo")
        reg.register("edit.redo", "Повторить", self.redo_action, shortcut="Ctrl+Y", icon_name="redo")
        reg.register("edit.copy", "Копировать", self.copy_selected, shortcut="Ctrl+C", icon_name="copy")
        reg.register("edit.cut", "Вырезать", self.cut_selected, shortcut="Ctrl+X")
        reg.register("edit.paste", "Вставить", self.paste_models, shortcut="Ctrl+V")
        reg.register("edit.duplicate", "Дублировать", self.duplicate_selected, shortcut="Ctrl+D", icon_name="plate_add")
        reg.register("edit.rename", "Переименовать модель...", self.rename_selected, shortcut="F2")
        reg.register("edit.delete", "Удалить", self.delete_selected, shortcut="Delete", icon_name="delete")
        reg.register("edit.select_all", "Выбрать всё", self.select_all_nodes, shortcut="Ctrl+A", icon_name="select")

        reg.register("gizmo.select", "Выбор", lambda: self.set_gizmo_mode(GizmoMode.NONE), shortcut="Q", icon_name="select")
        reg.register("gizmo.move", "Перемещение", lambda: self.set_gizmo_mode(GizmoMode.MOVE), shortcut="W", icon_name="move")
        reg.register("gizmo.rotate", "Поворот", lambda: self.set_gizmo_mode(GizmoMode.ROTATE), shortcut="E", icon_name="rotate")
        reg.register("gizmo.scale", "Масштаб", lambda: self.set_gizmo_mode(GizmoMode.SCALE), shortcut="R", icon_name="scale")

        reg.register("view.fit", "Вместить всё", lambda: self.viewport.fit_view(), shortcut="F", icon_name="fit")
        reg.register("view.reset_camera", "Сброс камеры (ISO)", lambda: self.viewport.set_camera_preset(CameraPreset.ISO), shortcut="Home", icon_name="home")
        for preset, title, keys in (
            (CameraPreset.FRONT, "Спереди", "1"),
            (CameraPreset.BACK, "Сзади", "Ctrl+1"),
            (CameraPreset.LEFT, "Слева", "Ctrl+3"),
            (CameraPreset.RIGHT, "Справа", "3"),
            (CameraPreset.TOP, "Сверху", "7"),
            (CameraPreset.BOTTOM, "Снизу", "Ctrl+7"),
        ):
            reg.register(
                f"view.{preset.value}", title, lambda p=preset: self.viewport.set_camera_preset(p), shortcut=keys
            )
        reg.register("view.toggle_ortho", "Орто / Перспектива", self.toggle_ortho, shortcut="O", icon_name="ortho", checkable=True)
        for name, title, keys, step in (
            ("up", "Слой выше", "Up", 1), ("down", "Слой ниже", "Down", -1),
            ("up10", "На 10 слоёв выше", "PgUp", 10), ("down10", "На 10 слоёв ниже", "PgDown", -10),
        ):
            reg.register(f"layer.{name}", title, lambda d=step: self.step_layer(d), shortcut=keys)
        reg.register("help.hotkeys", "Горячие клавиши...", self.show_hotkeys, shortcut="F1", icon_name="info")
        reg.register("nav.escape", "Отмена / Сброс", self.handle_escape, shortcut="Esc")

        reg.register("tools.calibrator", "Калибратор R&D / R_E_R_F...", self.open_rd_calibrator_dialog, icon_name="calibrator")
        reg.register("tools.sdcp", "Отправка по сети (SDCP)...", self.open_sdcp_dialog, icon_name="lan_send")
        reg.register("printer.manager", "Менеджер принтеров...", self.open_printer_manager_dialog, icon_name="settings")
        reg.register("printer.settings", "Настройки печати...", self.open_settings_dialog, icon_name="support_profiles")

    def _build_menubar(self) -> None:
        mb = self.menuBar()

        # Файл
        m_file = mb.addMenu(tr_ru("menu.file"))
        m_file.addAction(self.actions.get("file.open"))
        m_file.addAction(self.actions.get("file.open_project"))
        self._recent_menu = m_file.addMenu(load_icon("history", size=16), "Недавние файлы")
        self._recent_menu.aboutToShow.connect(self._fill_recent_menu)
        m_file.addAction(self.actions.get("file.open_slice"))
        m_file.addSeparator()
        m_file.addAction(self.actions.get("file.save"))
        m_file.addAction(self.actions.get("file.save_as"))
        self._autosave_menu = m_file.addMenu("Автосохранение")
        for minutes, title in _AUTOSAVE_CHOICES:
            act = self._autosave_menu.addAction(title)
            act.setCheckable(True)
            act.setData(minutes)
            act.triggered.connect(lambda _=False, v=minutes: self.set_autosave_minutes(v))
        self._sync_autosave_menu()
        m_file.addSeparator()
        m_file.addAction(self.actions.get("file.save_stl"))
        m_file.addAction(self.actions.get("file.screenshot"))
        m_file.addSeparator()
        m_file.addAction(self.actions.get("file.export"))
        m_file.addSeparator()
        m_file.addAction(self.actions.get("file.exit"))

        # Правка
        m_edit = mb.addMenu(tr_ru("menu.edit"))
        m_edit.addAction(self.actions.get("edit.undo"))
        m_edit.addAction(self.actions.get("edit.redo"))
        m_edit.addSeparator()
        for name in ("copy", "cut", "paste", "duplicate"):
            m_edit.addAction(self.actions.get(f"edit.{name}"))
        m_edit.addSeparator()
        for name in ("rename", "delete", "select_all"):
            m_edit.addAction(self.actions.get(f"edit.{name}"))

        # Вид
        m_view = mb.addMenu(tr_ru("menu.view"))
        vm_menu = m_view.addMenu("Режим отображения")
        for vm, title in (
            (ViewMode.SOLID, "Сплошной (Solid)"),
            (ViewMode.XRAY, "Рентген (X-Ray)"),
            (ViewMode.CAVITY, "Полости (Cavity)"),
            (ViewMode.WIREFRAME, "Сетка (Wireframe)"),
            (ViewMode.OVERHANG, "Нависания (Overhangs)"),
        ):
            act = QAction(title, vm_menu)
            act.triggered.connect(lambda _=False, mode=vm: self.set_view_mode(mode))
            vm_menu.addAction(act)

        side_menu = m_view.addMenu("Смотреть")
        for name in ("front", "back", "left", "right", "top", "bottom"):
            side_menu.addAction(self.actions.get(f"view.{name}"))
        m_view.addAction(self.actions.get("view.toggle_ortho"))
        m_view.addAction(self.actions.get("view.fit"))
        m_view.addAction(self.actions.get("view.reset_camera"))
        m_view.addSeparator()

        self._act_show_supports = QAction("Показать поддержки", m_view)
        self._act_show_supports.setCheckable(True)
        self._act_show_supports.setChecked(True)
        self._act_show_supports.toggled.connect(self.set_supports_visible)
        m_view.addAction(self._act_show_supports)

        op_menu = m_view.addMenu("Прозрачность модели")
        for pct in (100, 75, 50, 25):
            act = QAction(f"Непрозрачность {pct}%", op_menu)
            act.triggered.connect(lambda _=False, v=pct: self.opacity_slider.setValue(v))
            op_menu.addAction(act)

        m_view.addSeparator()
        lang_menu = m_view.addMenu("Язык / Language")
        act_ru = QAction("Русский (RU)", lang_menu)
        act_ru.triggered.connect(lambda: self._switch_language("ru"))
        act_en = QAction("English (EN)", lang_menu)
        act_en.triggered.connect(lambda: self._switch_language("en"))
        lang_menu.addAction(act_ru)
        lang_menu.addAction(act_en)

        # Инструменты
        m_tools = mb.addMenu(tr_ru("menu.tools"))
        m_tools.addAction(self.actions.get("tools.calibrator"))
        m_tools.addAction(self.actions.get("tools.sdcp"))

        # Принтер
        m_printer = mb.addMenu(tr_ru("menu.printer"))
        m_printer.addAction(self.actions.get("printer.manager"))
        m_printer.addAction(self.actions.get("printer.settings"))

        # Справка
        m_help = mb.addMenu(tr_ru("menu.help"))
        m_help.addAction(self.actions.get("help.hotkeys"))
        act_about = QAction("О программе Resin Slicer v2", m_help)
        act_about.triggered.connect(self._show_about)
        m_help.addAction(act_about)

    # ------------------------------------------------------------------
    # Main Shell Layout Assembly
    # ------------------------------------------------------------------

    def _build_ui(self) -> None:
        central = QWidget(self)
        central.setProperty("surface", "window")
        self.setCentralWidget(central)

        root = QVBoxLayout(central)
        root.setContentsMargins(0, 0, 0, 0)
        root.setSpacing(0)

        # 1. Top Workspace Tab Strip (height 34px)
        top_bar = QFrame(central)
        top_bar.setObjectName("WorkspaceTopBar")
        top_bar.setFixedHeight(34)
        top_bar.setStyleSheet(
            f"#WorkspaceTopBar {{"
            f" background-color: {TOKENS['bg.panel']};"
            f" border-bottom: 1px solid {TOKENS['border.subtle']};"
            f"}}"
        )
        tb_layout = QHBoxLayout(top_bar)
        tb_layout.setContentsMargins(8, 2, 8, 0)
        tb_layout.setSpacing(6)

        # Quick file/undo controls on left
        self.btn_open_quick = QToolButton(top_bar)
        self.btn_open_quick.setIcon(load_icon("open", size=16))
        self.btn_open_quick.setFixedSize(28, 26)
        self.btn_open_quick.setToolTip("Открыть модель / проект (Ctrl+O)")
        self.btn_open_quick.clicked.connect(self.open_file_dialog)

        self.btn_save_quick = QToolButton(top_bar)
        self.btn_save_quick.setIcon(load_icon("save_project", size=16))
        self.btn_save_quick.setFixedSize(28, 26)
        self.btn_save_quick.setToolTip("Сохранить проект .rproj (Ctrl+S)")
        self.btn_save_quick.clicked.connect(self.save_project_action)

        self.btn_undo_quick = QToolButton(top_bar)
        self.btn_undo_quick.setIcon(load_icon("undo", size=16))
        self.btn_undo_quick.setFixedSize(28, 26)
        self.btn_undo_quick.setToolTip("Отменить (Ctrl+Z)")
        self.btn_undo_quick.setEnabled(False)
        self.btn_undo_quick.clicked.connect(self.undo_action)

        self.btn_redo_quick = QToolButton(top_bar)
        self.btn_redo_quick.setIcon(load_icon("redo", size=16))
        self.btn_redo_quick.setFixedSize(28, 26)
        self.btn_redo_quick.setToolTip("Повторить (Ctrl+Y)")
        self.btn_redo_quick.setEnabled(False)
        self.btn_redo_quick.clicked.connect(self.redo_action)

        tb_layout.addWidget(self.btn_open_quick)
        tb_layout.addWidget(self.btn_save_quick)
        tb_layout.addWidget(self.btn_undo_quick)
        tb_layout.addWidget(self.btn_redo_quick)
        tb_layout.addSpacing(8)

        # 5 Workspace Mode Tabs
        self.workspace_tabs = QTabBar(top_bar)
        self.workspace_tabs.setDrawBase(False)
        self.workspace_tabs.setExpanding(False)
        for _key, title in WORKSPACE_MODES:
            self.workspace_tabs.addTab(title)
        self.workspace_tabs.currentChanged.connect(self._on_workspace_tab_changed)
        self.workspace_tabs.currentChanged.connect(self.workspace_tabs.updateGeometry)  # подпись открытой вкладки жирная, она шире
        tb_layout.addWidget(self.workspace_tabs, 0)
        tb_layout.addStretch(1)

        # Quick Printer / Settings / R&D shortcuts on right
        self.btn_calibrator_quick = QToolButton(top_bar)
        self.btn_calibrator_quick.setIcon(load_icon("calibrator", size=16))
        self.btn_calibrator_quick.setFixedSize(28, 26)
        self.btn_calibrator_quick.setToolTip("Калибратор R&D / R_E_R_F")
        self.btn_calibrator_quick.clicked.connect(self.open_rd_calibrator_dialog)

        self.btn_settings_quick = QToolButton(top_bar)
        self.btn_settings_quick.setIcon(load_icon("settings", size=16))
        self.btn_settings_quick.setFixedSize(28, 26)
        self.btn_settings_quick.setToolTip("Настройки печати")
        self.btn_settings_quick.clicked.connect(self.open_settings_dialog)

        tb_layout.addWidget(self.btn_calibrator_quick)
        tb_layout.addWidget(self.btn_settings_quick)
        root.addWidget(top_bar)

        # 2. Contextual Ribbon (height 52px)
        self._ribbon_frame = QFrame(central)
        self._ribbon_frame.setObjectName("ContextualRibbon")
        self._ribbon_frame.setFixedHeight(52)
        self._ribbon_frame.setStyleSheet(
            f"#ContextualRibbon {{"
            f" background-color: {TOKENS['bg.panel']};"
            f" border-bottom: 1px solid {TOKENS['border.subtle']};"
            f"}}"
        )
        rf_layout = QHBoxLayout(self._ribbon_frame)
        rf_layout.setContentsMargins(6, 2, 6, 2)
        rf_layout.setSpacing(0)

        self.ribbon_stack = QStackedWidget(self._ribbon_frame)
        self._build_ribbon_pages()
        rf_layout.addWidget(self.ribbon_stack, 1)
        root.addWidget(self._ribbon_frame)

        # 3. Main Body: Left 48px Rail + Resizable Outer QSplitter (Center Workspace | Right Dock)
        body_row = QHBoxLayout()
        body_row.setContentsMargins(0, 0, 0, 0)
        body_row.setSpacing(0)

        self._left_rail = self._build_left_rail(central)
        body_row.addWidget(self._left_rail, 0)

        self.main_splitter = QSplitter(Qt.Orientation.Horizontal, central)
        self.main_splitter.setHandleWidth(3)

        # Center Column: Plate Tab Bar + Center Viewport/Layer Stack + Bottom View/Status Strip
        center_col = QWidget(self.main_splitter)
        cc_layout = QVBoxLayout(center_col)
        cc_layout.setContentsMargins(0, 0, 0, 0)
        cc_layout.setSpacing(0)

        self.plate_bar = _PlateTabBar(center_col)
        self.plate_bar.plate_selected.connect(self._on_plate_selected)
        self.plate_bar.add_plate_requested.connect(self.add_new_plate)
        self.plate_bar.rename_plate_requested.connect(self.rename_plate)
        self.plate_bar.duplicate_plate_requested.connect(self.duplicate_plate)
        self.plate_bar.delete_plate_requested.connect(self.delete_plate)
        cc_layout.addWidget(self.plate_bar)

        # Persistent Center Splitter holding GPUViewport + standalone 3D LayerScrubber + LayerPreviewPanel
        viewport_wrap = QWidget(center_col)
        vw_layout = QHBoxLayout(viewport_wrap)
        vw_layout.setContentsMargins(0, 0, 0, 0)
        vw_layout.setSpacing(0)

        self.center_splitter = QSplitter(Qt.Orientation.Horizontal, viewport_wrap)
        self.viewport = GPUViewport(
            self.center_splitter, jobs=self.job_manager, foot_d=lambda: self.project.support_profile.foot_d
        )
        self.viewport.setMinimumWidth(260)

        self.layer_preview = LayerPreviewPanel(self.center_splitter)
        self.layer_preview.setVisible(False)
        self.layer_preview.layer_changed.connect(self._on_layer_preview_layer_changed)
        self.layer_preview.pixels_edited.connect(self._on_layer_pixels_edited)

        self.center_splitter.addWidget(self.viewport)
        self.center_splitter.addWidget(self.layer_preview)
        self.center_splitter.setSizes([720, 480])

        # Standalone right-edge vertical scrubber used in 3D-Clipped Slice view
        self.clip_scrubber = LayerScrubber(viewport_wrap)
        self.clip_scrubber.setVisible(False)
        self.clip_scrubber.layer_changed.connect(self._on_clip_scrubber_changed)

        vw_layout.addWidget(self.center_splitter, 1)
        vw_layout.addWidget(self.clip_scrubber, 0)
        cc_layout.addWidget(viewport_wrap, 1)

        # Bottom View Bar (ViewMode segmented + Support eye + Transparency slider)
        cc_layout.addWidget(self._build_bottom_view_bar(center_col))

        # Right Dock (width ~320px, resizable via main_splitter)
        self.right_dock = self._build_right_dock(self.main_splitter)

        self.main_splitter.addWidget(center_col)
        self.main_splitter.addWidget(self.right_dock)
        self.main_splitter.setStretchFactor(0, 1)
        self.main_splitter.setStretchFactor(1, 0)
        self.main_splitter.setSizes([1100, 330])

        body_row.addWidget(self.main_splitter, 1)
        root.addLayout(body_row, 1)

        # 4. Bottom Status / ProcessBar Strip
        status_strip = QFrame(central)
        status_strip.setObjectName("BottomStatusStrip")
        status_strip.setFixedHeight(30)
        status_strip.setStyleSheet(
            f"#BottomStatusStrip {{"
            f" background-color: {TOKENS['bg.panel']};"
            f" border-top: 1px solid {TOKENS['border.subtle']};"
            f"}}"
        )
        st_layout = QHBoxLayout(status_strip)
        st_layout.setContentsMargins(6, 0, 10, 0)
        st_layout.setSpacing(8)

        self.process_bar = ProcessBar(parent=status_strip)
        self.process_bar.setStyleSheet("background: transparent; border: none;")
        self.process_bar.stage_clicked.connect(self._on_process_stage_clicked)

        self.status_msg_label = QLabel(tr_ru("status.ready"), status_strip)
        self.status_msg_label.setProperty("muted", True)
        self.status_msg_label.setProperty("dense", True)

        self.backend_badge = QLabel(self.engine.backend_name, status_strip)
        self.backend_badge.setFont(mono_font(8.0, bold=True))
        badge_bg = TOKENS["status.ok"] if self.engine.has_native_rust else TOKENS["bg.active"]
        badge_fg = TOKENS["text.on_accent"] if self.engine.has_native_rust else TOKENS["accent.hover"]
        self.backend_badge.setStyleSheet(
            f"background-color: {badge_bg}; color: {badge_fg};"
            f" border-radius: 4px; padding: 2px 7px;"
        )
        self.backend_badge.setToolTip("Активный вычислительный движок EngineDispatcher")

        st_layout.addWidget(self.process_bar, 0)
        st_layout.addWidget(self.status_msg_label, 1)
        st_layout.addWidget(self.backend_badge, 0)
        root.addWidget(status_strip)

        # Floating non-blocking ToastBanner overlay
        self.toast = ToastBanner(central)

    def _build_ribbon_pages(self) -> None:
        def _make_strip(items: list[tuple[str, str, str, Any, bool]]) -> QWidget:
            page = QWidget(self.ribbon_stack)
            lay = QHBoxLayout(page)
            lay.setContentsMargins(2, 1, 2, 1)
            lay.setSpacing(4)
            for key, icon_name, label, callback, checkable in items:
                btn = RibbonButton(icon_name, label, tooltip=label, checkable=checkable, parent=page)
                btn.clicked.connect(callback)
                lay.addWidget(btn)
                if key:
                    self._ribbon_buttons[key] = btn
            lay.addStretch(1)
            return page

        # 0: Подготовка (Prepare)
        self.ribbon_stack.addWidget(
            _make_strip(
                [
                    ("auto_orient", "auto_orient", "Авто-ориент.", lambda: self.activate_tool("auto_orient"), True),
                    ("copy_arrange", "arrange", "Копии / Авто", lambda: self.activate_tool("copy_arrange"), True),
                    ("hollow_infill", "hollow", "Полость", lambda: self.activate_tool("hollow_infill"), True),
                    ("drain_holes", "hole", "Отверстия", lambda: self.activate_tool("drain_holes"), True),
                    ("cut_connectors", "cut", "Разрез", lambda: self.activate_tool("cut_connectors"), True),
                    ("boolean", "boolean", "Булевы", lambda: self.activate_tool("boolean"), True),
                    ("text_tag", "text", "Текст 3D", lambda: self.activate_tool("text_tag"), True),
                    ("measure", "measure", "Линейка", lambda: self.activate_tool("measure"), True),
                ]
            )
        )

        # 1: Ремонт (Repair)
        self.ribbon_stack.addWidget(
            _make_strip(
                [
                    ("repair", "repair", "Анализ / Ремонт", lambda: self.activate_tool("repair"), True),
                    ("", "auto_repair", "Авто-ремонт", lambda: self.activate_tool("repair"), False),
                    ("", "remesh", "Quad Remesh", lambda: self.activate_tool("repair"), False),
                    ("", "fill_holes", "Закрыть дыры", lambda: self.activate_tool("repair"), False),
                    ("", "flip_normals", "Нормали", lambda: self.activate_tool("repair"), False),
                ]
            )
        )

        # 2: Поддержки (Support)
        self.ribbon_stack.addWidget(
            _make_strip(
                [
                    ("support_magic", "support_magic", "Магия", lambda: self.activate_tool("support_magic"), True),
                    ("support_auto", "support_auto", "Авто", lambda: self.activate_tool("support_auto"), True),
                    ("support_manual", "support_manual", "Вручную", lambda: self.activate_tool("support_manual"), True),
                    ("support_edit", "support_edit", "Правка", lambda: self.activate_tool("support_edit"), True),
                    ("support_batch", "support_batch", "Кисть", lambda: self.activate_tool("support_batch"), True),
                    ("support_mirror", "support_mirror", "Зеркало", lambda: self.activate_tool("support_mirror"), True),
                    ("support_raft", "support_raft", "Рафт", lambda: self.activate_tool("support_raft"), True),
                    ("support_brace", "support_brace", "Распорки", lambda: self.activate_tool("support_brace"), True),
                    ("support_tree", "support_tree", "Дерево", lambda: self.activate_tool("support_tree"), True),
                    ("support_center", "support_profiles", "Профили", lambda: self.activate_tool("support_center"), True),
                ]
            )
        )

        # 3: Анализ (Analyze)
        self.ribbon_stack.addWidget(
            _make_strip(
                [
                    ("overhangs", "overhang", "Нависания", lambda: self.activate_tool("overhangs"), True),
                    ("suction", "suction", "Присоски", lambda: self.activate_tool("suction"), True),
                    ("collision", "collision", "Коллизии", lambda: self.activate_tool("collision"), True),
                    ("islands", "islands", "Островки", lambda: self.activate_tool("islands"), True),
                ]
            )
        )

        # 4: Нарезка (Slice)
        slice_page = QWidget(self.ribbon_stack)
        sp_lay = QHBoxLayout(slice_page)
        sp_lay.setContentsMargins(4, 2, 4, 2)
        sp_lay.setSpacing(8)

        self.slice_view_seg = SegmentedControl(
            [
                ("3d", "3D Срез", "view_solid"),
                ("2d", "2D Пиксели", "brush"),
                ("split", "Раздельный", "split"),
            ],
            parent=slice_page,
        )
        self.slice_view_seg.set_current_key("split", emit=False)
        self.slice_view_seg.current_changed.connect(self.set_slice_view_mode)
        self.slice_view_seg.setMaximumWidth(310)
        sp_lay.addWidget(self.slice_view_seg)

        for icon_name, label, cb in (
            ("slice", "Нарезать", self.start_slice),
            ("export", "Экспорт", self.open_export_dialog),
            ("lan_send", "SDCP LAN", self.open_sdcp_dialog),
            ("calibrator", "R&D / R_E_R_F", self.open_rd_calibrator_dialog),
            ("islands", "Островки", lambda: self.activate_tool("islands")),
        ):
            b = RibbonButton(icon_name, label, tooltip=label, checkable=False, parent=slice_page)
            b.clicked.connect(cb)
            sp_lay.addWidget(b)
        sp_lay.addStretch(1)
        self.ribbon_stack.addWidget(slice_page)

    def _build_left_rail(self, parent: QWidget) -> QFrame:
        rail = QFrame(parent)
        rail.setObjectName("LeftToolRail")
        rail.setFixedWidth(48)
        rail.setStyleSheet(
            f"#LeftToolRail {{"
            f" background-color: {TOKENS['bg.panel']};"
            f" border-right: 1px solid {TOKENS['border.subtle']};"
            f"}}"
        )
        lay = QVBoxLayout(rail)
        lay.setContentsMargins(4, 6, 4, 6)
        lay.setSpacing(4)

        self.rail_select = RailButton("select", "Выбор", "Q", checkable=True, parent=rail)
        self.rail_move = RailButton("move", "Переместить", "W", checkable=True, parent=rail)
        self.rail_rotate = RailButton("rotate", "Повернуть", "E", checkable=True, parent=rail)
        self.rail_scale = RailButton("scale", "Масштаб", "R", checkable=True, parent=rail)
        self.rail_select.setChecked(True)

        self.rail_select.clicked.connect(lambda: self.set_gizmo_mode(GizmoMode.NONE))
        self.rail_move.clicked.connect(lambda: self.set_gizmo_mode(GizmoMode.MOVE))
        self.rail_rotate.clicked.connect(lambda: self.set_gizmo_mode(GizmoMode.ROTATE))
        self.rail_scale.clicked.connect(lambda: self.set_gizmo_mode(GizmoMode.SCALE))

        self.rail_mirror = RailButton("mirror", "Зеркало X", "", checkable=False, parent=rail)
        self.rail_mirror.clicked.connect(self._show_mirror_popup)

        self.rail_lay_flat = RailButton("lay_flat", "Положить на грань", "", checkable=False, parent=rail)
        self.rail_lay_flat.clicked.connect(lambda: self.activate_tool("lay_flat"))

        self.rail_drop = RailButton("drop_bed", "На стол (Z = 0)", "", checkable=False, parent=rail)
        self.rail_drop.clicked.connect(lambda: self.transform_panel.apply_drop_to_bed())

        self.rail_camera = RailButton("home", "Пресеты камеры", "", checkable=False, parent=rail)
        self.rail_camera.clicked.connect(self._show_camera_popup)

        for btn in (
            self.rail_select,
            self.rail_move,
            self.rail_rotate,
            self.rail_scale,
        ):
            lay.addWidget(btn)

        div = QFrame(rail)
        div.setFixedHeight(1)
        div.setStyleSheet(f"background-color: {TOKENS['border.subtle']};")
        lay.addWidget(div)

        for btn in (self.rail_mirror, self.rail_lay_flat, self.rail_drop):
            lay.addWidget(btn)

        lay.addStretch(1)
        lay.addWidget(self.rail_camera)
        return rail

    def _build_bottom_view_bar(self, parent: QWidget) -> QFrame:
        bar = QFrame(parent)
        bar.setObjectName("ViewportBottomBar")
        bar.setFixedHeight(34)
        bar.setStyleSheet(
            f"#ViewportBottomBar {{"
            f" background-color: {TOKENS['bg.panel']};"
            f" border-top: 1px solid {TOKENS['border.subtle']};"
            f"}}"
        )
        lay = QHBoxLayout(bar)
        lay.setContentsMargins(8, 3, 8, 3)
        lay.setSpacing(10)

        self.view_mode_seg = SegmentedControl(
            [
                (ViewMode.SOLID.value, tr_ru("view.solid"), "view_solid"),
                (ViewMode.XRAY.value, tr_ru("view.xray"), "view_xray"),
                (ViewMode.CAVITY.value, tr_ru("view.cavity"), "view_cavity"),
                (ViewMode.WIREFRAME.value, tr_ru("view.wire"), "view_wire"),
                (ViewMode.OVERHANG.value, tr_ru("view.overhang"), "overhang"),
            ],
            parent=bar,
        )
        self.view_mode_seg.setMaximumWidth(460)
        self.view_mode_seg.current_changed.connect(lambda k: self.set_view_mode(ViewMode(k)))
        lay.addWidget(self.view_mode_seg)

        # Support visibility eye toggle
        self.supports_eye_btn = QToolButton(bar)
        self.supports_eye_btn.setCheckable(True)
        self.supports_eye_btn.setChecked(True)
        self.supports_eye_btn.setFixedSize(28, 24)
        self.supports_eye_btn.setIcon(load_icon("eye", TOKENS["accent.hover"], size=16))
        self.supports_eye_btn.setToolTip("Показать / скрыть поддержки")
        self.supports_eye_btn.toggled.connect(self.set_supports_visible)
        lay.addWidget(self.supports_eye_btn)

        # Model transparency / opacity slider (0..100%)
        op_lbl = QLabel("Прозрачн.:", bar)
        op_lbl.setProperty("muted", True)
        op_lbl.setProperty("dense", True)
        self.opacity_slider = QSlider(Qt.Orientation.Horizontal, bar)
        self.opacity_slider.setRange(0, 100)
        self.opacity_slider.setValue(100)
        self.opacity_slider.setFixedWidth(100)
        self.opacity_slider.setToolTip("Непрозрачность моделей (0–100%)")
        self.opacity_slider.valueChanged.connect(self._on_opacity_changed)
        self.opacity_val_lbl = QLabel("100%", bar)
        self.opacity_val_lbl.setFont(mono_font(8.0))
        self.opacity_val_lbl.setFixedWidth(36)

        lay.addWidget(op_lbl)
        lay.addWidget(self.opacity_slider)
        lay.addWidget(self.opacity_val_lbl)
        lay.addStretch(1)
        return bar

    def _build_right_dock(self, parent: QWidget) -> QFrame:
        dock = QFrame(parent)
        dock.setObjectName("RightDock")
        dock.setMinimumWidth(280)
        dock.setMaximumWidth(520)
        dock.setStyleSheet(
            f"#RightDock {{"
            f" background-color: {TOKENS['bg.panel']};"
            f" border-left: 1px solid {TOKENS['border.subtle']};"
            f"}}"
        )
        root = QVBoxLayout(dock)
        root.setContentsMargins(0, 0, 0, 0)
        root.setSpacing(0)

        # Vertical resizable splitter: Top SceneTreePanel / Bottom (Transform OR ToolHost)
        self.right_splitter = QSplitter(Qt.Orientation.Vertical, dock)
        self.right_splitter.setHandleWidth(3)

        self.scene_tree = SceneTreePanel(self.project, self.right_splitter)
        self.scene_tree.copy_requested.connect(self.copy_nodes)
        self.scene_tree.paste_requested.connect(self.paste_models)
        self.scene_tree.rename_requested.connect(self.rename_node)
        self.scene_tree.split_requested.connect(self.split_model)
        self.scene_tree.merge_requested.connect(self.merge_models)
        self.scene_tree.duplicate_requested.connect(self.duplicate_nodes)
        self.scene_tree.delete_requested.connect(self.delete_nodes)
        self.scene_tree.move_to_plate_requested.connect(self.move_nodes_to_plate)
        self.scene_tree.export_mesh_requested.connect(self.export_selected_meshes)

        # Bottom stack: Page 0 = TransformPanel, Page 1 = ToolHost with Back arrow
        self.right_bottom_stack = QStackedWidget(self.right_splitter)

        tf_scroll = QScrollArea(self.right_bottom_stack)
        tf_scroll.setWidgetResizable(True)
        self.transform_panel = TransformPanel(self.project, self.undo_stack, tf_scroll)
        tf_scroll.setWidget(self.transform_panel)
        self.right_bottom_stack.addWidget(tf_scroll)

        tool_page = QWidget(self.right_bottom_stack)
        tp_lay = QVBoxLayout(tool_page)
        tp_lay.setContentsMargins(4, 4, 4, 4)
        tp_lay.setSpacing(4)

        back_row = QHBoxLayout()
        back_row.setContentsMargins(2, 0, 2, 0)
        self.tool_back_btn = QPushButton("← Назад", tool_page)
        self.tool_back_btn.setProperty("ghost", True)
        self.tool_back_btn.setFixedHeight(26)
        self.tool_back_btn.clicked.connect(self.close_active_tool)
        self.tool_title_hdr = QLabel("", tool_page)
        self.tool_title_hdr.setFont(ui_font(9.0, bold=True))
        self.tool_title_hdr.setStyleSheet(f"color: {TOKENS['accent.hover']};")
        back_row.addWidget(self.tool_back_btn, 0)
        back_row.addWidget(self.tool_title_hdr, 1)
        tp_lay.addLayout(back_row)

        tool_scroll = QScrollArea(tool_page)
        tool_scroll.setWidgetResizable(True)
        self.tool_host = ToolHost(tool_scroll)
        self.tool_host.set_header_shown(False)  # название и «Назад» уже есть строкой выше
        self.tool_host.connect_viewport(self.viewport)
        self.tool_host.active_tool_changed.connect(self._on_active_tool_changed)
        tool_scroll.setWidget(self.tool_host)
        tp_lay.addWidget(tool_scroll, 1)

        self.right_bottom_stack.addWidget(tool_page)

        self.right_splitter.addWidget(self.scene_tree)
        self.right_splitter.addWidget(self.right_bottom_stack)
        self.right_splitter.setSizes([210, 290])
        self.right_splitter.setStretchFactor(0, 0)  # лишнее место — нижней панели, а не списку
        self.right_splitter.setStretchFactor(1, 1)

        root.addWidget(self.right_splitter, 1)

        # Pinned SlicePanel footer (Profile pickers + Estimate HUD + Progress + Cyan SLICE CTA)
        div = QFrame(dock)
        div.setFixedHeight(1)
        div.setStyleSheet(f"background-color: {TOKENS['border.subtle']};")
        root.addWidget(div)

        self.slice_panel = SlicePanel(self.project, self.profile_store, dock)
        self.slice_panel.slice_requested.connect(self.start_slice)
        self.slice_panel.cancel_requested.connect(self.cancel_slice)
        self.slice_panel.export_requested.connect(self.open_export_dialog)
        self.slice_panel.sdcp_requested.connect(self.open_sdcp_dialog)
        self.slice_panel.manage_printers_requested.connect(self.open_printer_manager_dialog)
        self.slice_panel.open_settings_requested.connect(self.open_settings_dialog)
        root.addWidget(self.slice_panel, 0)

        return dock

    # ------------------------------------------------------------------
    # ToolContext & Graceful ToolRegistry Integration
    # ------------------------------------------------------------------

    def _init_tool_context_and_registry(self) -> None:
        self.tool_ctx = ToolContext(
            project=self.project,
            viewport=self.viewport,
            engine=self.engine,
            job_manager=self.job_manager,
            undo_stack=self.undo_stack,
            status_cb=self.set_status,
        )
        self._try_load_tool_registry()

    def _try_load_tool_registry(self) -> None:
        if self._tool_registry_loaded:
            return
        try:
            from slicer.ui.tools import registry as reg_mod  # type: ignore[import-not-found]
        except Exception:
            return

        reg_cls = getattr(reg_mod, "ToolRegistry", None)
        if reg_cls is None:
            return
        try:
            self._tool_registry = reg_cls()
        except TypeError:
            self._tool_registry = reg_cls

        # Register any eagerly available tools via whatever method ToolRegistry exposes
        for method_name in ("register_all", "populate_host"):
            fn = getattr(self._tool_registry, method_name, None)
            if callable(fn):
                try:
                    fn(self.tool_host, self.tool_ctx)
                    self._tool_registry_loaded = True
                    return
                except Exception:
                    pass

        for method_name in ("create_all", "instantiate_all"):
            fn = getattr(self._tool_registry, method_name, None)
            if callable(fn):
                try:
                    tools = fn(self.tool_ctx)
                    iterable = tools.values() if isinstance(tools, dict) else tools
                    for t in iterable:
                        if isinstance(t, ToolBase):
                            self.tool_host.register_tool(t)
                    self._tool_registry_loaded = True
                    return
                except Exception:
                    pass

        self._tool_registry_loaded = True

    def _ensure_tool_registered(self, tool_id: str) -> ToolBase | None:
        existing = self.tool_host.get_tool(tool_id)
        if existing is not None:
            return existing
        if not self._tool_registry_loaded:
            self._try_load_tool_registry()
            existing = self.tool_host.get_tool(tool_id)
            if existing is not None:
                return existing

        reg = self._tool_registry
        if reg is None:
            return None

        # Try common factory methods on ToolRegistry
        for fn_name in ("create", "create_tool", "instantiate"):
            fn = getattr(reg, fn_name, None)
            if callable(fn):
                try:
                    inst = fn(tool_id, self.tool_ctx)
                    if isinstance(inst, ToolBase):
                        self.tool_host.register_tool(inst)
                        return inst
                except Exception:
                    pass

        for fn_name in ("get", "get_class", "resolve"):
            fn = getattr(reg, fn_name, None)
            if callable(fn):
                try:
                    cls = fn(tool_id)
                    if isinstance(cls, type) and issubclass(cls, ToolBase):
                        inst = cls(self.tool_ctx)
                        self.tool_host.register_tool(inst)
                        return inst
                except Exception:
                    pass
        return None

    def activate_tool(self, tool_id: str) -> ToolBase | None:
        """Open `tool_id` in `ToolHost`, or close it if already active."""
        cur = self.tool_host.current_tool()
        if cur is not None and cur.tool_id == tool_id:
            self.close_active_tool()
            return None

        tool = self._ensure_tool_registered(tool_id)
        if tool is None:
            self.show_toast(f"Инструмент «{tool_id}» недоступен в текущем реестре", tone="warn")
            self._sync_ribbon_checked("")
            return None

        self.tool_ctx.project = self.project
        activated = self.tool_host.activate_tool(tool_id)
        if activated is not None:
            self.tool_title_hdr.setText(activated.title or tool_id)
            self.right_bottom_stack.setCurrentIndex(1)
            self._sync_ribbon_checked(tool_id)
        return activated

    def _give_tool_space(self, active: bool) -> None:
        """Пока открыт инструмент, список моделей и профили ужимаются: иначе главная кнопка
        инструмента оказывалась ниже края. После закрытия всё возвращается как было."""
        if active == (self._space_before_tool is not None):
            return
        section = self.slice_panel.profile_section
        self.slice_panel.set_compact(active)
        if active:
            sizes = self.right_splitter.sizes()
            self._space_before_tool = (sizes, section.is_expanded())
            section.set_expanded(False)
            top = min(sizes[0], 110)
            self.right_splitter.setSizes([top, max(1, sum(sizes) - top)])
        else:
            sizes, expanded = self._space_before_tool
            self._space_before_tool = None
            if expanded:
                section.set_expanded(True)
            self.right_splitter.setSizes(sizes)

    def close_active_tool(self) -> None:
        self.tool_host.deactivate_current()
        self.right_bottom_stack.setCurrentIndex(0)
        self._sync_ribbon_checked("")

    def _on_active_tool_changed(self, tool_id: str) -> None:
        self._give_tool_space(bool(tool_id))
        if not tool_id:
            self.right_bottom_stack.setCurrentIndex(0)
            self.tool_title_hdr.setText("")
        else:
            tool = self.tool_host.current_tool()
            self.tool_title_hdr.setText(tool.title if tool is not None else tool_id)
            self.right_bottom_stack.setCurrentIndex(1)
        self._sync_ribbon_checked(tool_id)

    def _sync_ribbon_checked(self, active_tool_id: str) -> None:
        for tid, btn in self._ribbon_buttons.items():
            if btn.isCheckable():
                btn.setChecked(tid == active_tool_id)

    # ------------------------------------------------------------------
    # Workspace & Slice Mode Switching
    # ------------------------------------------------------------------

    def set_workspace(self, mode: str) -> None:
        keys = [k for k, _ in WORKSPACE_MODES]
        if mode not in keys:
            return
        idx = keys.index(mode)
        if self.workspace_tabs.currentIndex() != idx:
            self.workspace_tabs.setCurrentIndex(idx)
        else:
            self._apply_workspace_mode(idx)

    def _on_workspace_tab_changed(self, idx: int) -> None:
        self._apply_workspace_mode(idx)

    def _apply_workspace_mode(self, idx: int) -> None:
        if not (0 <= idx < len(WORKSPACE_MODES)):
            return
        mode = WORKSPACE_MODES[idx][0]
        self._workspace_mode = mode
        self.ribbon_stack.setCurrentIndex(idx)

        if mode == "slice":
            self.close_active_tool()
            self._enter_slice_mode()
        else:
            self._leave_slice_mode()

        # Sync ProcessBar active highlight
        stage_map = {
            "prepare": "prepare",
            "repair": "prepare",
            "support": "supports",
            "analyze": "analyze",
            "slice": "slice",
        }
        self.process_bar.set_active(stage_map.get(mode, "prepare"), mark_previous_done=False)
        self.workspace_changed.emit(mode)

    def _enter_slice_mode(self) -> None:
        self.set_slice_view_mode(self._slice_view_mode)
        stack = self.project.get_slice_stack()
        if stack is not None:
            res = _slice_stack_to_result(stack, self.project.settings.layer_height_mm)
            self.layer_preview.set_slice_result(res)
            self._sync_clip_scrubber_from_stack(stack)
            self._apply_layer_to_3d_viewport(self.layer_preview.scrubber.current_layer())
        else:
            self.layer_preview.set_slice_result(None)
            self.clip_scrubber.set_layer_count(0)

    def _leave_slice_mode(self) -> None:
        self.viewport.setVisible(True)
        self.layer_preview.setVisible(False)
        self.clip_scrubber.setVisible(False)
        self.viewport.set_clip_z(None)
        self.viewport.set_slice_overlay(None, None)
        self.viewport.set_markers("slice_islands", [])
        self.viewport.set_markers("slice_suction", [])

    def set_slice_view_mode(self, view_mode: str) -> None:
        if view_mode not in ("3d", "2d", "split"):
            return
        self._slice_view_mode = view_mode
        if self.slice_view_seg.current_key() != view_mode:
            self.slice_view_seg.set_current_key(view_mode, emit=False)

        if self._workspace_mode != "slice":
            return
        if view_mode == "3d":
            self.viewport.setVisible(True)
            self.layer_preview.setVisible(False)
            self.clip_scrubber.setVisible(True)
        elif view_mode == "2d":
            self.viewport.setVisible(False)
            self.layer_preview.setVisible(True)
            self.clip_scrubber.setVisible(False)
        else:  # "split"
            self.viewport.setVisible(True)
            self.layer_preview.setVisible(True)
            self.clip_scrubber.setVisible(False)
            self.center_splitter.setSizes([600, 500])

    def _sync_clip_scrubber_from_stack(self, stack: SliceStack) -> None:
        lh = stack.layer_heights_mm[0] if stack.layer_heights_mm else self.project.settings.layer_height_mm
        self._syncing_scrubber = True
        try:
            self.clip_scrubber.set_layer_count(
                stack.layer_count,
                layer_height_mm=lh,
                z_heights_mm=stack.z_heights_mm,
            )
            self.clip_scrubber.set_islands(stack.islands)
            self.clip_scrubber.set_suction_cups(stack.suction_cups)
            self.clip_scrubber.set_layer(self.layer_preview.scrubber.current_layer(), emit=False)
        finally:
            self._syncing_scrubber = False

    def _on_layer_preview_layer_changed(self, layer_idx: int) -> None:
        if not self._syncing_scrubber:
            self._syncing_scrubber = True
            try:
                self.clip_scrubber.set_layer(layer_idx, emit=False)
            finally:
                self._syncing_scrubber = False
        self._apply_layer_to_3d_viewport(layer_idx)

    def _on_clip_scrubber_changed(self, layer_idx: int) -> None:
        if not self._syncing_scrubber:
            self._syncing_scrubber = True
            try:
                self.layer_preview.scrubber.set_layer(layer_idx, emit=True)
            finally:
                self._syncing_scrubber = False
        self._apply_layer_to_3d_viewport(layer_idx)

    def _apply_layer_to_3d_viewport(self, layer_idx: int) -> None:
        stack = self.project.get_slice_stack()
        if stack is None or not (0 <= layer_idx < stack.layer_count):
            self.viewport.set_clip_z(None)
            self.viewport.set_slice_overlay(None, None)
            return

        layer = stack.get_layer(layer_idx)
        z_mm = float(layer.z_mm)
        self.viewport.set_clip_z(z_mm)

        crop_img, crop_rect = stack.get_layer_crop(layer_idx, apply_edits=True)
        if crop_img.size > 0 and crop_rect[2] > 0 and crop_rect[3] > 0:
            self.viewport.set_slice_overlay(
                z_mm,
                crop_img,
                crop=crop_rect,
                pixel_mm=stack.pixel_mm,
                res_xy=stack.res_xy,
            )
        else:
            self.viewport.set_slice_overlay(z_mm, None)

        # Координаты островов и присосок уже отсчитаны от середины стола
        island_pts = [
            (*hit.centroid_xy_mm, z_mm + 0.1)
            for hit in stack.islands
            if hit.layer_index == layer_idx and hit.dangerous
        ]
        self.viewport.set_markers("slice_islands", island_pts, (1.0, 0.18, 0.39, 1.0), size_px=10.0)

        suction_pts = [
            (cup.centroid_xyz_mm[0], cup.centroid_xyz_mm[1], z_mm + 0.1)
            for cup in stack.suction_cups
            if cup.layer_start <= layer_idx <= cup.layer_end
        ]
        self.viewport.set_markers("slice_suction", suction_pts, (0.66, 0.33, 0.97, 1.0), size_px=10.0)

    def _on_layer_pixels_edited(
        self,
        layer_idx: int,
        image_u8: np.ndarray,
        _bbox: tuple[int, int, int, int],
    ) -> None:
        """Sync 2D Pixel Brush edits from `LayerPreviewPanel` back into `SliceStack` & 3D overlay."""
        stack = self.project.get_slice_stack()
        if stack is None or not (0 <= layer_idx < stack.layer_count):
            return
        old = stack.layers[layer_idx]
        stack.layers[layer_idx] = encode_layer_image(
            image_u8,
            layer_index=layer_idx,
            z_mm=old.z_mm,
            layer_height_mm=old.layer_height_mm,
            exposure_s=old.exposure_s,
        )
        self.project.mark_dirty(True)
        self.project.signals.slice_layer_edited.emit(self.project.active_plate_id, layer_idx)
        if self._workspace_mode == "slice":
            self._apply_layer_to_3d_viewport(layer_idx)

    # ------------------------------------------------------------------
    # Project & Viewport Synchronization
    # ------------------------------------------------------------------

    def _connect_project_signals(self, project: Project) -> None:
        sig = project.signals
        sig.plate_added.connect(self._on_plates_changed)
        sig.plate_removed.connect(self._on_plates_changed)
        sig.plate_changed.connect(self._on_plates_changed)
        sig.plates_reordered.connect(self._on_plates_changed)
        sig.scene_changed.connect(self._on_scene_changed)
        sig.selection_changed.connect(self._on_selection_changed)
        sig.transform_changed.connect(self._on_transform_changed)
        sig.modifiers_changed.connect(self._on_modifiers_or_supports_changed)
        sig.supports_changed.connect(self._on_modifiers_or_supports_changed)
        sig.profile_changed.connect(self._on_profile_changed)
        sig.slice_changed.connect(self._on_slice_changed)
        sig.dirty_changed.connect(lambda _d: self._update_window_title())

    def _disconnect_project_signals(self, project: Project) -> None:
        sig = project.signals
        for s, slot in (
            (sig.plate_added, self._on_plates_changed),
            (sig.plate_removed, self._on_plates_changed),
            (sig.plate_changed, self._on_plates_changed),
            (sig.plates_reordered, self._on_plates_changed),
            (sig.scene_changed, self._on_scene_changed),
            (sig.selection_changed, self._on_selection_changed),
            (sig.transform_changed, self._on_transform_changed),
            (sig.modifiers_changed, self._on_modifiers_or_supports_changed),
            (sig.supports_changed, self._on_modifiers_or_supports_changed),
            (sig.profile_changed, self._on_profile_changed),
            (sig.slice_changed, self._on_slice_changed),
        ):
            try:
                s.disconnect(slot)
            except (RuntimeError, TypeError):
                pass

    def _connect_viewport_signals(self) -> None:
        vs = self.viewport.signals
        vs.pick.connect(self._on_viewport_pick)
        vs.marquee.connect(self._on_viewport_marquee)
        vs.gizmo_commit.connect(self._on_viewport_gizmo_commit)
        vs.context_menu.connect(self._on_viewport_context_menu)
        self.viewport.files_dropped.connect(self.load_paths)

    def _sync_all_from_project(self) -> None:
        self.viewport.set_bed(self.project.printer.size_xyz, grid_step_mm=10.0)
        self.viewport.sync_plate(self.project.active_plate())
        self.plate_bar.sync_project(self.project)
        self.scene_tree.set_project(self.project)
        self.transform_panel.set_project(self.project, self.undo_stack)
        self.slice_panel.set_project(self.project, self.profile_store)
        if hasattr(self, "tool_ctx"):
            self.tool_ctx.project = self.project
        self._update_process_bar()
        self._on_undo_stack_changed()

    def _on_plates_changed(self, *_args: object) -> None:
        self.plate_bar.sync_project(self.project)
        self.viewport.sync_plate(self.project.active_plate())
        self._queue_support_rebuild()
        if self._workspace_mode == "slice":
            self._enter_slice_mode()
        self._update_process_bar()

    def _on_scene_changed(self, _plate_id: str) -> None:
        self.viewport.sync_plate(self.project.active_plate())
        self.plate_bar.sync_project(self.project)
        self._update_process_bar()
        self._queue_support_rebuild()

    def _on_selection_changed(self, _ids: list[str]) -> None:
        self.viewport.sync_plate(self.project.active_plate())

    def _on_transform_changed(self, _ids: list[str]) -> None:
        # Uniform-only GPU update via sync_plate (zero mesh VBO rebuild!)
        self.viewport.sync_plate(self.project.active_plate())
        self.plate_bar.sync_project(self.project)
        self._update_process_bar()
        self._queue_support_rebuild()

    def _on_modifiers_or_supports_changed(self, _node_id: str) -> None:
        self.viewport.sync_plate(self.project.active_plate())
        self._update_process_bar()
        self._queue_support_rebuild()

    # --- Опоры после поворота модели ----------------------------------------

    def _moved_off_supports(self) -> list[tuple[str, ModelNode]]:
        """Модели, которые повернули, растянули или подняли: их опоры пора перестроить."""
        return [
            (plate.plate_id, node)
            for plate in self.project.plates
            for node in plate.nodes
            if node.supports_delta() is not None
        ]

    @staticmethod
    def _support_key(node: ModelNode) -> tuple:
        holes = tuple(m.id for m in node.active_modifiers(ModifierKind.HOLE))
        return node.node_id, node.world_matrix_f64().tobytes(), id(node.supports), holes

    def _queue_support_rebuild(self) -> None:
        todo = self._moved_off_supports()
        if self._sup_handle is not None:
            if tuple(self._support_key(n) for _p, n in todo) == self._sup_key:
                return  # уже считается именно это
            self._sup_handle.cancel()
            self._sup_handle = None
            if not todo:
                self.set_status("Опоры перестраивать больше не нужно")
        if todo:
            self._sup_timer.start()
        else:
            self._sup_timer.stop()
            self._slice_if_waiting()

    def _rebuild_supports(self) -> None:
        todo = self._moved_off_supports()
        if not todo:
            return
        self._sup_timer.stop()
        jobs = []
        for plate_id, node in todo:
            mesh = node.placed_mesh()
            jobs.append(
                _SupportJob(
                    plate_id=plate_id,
                    node=node,
                    key=self._support_key(node),
                    graph=node.supports,
                    verts=mesh.vertices,
                    faces=mesh.faces,
                    delta=node.supports_delta(),
                    profile=copy.deepcopy(node.auto_profile or self.project.support_profile),
                    auto=node.auto_profile is not None
                    or any(n.kind == SupportNodeKind.TIP and not n.id.startswith("m") for n in node.supports.nodes),
                    holes=hole_specs(node),
                    only_holes=node.only_holes_changed(),
                    spots=[(tuple(node.to_world(p)), r) for p, r in node.hole_spots or ()],
                )
            )
        self._sup_key = tuple(job.key for job in jobs)
        engine = self.engine
        doing = "Проверяю опоры у отверстий" if all(job.only_holes for job in jobs) else "Перестраиваю опоры"

        def work(progress_cb, cancel_flag):
            out = []
            for i, job in enumerate(jobs):
                report = lambda f, m, i=i: progress_cb((i + f) / len(jobs), m)  # noqa: E731
                try:
                    if job.only_holes:
                        res = _recheck_holes(engine, job, report, cancel_flag)
                    else:
                        res = engine.rebuild_supports(
                            job.verts, job.faces, job.graph, job.delta, job.profile,
                            # Модель не наклоняли, у неё сменилась сетка (ремонт, полость): новых опор не нужно
                            refill=job.auto and not keeps_supports(job.delta),
                            holes=job.holes,
                            progress_cb=report,
                            cancel_flag=cancel_flag,
                        )
                except Exception as exc:  # одна неудачная модель не мешает остальным
                    if cancel_flag.is_set():
                        raise
                    res = exc
                out.append(res)
            return out

        def done(results) -> None:
            self._sup_handle = None
            notes, errors = [], []
            for job, res in zip(jobs, results):
                node = job.node
                plate = self.project.get_plate(job.plate_id)
                if plate is None or plate.get_node(node.node_id) is not node or self._support_key(node) != job.key:
                    continue  # пока считали, модель снова изменили
                if isinstance(res, Exception):
                    if job.only_holes:
                        node.mark_supports_fresh()  # опоры стоят где стояли
                    else:
                        node.set_support_origin((node.support_origin()[0], None))  # второй раз не пробуем
                    errors.append(f"{node.name}: {res}")
                    continue
                graph, info = res
                if graph is job.graph:
                    node.mark_supports_fresh()
                    continue
                self.undo_stack.amend(
                    SupportsCommand(
                        self.project, job.plate_id, node.node_id, job.graph, graph,
                        before_stale=True, after_stale=False, label="Перестройка опор",
                        auto_profile=job.profile if job.auto else None,
                    )
                )
                notes.append(_support_note(node.name, info))
            if notes:
                tool = self.tool_host.current_tool()
                if hasattr(tool, "clear_selection"):
                    tool.clear_selection()  # выбраны были прежние опоры
                self.set_status("Опоры перестроены · " + "; ".join(notes))
            elif not errors:
                self.set_status("Опоры отверстиям не мешают")
            if errors:
                self.viewport.sync_plate(self.project.active_plate())
                self.set_status("Опоры не перестроились, поставьте их заново в «Авто-поддержках» · " + "; ".join(errors))
            self._queue_support_rebuild()

        self.set_status(f"{doing}…")
        self._sup_handle = self.job_manager.submit(
            JobLane.COMPUTE, work, label="Перестройка опор", on_finished=done,
            on_progress=lambda f, _m: self.set_status(f"{doing}… {int(f * 100)}%"),
        )

    def _slice_if_waiting(self) -> None:
        plate_id, self._slice_after_supports = self._slice_after_supports, ""
        if plate_id and plate_id == self.project.active_plate_id:
            QTimer.singleShot(0, self.start_slice)

    def _on_profile_changed(self, kind: str) -> None:
        if kind == "printer":
            self.viewport.set_bed(self.project.printer.size_xyz, grid_step_mm=10.0)
            self.plate_bar.sync_project(self.project)
        elif kind == "support":
            self.viewport.sync_plate(self.project.active_plate())  # от толщины ножек зависит рафт
        self.slice_panel.refresh_summary()
        self._update_process_bar()

    def _sync_slice_freshness(self) -> None:
        """Подсказать, что нарезка устарела: вместо «Экспорт» снова видна кнопка нарезки."""
        self.slice_panel.sync_slice_state()

    def _on_slice_changed(self, plate_id: str) -> None:
        if plate_id == self.project.active_plate_id and self._workspace_mode == "slice":
            self._enter_slice_mode()
        self._update_process_bar()

    def _update_process_bar(self) -> None:
        plate = self.project.active_plate()
        has_models = len(plate.nodes) > 0
        has_oob = bool(plate.out_of_bounds_ids(self.project.printer))
        has_supports = any(not n.supports.is_empty() for n in plate.nodes)
        stack = self.project.get_slice_stack()

        self.process_bar.set_stage_state("models", "error" if has_oob else ("done" if has_models else "pending"))
        self.process_bar.set_stage_state("supports", "done" if has_supports else "pending")
        self._sync_slice_freshness()
        if stack is not None and slice_is_fresh(self.project):
            has_issues = bool(stack.suction_cups) or any(hit.dangerous for hit in stack.islands)
            self.process_bar.set_stage_state("analyze", "warning" if has_issues else "done")
            self.process_bar.set_stage_state("slice", "done")
        else:
            self.process_bar.set_stage_state("analyze", "pending")
            self.process_bar.set_stage_state("slice", "pending")
        self.process_bar.set_stage_state("project", "done" if (self.project.project_path and not self.project.dirty) else "pending")
        self.process_bar.set_stage_state("export", "done" if self._export_is_current() else "pending")

    def _on_process_stage_clicked(self, stage: str) -> None:
        mapping = {
            "models": "prepare",
            "prepare": "prepare",
            "supports": "support",
            "analyze": "analyze",
            "slice": "slice",
        }
        if stage in mapping:
            self.set_workspace(mapping[stage])
        elif stage == "project":
            self.save_project_action()
        elif stage == "export":
            self.open_export_dialog()

    def _on_undo_stack_changed(self) -> None:
        can_u = self.undo_stack.can_undo
        can_r = self.undo_stack.can_redo
        self.btn_undo_quick.setEnabled(can_u)
        self.btn_redo_quick.setEnabled(can_r)
        act_u = self.actions.get("edit.undo")
        act_r = self.actions.get("edit.redo")
        if act_u is not None:
            act_u.setEnabled(can_u)
        if act_r is not None:
            act_r.setEnabled(can_r)

    def _update_window_title(self) -> None:
        star = " *" if self.project.dirty else ""
        self.setWindowTitle(f"{self.project.name}{star} — Resin Slicer v2")

    # ------------------------------------------------------------------
    # Viewport Interaction Callbacks (when no interactive tool intercepts)
    # ------------------------------------------------------------------

    def _on_viewport_pick(self, pick: PickResult) -> None:
        if self.tool_host.current_tool() is not None:
            return
        plate = self.project.active_plate()
        ctrl = bool(pick.modifiers & int(Qt.KeyboardModifier.ControlModifier.value))
        if pick.hit and pick.kind == PickKind.MODEL and pick.node_id:
            if ctrl:
                if pick.node_id in plate.selected_ids:
                    sel = plate.deselect([pick.node_id])
                else:
                    sel = plate.select([pick.node_id], replace=False)
            else:
                sel = plate.select([pick.node_id], replace=True)
            self.project.signals.selection_changed.emit(sel)
        elif not ctrl and (not pick.hit or pick.kind == PickKind.BED):
            sel = plate.deselect()
            self.project.signals.selection_changed.emit(sel)

    def _on_viewport_marquee(self, _rect: tuple[int, int, int, int], hit_ids: list[str]) -> None:
        if self.tool_host.current_tool() is not None:
            return
        plate = self.project.active_plate()
        sel = plate.select(hit_ids, replace=True)
        self.project.signals.selection_changed.emit(sel)

    def _on_viewport_gizmo_commit(self, node_ids: list[str], new_transforms: dict[str, Transform]) -> None:
        plate = self.project.active_plate()
        before: dict[str, Transform] = {}
        after: dict[str, Transform] = {}
        for nid in node_ids:
            node = plate.get_node(nid)
            tf = new_transforms.get(nid)
            if node is not None and tf is not None and not node.locked:
                before[nid] = copy.deepcopy(node.transform)
                after[nid] = copy.deepcopy(tf)
        if after:
            cmd = TransformCommand(
                self.project,
                plate.plate_id,
                before=before,
                after=after,
                label="Gizmo Transform",
            )
            self.undo_stack.push(cmd, execute=True, allow_merge=False)

    # ------------------------------------------------------------------
    # Gizmo / View / Left Rail Helpers
    # ------------------------------------------------------------------

    def set_gizmo_mode(self, mode: GizmoMode) -> None:
        self.viewport.set_gizmo_mode(mode)
        self.rail_select.setChecked(mode == GizmoMode.NONE)
        self.rail_move.setChecked(mode == GizmoMode.MOVE)
        self.rail_rotate.setChecked(mode == GizmoMode.ROTATE)
        self.rail_scale.setChecked(mode == GizmoMode.SCALE)

    def set_view_mode(self, mode: ViewMode) -> None:
        self.viewport.set_view_mode(mode)
        if self.view_mode_seg.current_key() != mode.value:
            self.view_mode_seg.set_current_key(mode.value, emit=False)

    def set_supports_visible(self, visible: bool) -> None:
        vis = bool(visible)
        self.viewport.set_supports_visible(vis)
        if self.supports_eye_btn.isChecked() != vis:
            self.supports_eye_btn.setChecked(vis)
        if self._act_show_supports.isChecked() != vis:
            self._act_show_supports.setChecked(vis)
        self.supports_eye_btn.setIcon(
            load_icon("eye" if vis else "eye_off", TOKENS["accent.hover"] if vis else TOKENS["text.disabled"], size=16)
        )

    def toggle_ortho(self) -> None:
        new_ortho = not self.viewport.camera.ortho
        self.viewport.set_ortho(new_ortho)
        act = self.actions.get("view.toggle_ortho")
        if act is not None:
            act.setChecked(new_ortho)

    def _on_opacity_changed(self, value: int) -> None:
        self.opacity_val_lbl.setText(f"{value}%")
        self.viewport.set_model_opacity(value / 100.0)

    def _show_mirror_popup(self) -> None:
        menu = QMenu(self)
        for ax, lbl in ((0, "Зеркало по X"), (1, "Зеркало по Y"), (2, "Зеркало по Z")):
            act = QAction(lbl, menu)
            act.triggered.connect(lambda _=False, a=ax: self.transform_panel.apply_mirror(a))
            menu.addAction(act)
        menu.exec(self.rail_mirror.mapToGlobal(QPoint(self.rail_mirror.width(), 0)))

    def _show_camera_popup(self) -> None:
        menu = QMenu(self)
        presets = (
            (CameraPreset.ISO, "Изометрия (Home)"),
            (CameraPreset.TOP, "Сверху (Top)"),
            (CameraPreset.BOTTOM, "Снизу (Bottom)"),
            (CameraPreset.FRONT, "Спереди (Front)"),
            (CameraPreset.BACK, "Сзади (Back)"),
            (CameraPreset.LEFT, "Слева (Left)"),
            (CameraPreset.RIGHT, "Справа (Right)"),
        )
        for preset, title in presets:
            act = QAction(title, menu)
            act.triggered.connect(lambda _=False, p=preset: self.viewport.set_camera_preset(p))
            menu.addAction(act)
        menu.addSeparator()
        act_fit = QAction("Вместить всё (F)", menu)
        act_fit.triggered.connect(lambda: self.viewport.fit_view())
        act_ortho = QAction("Орто / Перспектива (O)", menu)
        act_ortho.triggered.connect(self.toggle_ortho)
        menu.addAction(act_fit)
        menu.addAction(act_ortho)
        menu.exec(self.rail_camera.mapToGlobal(QPoint(self.rail_camera.width(), 0)))

    def handle_escape(self) -> None:
        if self.tool_host.current_tool() is not None:
            self.close_active_tool()
            return
        plate = self.project.active_plate()
        if plate.selected_ids:
            sel = plate.deselect()
            self.project.signals.selection_changed.emit(sel)

    # ------------------------------------------------------------------
    # Multi-Plate Operations
    # ------------------------------------------------------------------

    def _on_plate_selected(self, plate_id: str) -> None:
        if plate_id != self.project.active_plate_id:
            self.project.set_active_plate(plate_id)

    def add_new_plate(self) -> BuildPlate:
        idx = len(self.project.plates) + 1
        plate = self.project.add_plate(name=f"Стол {idx}", activate=True)
        self.set_status(f"Добавлен стол: {plate.name}")
        return plate

    def rename_plate(self, plate_id: str) -> None:
        plate = self.project.get_plate(plate_id)
        if plate is None:
            return
        new_name, ok = QInputDialog.getText(self, "Переименовать стол", "Новое имя:", text=plate.name)
        if ok and new_name.strip():
            plate.name = new_name.strip()
            self.project.mark_dirty(True)
            self.plate_bar.sync_project(self.project)

    def duplicate_plate(self, plate_id: str) -> None:
        self.project.duplicate_plate(plate_id, activate=True)
        self.set_status("Стол продублирован")

    def delete_plate(self, plate_id: str) -> None:
        if len(self.project.plates) <= 1:
            return
        self.project.remove_plate(plate_id)
        self.set_status("Стол удалён")

    # ------------------------------------------------------------------
    # Model / Scene CRUD & Undo/Redo
    # ------------------------------------------------------------------

    def add_mesh_to_active_plate(
        self,
        mesh: trimesh.Trimesh,
        name: str,
        source_path: str = "",
    ) -> ModelNode:
        return self._add_loaded_node(ModelNode(name=name, source_mesh=mesh, source_path=source_path))

    def _add_loaded_node(self, node: ModelNode) -> ModelNode:
        plate = self.project.active_plate()
        name = node.name
        # Новая модель встаёт рядом с уже стоящими, а не внутрь них
        spot = plate.free_spot_offset(node, self.project.printer)
        if spot is not None and spot != (0.0, 0.0):
            tf = copy.deepcopy(node.transform)
            tf.pos_xyz = (tf.pos_xyz[0] + spot[0], tf.pos_xyz[1] + spot[1], tf.pos_xyz[2])
            node.set_transform(tf)
        cmd = AddNodeCommand(self.project, plate.plate_id, node, select=True, label=f"Add {name}")
        self.undo_stack.push(cmd, execute=True)
        self.viewport.fit_view()
        note = "" if spot is not None else " — рядом места нет, модели пересекаются: нужна авто-расстановка"
        size = [float(s) for s in node.extents_xyz()]
        if max(size) < 2.0:
            note += f" — размер всего {max(size):.2f} мм: возможно, файл сохранён в дюймах или метрах"
        elif not node.fits_on_bed(self.project.printer, tol=0.02):
            note += " — не помещается в область печати"
        self.set_status(f"Загружена модель: {name}{note}")
        if note:
            self.show_toast(f"{name}{note}", tone="warn", duration_ms=7000)
        return node

    def undo_action(self) -> None:
        cmd = self.undo_stack.undo()
        if cmd is not None:
            self.set_status(f"Отменено: {cmd.label}")

    def redo_action(self) -> None:
        cmd = self.undo_stack.redo()
        if cmd is not None:
            self.set_status(f"Повторено: {cmd.label}")

    def select_all_nodes(self) -> None:
        plate = self.project.active_plate()
        sel = plate.select_all()
        self.project.signals.selection_changed.emit(sel)

    def duplicate_selected(self) -> None:
        self.duplicate_nodes(sorted(self.project.active_plate().selected_ids))

    def duplicate_nodes(self, node_ids: list[str]) -> None:
        plate = self.project.active_plate()
        self._place_copies([n for nid in node_ids if (n := plate.get_node(nid)) is not None], "Дублировать")

    def copy_selected(self) -> None:
        self.copy_nodes([n.node_id for n in self.project.active_plate().selected_nodes()])

    def copy_nodes(self, node_ids: list[str]) -> None:
        """Запомнить модели вместе с опорами и полостями: дальнейшие правки исходных на снимок не влияют."""
        plate = self.project.active_plate()
        picked = [n.clone(new_name=n.name) for nid in node_ids if (n := plate.get_node(nid)) is not None]
        if not picked:
            self.show_toast("Сначала выберите модель", tone="warn")
            return
        self._clipboard = picked
        self.set_status(f"Скопировано моделей: {len(picked)}. Вставить — Ctrl+V, можно и на другой стол")

    def cut_selected(self) -> None:
        nodes = [n for n in self.project.active_plate().selected_nodes() if not n.locked]
        if nodes:
            self.copy_nodes([n.node_id for n in nodes])
            self.delete_nodes([n.node_id for n in nodes])

    def paste_models(self) -> None:
        if not self._clipboard:
            self.show_toast("Вставлять нечего: сначала скопируйте модель (Ctrl+C)", tone="warn")
            return
        self._place_copies(self._clipboard, "Вставить")

    def _place_copies(self, sources: list[ModelNode], label: str) -> None:
        """Копии `sources` — на свободное место активного стола, по возможности не меняя их расстановку."""
        if not sources:
            return
        plate, printer = self.project.active_plate(), self.project.printer
        taken = [n.bbox() for n in plate.nodes if n.visible]
        boxes = [n.bbox() for n in sources]
        group = np.min([b[0] for b in boxes], axis=0), np.max([b[1] for b in boxes], axis=0)
        together = BuildPlate.free_box_offset(*group, taken, printer)
        shifts, crowded = [together] * len(sources), False
        if together is None:  # вместе не помещаются — каждой своё место
            shifts = []
            for lo, hi in boxes:
                spot = BuildPlate.free_box_offset(lo, hi, taken, printer)
                crowded |= spot is None
                dx, dy = spot if spot is not None else (12.0, 12.0)
                shifts.append((dx, dy))
                move = np.array([dx, dy, 0.0])
                taken.append((lo + move, hi + move))
        names: list[str] = []
        copies: list[ModelNode] = []
        for src, shift in zip(sources, shifts):
            names.append(plate.unique_name(src.name, names))
            copies.append(src.clone(new_name=names[-1], offset_xy=shift))
        cmds = [AddNodeCommand(self.project, plate.plate_id, c, select=False, label=label) for c in copies]
        self.undo_stack.push(CompositeCommand(cmds, label=label), execute=True)
        self.project.signals.selection_changed.emit(plate.select([c.node_id for c in copies], replace=True))
        self.set_status(f"{label}: {', '.join(names[:3])}{'…' if len(names) > 3 else ''}")
        if crowded:
            self.show_toast("Рядом места нет, модели пересекаются: нужна авто-расстановка", tone="warn", duration_ms=6000)

    def rename_selected(self) -> None:
        nodes = self.project.active_plate().selected_nodes()
        if len(nodes) == 1:
            self.rename_node(nodes[0].node_id)
        else:
            self.show_toast("Выберите одну модель, чтобы её переименовать", tone="warn")

    def rename_node(self, node_id: str) -> None:
        plate = self.project.active_plate()
        node = plate.get_node(node_id)
        if node is None:
            return
        name, ok = QInputDialog.getText(self, "Переименовать модель", "Новое имя:", text=node.name)
        name = name.strip()
        if ok and name and name != node.name:
            self.undo_stack.push(RenameNodeCommand(self.project, plate.plate_id, node_id, name), execute=True)

    def split_model(self) -> None:
        """Модель из нескольких отдельных тел — на самостоятельные модели."""
        tool = self._open_repair_tool()
        if tool is not None:
            tool.start_split_shells()

    def merge_models(self) -> None:
        tool = self._open_repair_tool()
        if tool is not None:
            tool.merge_selected()

    def _open_repair_tool(self) -> Any:
        self.set_workspace("repair")
        cur = self.tool_host.current_tool()  # повторный вызов закрыл бы инструмент
        return cur if cur is not None and cur.tool_id == "repair" else self.activate_tool("repair")

    def _on_viewport_context_menu(self, hit: PickResult, where: QPoint) -> None:
        """Правый щелчок в 3D: по модели — её меню, по пустому месту — общее."""
        plate = self.project.active_plate()
        node = plate.get_node(hit.node_id) if hit.node_id else None
        if node is not None:
            if node.node_id not in plate.selected_ids:
                self.project.signals.selection_changed.emit(plate.select([node.node_id], replace=True))
            menu = self.scene_tree.build_context_menu(sorted(plate.selected_ids))
            before = menu.actions()[0]
            menu.insertActions(before, [self.actions.get("view.fit")])
            menu.insertSeparator(before)
        else:
            menu = QMenu(self)
            paste = self.actions.get("edit.paste")
            menu.addAction(paste)
            menu.addAction(self.actions.get("edit.select_all"))
            menu.addAction(self.actions.get("view.fit"))
            menu.addSeparator()
            menu.addAction(self.actions.get("file.open"))
        self._popup(menu, where)

    def _popup(self, menu: QMenu, where: QPoint) -> None:
        menu.exec(where)

    def delete_selected(self) -> None:
        self.delete_nodes(sorted(self.project.active_plate().selected_ids))

    def delete_nodes(self, node_ids: list[str]) -> None:
        if not node_ids:
            return
        plate = self.project.active_plate()
        removable = [nid for nid in node_ids if (n := plate.get_node(nid)) is not None and not n.locked]
        if not removable:
            return
        cmd = RemoveNodeCommand(self.project, plate.plate_id, removable, label="Delete Model")
        self.undo_stack.push(cmd, execute=True)

    def move_nodes_to_plate(self, node_ids: list[str], target_plate_id: str) -> None:
        for nid in node_ids:
            try:
                self.project.move_node_to_plate(nid, target_plate_id)
            except KeyError:
                continue
        self.show_toast("Модели перемещены на выбранный стол", tone="ok")

    def export_selected_meshes(self, node_ids: list[str], fmt: str) -> None:
        plate = self.project.active_plate()
        nodes = [n for nid in node_ids if (n := plate.get_node(nid)) is not None]
        if not nodes:
            return
        if fmt != "quad_obj":
            self._save_stl(nodes, nodes[0].name, with_supports=fmt == "stl_supports")
            return
        start = str(Path(self._export_dir()) / f"{_file_stem(nodes[0].name)}_quad.obj")
        path, _ = QFileDialog.getSaveFileName(self, "Экспорт Quad OBJ", start, "Wavefront OBJ (*.obj)")
        if not path:
            return
        try:
            said = export_quad_obj(self, self.engine, self.job_manager, [(_file_stem(n.name), n) for n in nodes], path)
        except Exception as exc:  # noqa: BLE001 — нет места, нет прав на папку: сказать, а не промолчать
            QMessageBox.warning(self, "Ошибка экспорта OBJ", str(exc))
            return
        if said is None:
            self.show_toast("Экспорт отменён", tone="info")
        else:
            note = carved_note(nodes, "OBJ")
            self.show_toast(f"Записано в {Path(path).name}: {said}.{note}", tone="warn" if note else "ok", duration_ms=6000)

    def export_plate_stl(self, with_supports: bool | None = None) -> None:
        """Всё видимое на столе — одним STL, как стоит; по желанию вместе с опорами."""
        plate = self.project.active_plate()
        nodes = [n for n in plate.nodes if n.visible]
        if not nodes:
            self.show_toast("На столе нет моделей", tone="warn")
            return
        if with_supports is None:
            with_supports = False
            if any(not n.supports.is_empty() for n in nodes):
                box = QMessageBox(self)
                box.setIcon(QMessageBox.Icon.Question)
                box.setWindowTitle("Сохранить стол как STL")
                box.setText("Записать в файл и опоры?")
                yes = box.addButton("Модели и опоры", QMessageBox.ButtonRole.AcceptRole)
                box.addButton("Только модели", QMessageBox.ButtonRole.DestructiveRole)
                stop = box.addButton("Отмена", QMessageBox.ButtonRole.RejectRole)
                box.setDefaultButton(yes)
                box.setEscapeButton(stop)
                box.exec()
                if box.clickedButton() is stop:
                    return
                with_supports = box.clickedButton() is yes
        self._save_stl(nodes, nodes[0].name if len(nodes) == 1 else plate.name, with_supports)

    def _save_stl(self, nodes: list[ModelNode], name: str, with_supports: bool) -> None:
        if with_supports and any(n.supports_delta() is not None for n in nodes):
            self.show_toast("Опоры ещё перестраиваются — сохраните через пару секунд", tone="warn")
            return
        start = str(Path(self._export_dir()) / f"{_file_stem(name)}{'_с_опорами' if with_supports else ''}.stl")
        path, _ = QFileDialog.getSaveFileName(self, "Сохранить STL", start, "STL (*.stl)")
        if not path:
            return
        profile = copy.deepcopy(self.project.support_profile)

        def work() -> None:
            parts = [n.placed_mesh() for n in nodes]
            for n in nodes if with_supports else ():
                if not n.supports.is_empty():
                    v, f = self.engine.build_support_mesh(n.supports, profile)
                    parts.append(trimesh.Trimesh(v, f, process=False))
            whole = parts[0] if len(parts) == 1 else trimesh.util.concatenate(parts)
            whole.export(path, file_type="stl")

        self.set_status(f"Записываю {Path(path).name}…")
        try:
            self._run_keeping_window_alive(work)
        except Exception as exc:  # noqa: BLE001
            QMessageBox.warning(self, "Ошибка экспорта STL", str(exc))
            return
        note = carved_note(nodes, "STL")
        self.set_status(f"Записан STL: {path}.{note}")
        self.show_toast(f"Записан STL: {Path(path).name}.{note}", tone="warn" if note else "ok")

    def save_screenshot(self) -> None:
        """Картинка того, что сейчас видно в 3D."""
        shot = self.viewport.grabFramebuffer()  # до окна сохранения: оно может закрыть вид
        if shot.isNull():
            self.show_toast("3D-вид ещё не нарисован — снимать нечего", tone="warn")
            return
        nodes = self.project.active_plate().nodes
        name = _file_stem(nodes[0].name if nodes else self.project.name or "стол")
        start = str(Path(self._export_dir()) / f"{name}_вид.png")
        path, _ = QFileDialog.getSaveFileName(self, "Снимок 3D-вида", start, "Картинка PNG (*.png)")
        if not path:
            return
        if not shot.save(path, "PNG"):
            QMessageBox.warning(self, "Снимок не сохранён", f"Не удалось записать файл:\n{path}")
            return
        self.set_status(f"Снимок сохранён: {path}")
        self.show_toast(f"Снимок сохранён: {Path(path).name}", tone="ok")

    # ------------------------------------------------------------------
    # File / Project I/O & Drag-and-Drop
    # ------------------------------------------------------------------

    def open_file_dialog(self) -> None:
        paths, _ = QFileDialog.getOpenFileNames(
            self,
            "Открыть 3D-модель или проект",
            "",
            "Модели и проекты (*.stl *.obj *.3mf *.ply *.rproj);;3D модели (*.stl *.obj *.3mf *.ply);;Проекты (*.rproj)"
            ";;Готовый слайс (*.pwmb);;Все файлы (*)",
        )
        if paths:
            self.load_paths(paths)

    def _fill_recent_menu(self) -> None:
        menu = self._recent_menu
        menu.clear()
        for path in self.state.recent():
            act = menu.addAction(load_icon(_RECENT_ICONS.get(Path(path).suffix.lower(), "open"), size=14), Path(path).name)
            act.setToolTip(path)
            act.triggered.connect(lambda _=False, p=path: self._open_recent(p))
        if menu.isEmpty():
            menu.addAction("(пока пусто)").setEnabled(False)
            return
        menu.setToolTipsVisible(True)
        menu.addSeparator()
        menu.addAction("Очистить список").triggered.connect(lambda _=False: self.state.clear_recent())

    def _open_recent(self, path: str) -> None:
        if Path(path).is_file():
            self.load_paths([path])
            return
        self.state.drop_recent(path)
        self.show_toast(f"Файла больше нет: {path}", tone="warn", duration_ms=6000)

    def open_slice_dialog(self) -> None:
        path, _ = QFileDialog.getOpenFileName(
            self, "Открыть готовый слайс", self._export_dir(), "Файл принтера Anycubic (*.pwmb);;Все файлы (*)"
        )
        if path:
            self.open_slice_file(path)

    def open_slice_file(self, path: Path | str) -> JobHandle | None:
        """Готовый файл принтера — на отдельный стол: посмотреть слои и проверить острова."""
        if self._slice_handle is not None and not self._slice_handle.is_done:
            self.show_toast("Дождитесь конца нарезки и откройте файл ещё раз", tone="warn")
            return None
        path, project = Path(path), self.project
        self.slice_panel.set_busy(True, 0.0, "Открываю готовый слайс…")
        self.set_status(f"Открываю: {path.name}…")

        def _on_finished(stack: SliceStack) -> None:
            self._slice_handle = None
            self.slice_panel.set_busy(False)
            if self.project is not project:
                return
            plate, was_dirty = project.active_plate(), project.dirty
            if plate.nodes or project.get_slice_stack() is not None:
                try:
                    plate = self.add_new_plate()
                except ValueError as exc:  # столов уже предельно много
                    self.show_toast(str(exc), tone="warn")
                    return
            plate.name = path.stem
            project.set_slice_stack(plate.plate_id, stack)
            project.mark_dirty(was_dirty)  # просмотр файла — не правка: при выходе спрашивать не о чем
            self.plate_bar.sync_project(project)
            self.state.add_recent(path)
            self.set_workspace("slice")
            self._update_process_bar()
            danger = stack.estimate.island_danger
            self.set_status(
                f"{path.name}: {stack.layer_count} слоёв · опасных островов: {danger} (всего {len(stack.islands)})"
            )
            other = stack.res_xy != tuple(project.printer.res_xy)
            self.show_toast(
                f"Открыт готовый слайс: {path.name}" + (" — он сделан для другого принтера" if other else ""),
                tone="warn" if danger or other else "ok",
            )

        def _on_error(exc: Exception) -> None:
            self._slice_handle = None
            self.slice_panel.set_busy(False)
            self.set_status(f"Не удалось открыть: {path.name}")
            QMessageBox.warning(self, "Файл не открылся", f"{path.name}\n\n{exc}")

        def _on_cancelled() -> None:
            self._slice_handle = None
            self.slice_panel.set_busy(False)
            self.set_status("Открытие файла отменено")

        self._slice_handle = self.job_manager.submit(
            JobLane.SLICE,
            lambda progress_cb, cancel_flag: load_pwmb(path, progress_cb, cancel_flag),
            label=f"Открываю {path.name}",
            on_progress=lambda f, m: self.slice_panel.set_busy(True, f, m),
            on_finished=_on_finished,
            on_error=_on_error,
            on_cancelled=_on_cancelled,
        )
        return self._slice_handle

    def open_project_dialog(self) -> None:
        path, _ = QFileDialog.getOpenFileName(
            self,
            "Открыть проект (.rproj)",
            "",
            "Resin Slicer Project (*.rproj);;Все файлы (*)",
        )
        if path and self._confirm_discard():
            self._open_project_or_warn(path)

    def _run_keeping_window_alive(self, fn: Any) -> Any:
        """Выполнить `fn` в потоке и дождаться результата; окно перерисовывается, но не принимает ввод."""
        box: dict[str, Any] = {}

        def work() -> None:
            try:
                box["result"] = fn()
            except BaseException as exc:  # noqa: BLE001 — передаём вызвавшему
                box["error"] = exc

        thread = threading.Thread(target=work, daemon=True)
        loop = QEventLoop()
        timer = QTimer()
        timer.setInterval(20)
        timer.timeout.connect(lambda: None if thread.is_alive() else loop.quit())
        QApplication.setOverrideCursor(Qt.CursorShape.WaitCursor)
        try:
            thread.start()
            timer.start()
            loop.exec(QEventLoop.ProcessEventsFlag.ExcludeUserInputEvents)
            thread.join()
        finally:
            timer.stop()
            QApplication.restoreOverrideCursor()
        if "error" in box:
            raise box["error"]
        return box["result"]

    def load_paths(self, paths: list[str]) -> None:
        # Пока одна модель грузится, перетащенные файлы ждут своей очереди
        self._load_queue.extend(paths)
        if self._loading:
            return
        self._loading = True
        try:
            while self._load_queue:
                self._load_one(self._load_queue.pop(0))
        finally:
            self._loading = False
            self._load_queue.clear()

    def _load_one(self, raw: str) -> None:
        p = Path(raw)
        if not p.is_file():
            return
        ext = p.suffix.lower()
        if ext == ".rproj":
            if self._confirm_discard():
                self._open_project_or_warn(p)
            return
        if ext == ".pwmb":
            self.open_slice_file(p)
            return
        if ext in _MESH_EXTS:
            self.set_status(f"Загружаю модель: {p.name}…")
            try:
                node, gpu_data = self._run_keeping_window_alive(lambda: _load_model_node(p))
                self.viewport.adopt_mesh_data(gpu_data)
                self._add_loaded_node(node)
                self.state.add_recent(p)
            except Exception as exc:
                self.set_status(f"Не удалось загрузить: {p.name}")
                QMessageBox.warning(self, "Ошибка загрузки модели", f"{p.name}: {exc}")

    def _open_project_or_warn(self, path: Path | str) -> None:
        try:
            self.open_project_file(path)
        except Exception as exc:  # noqa: BLE001 - файл может быть испорчен как угодно
            name = Path(path).name
            self.set_status(f"Не удалось открыть проект: {name}")
            QMessageBox.warning(self, "Ошибка открытия проекта", f"Файл проекта повреждён или не читается: {name}\n\n{exc}")

    def _confirm_out_of_bounds(self, plate: BuildPlate) -> bool:
        """Всё, что не помещается в область печати, при нарезке срезается — об этом надо спросить."""
        bad = [n for n in plate.nodes if n.visible and not n.fits_on_bed(self.project.printer, tol=0.02)]
        if not bad:
            return True
        names = "\n".join(f"• {n.name}" for n in bad[:6]) + ("\n…" if len(bad) > 6 else "")
        answer = QMessageBox.question(
            self,
            "Модель не помещается",
            f"Выходит за пределы области печати:\n{names}\n\nВсё, что снаружи, будет срезано. Нарезать всё равно?",
            QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No,
            QMessageBox.StandardButton.No,
        )
        return answer == QMessageBox.StandardButton.Yes

    def _confirm_stale_supports(self, plate: BuildPlate) -> bool:
        """Модель повернули или растянули, а опоры остались на старых местах: они её не держат."""
        bad = [n for n in plate.nodes if n.visible and not n.supports.is_empty() and n.supports_stale]
        if not bad:
            return True
        box = QMessageBox(self)
        box.setIcon(QMessageBox.Icon.Warning)
        box.setWindowTitle("Опоры устарели")
        names = "\n".join(f"• {n.name}" for n in bad[:6]) + ("\n…" if len(bad) > 6 else "")
        box.setText(
            f"Модель изменили после расстановки опор:\n{names}\n\n"
            "Опоры остались на прежних местах и могут её не держать. Их лучше поставить заново."
        )
        fix = box.addButton("Открыть авто-поддержки", QMessageBox.ButtonRole.AcceptRole)
        go = box.addButton("Нарезать как есть", QMessageBox.ButtonRole.DestructiveRole)
        box.setEscapeButton(box.addButton("Отмена", QMessageBox.ButtonRole.RejectRole))
        box.setDefaultButton(fix)
        box.exec()
        if box.clickedButton() is fix:
            self.project.signals.selection_changed.emit(plate.select([bad[0].node_id], replace=True))
            self.set_workspace("support")
            cur = self.tool_host.current_tool()
            if cur is None or cur.tool_id != "support_auto":  # повторный вызов закрыл бы инструмент
                self.activate_tool("support_auto")
        return box.clickedButton() is go

    def open_project_file(self, path: Path | str) -> Project:
        loaded = load_project(path)
        self._use_project(loaded)
        self.autosaver.forget()  # о несохранённом в прежнем проекте уже спросили
        self.state.add_recent(path)
        self.show_toast(f"Открыт проект: {Path(path).name}", tone="ok")
        return loaded

    def _use_project(self, project: Project) -> None:
        """Показать другой проект вместо нынешнего."""
        self.close_active_tool()
        self.cancel_slice()
        if self._sup_handle is not None:
            self._sup_handle.cancel()
            self._sup_handle = None
        self._slice_after_supports = ""
        self._last_exported_file = ""
        self._disconnect_project_signals(self.project)
        self.project = project
        self.undo_stack.clear()
        self._connect_project_signals(self.project)
        self._sync_all_from_project()
        self._update_window_title()
        self.viewport.fit_view()
        self._queue_support_rebuild()

    # --- Автосохранение ---------------------------------------------------

    def set_autosave_minutes(self, minutes: int) -> None:
        self.autosaver.set_minutes(minutes)
        self.state.set("autosave_min", self.autosaver.minutes)
        self._sync_autosave_menu()

    def _sync_autosave_menu(self) -> None:
        for act in self._autosave_menu.actions():
            act.setChecked(act.data() == self.autosaver.minutes)

    def offer_restore(self) -> bool:
        """Предложить копию работы, оставшуюся после сбоя. `True` — проект восстановлен."""
        for path in self.autosaver.leftovers():
            try:
                info = read_project_manifest(path)
                names = [str(n) for n in info.get("models", [])]
                when = datetime.fromtimestamp(path.stat().st_mtime).strftime("%d.%m в %H:%M")
                answer = self._ask_restore(
                    "В прошлый раз программа закрылась, не сохранив проект.\n\n"
                    f"Есть копия от {when}: {', '.join(names[:3])}"
                    + (f" и ещё {len(names) - 3}" if len(names) > 3 else "")
                    + ".\nВосстановить её?"
                )
                if answer == "no":
                    path.unlink(missing_ok=True)
                if answer != "yes":
                    continue
                project = load_project(path)
            except Exception as exc:  # noqa: BLE001 - копия могла оборваться на полуслове
                aside = path.with_suffix(".bad")
                with contextlib.suppress(OSError):
                    path.replace(aside)
                QMessageBox.warning(self, "Копия не читается", f"Автосохранение повреждено: {exc}\n\nФайл отложен: {aside}")
                continue
            source = Path(str(info.get("project_path") or ""))
            project.project_path = source if source.is_file() else None
            self._use_project(project)
            project.mark_dirty(True)
            if self.autosaver.save_now() and self.autosaver.wait():  # прежнюю копию — только после новой
                path.unlink(missing_ok=True)
            self.show_toast("Работа восстановлена. Сохраните проект", tone="ok", duration_ms=6000)
            return True
        return False

    def _ask_restore(self, text: str) -> str:
        box = QMessageBox(self)
        box.setIcon(QMessageBox.Icon.Question)
        box.setWindowTitle("Восстановить работу")
        box.setText(text)
        yes = box.addButton("Восстановить", QMessageBox.ButtonRole.AcceptRole)
        no = box.addButton("Удалить копию", QMessageBox.ButtonRole.DestructiveRole)
        later = box.addButton("Позже", QMessageBox.ButtonRole.RejectRole)
        box.setDefaultButton(yes)
        box.setEscapeButton(later)
        box.exec()
        return "yes" if box.clickedButton() is yes else "no" if box.clickedButton() is no else "later"

    def save_project_file(self, path: Path | str) -> Path:
        preview_img = self.viewport.grab_preview_image((290, 290))
        preview_rgb = _qimage_to_rgb_array(preview_img)
        dest = save_project(self.project, path, preview_rgb=preview_rgb)
        self.state.add_recent(dest)
        self.autosaver.forget()
        self._update_window_title()
        self._update_process_bar()
        self.show_toast(f"Проект сохранён: {dest.name}", tone="ok")
        return dest

    def _confirm_discard(self) -> bool:
        """Спросить о несохранённой работе. `True` — можно закрывать проект."""
        if not self.project.dirty or not any(p.nodes for p in self.project.plates):
            return True
        box = QMessageBox(self)
        box.setIcon(QMessageBox.Icon.Question)
        box.setWindowTitle("Проект не сохранён")
        box.setText("В проекте есть несохранённые изменения. Сохранить их?")
        save = box.addButton("Сохранить", QMessageBox.ButtonRole.AcceptRole)
        discard = box.addButton("Не сохранять", QMessageBox.ButtonRole.DestructiveRole)
        cancel = box.addButton("Отмена", QMessageBox.ButtonRole.RejectRole)
        box.setDefaultButton(save)
        box.setEscapeButton(cancel)
        box.exec()
        if box.clickedButton() is discard:
            return True
        if box.clickedButton() is not save:
            return False
        try:
            self.save_project_action()
        except Exception as exc:  # noqa: BLE001
            QMessageBox.warning(self, "Ошибка сохранения проекта", str(exc))
        return not self.project.dirty  # окно сохранения могли закрыть без сохранения

    def save_project_action(self) -> None:
        if self.project.project_path is not None:
            self.save_project_file(self.project.project_path)
        else:
            self.save_project_as_dialog()

    def save_project_as_dialog(self) -> None:
        default_name = f"{self.project.name or 'project'}.rproj"
        path, _ = QFileDialog.getSaveFileName(
            self,
            "Сохранить проект (.rproj)",
            default_name,
            "Resin Slicer Project (*.rproj)",
        )
        if not path:
            return
        if not path.lower().endswith(".rproj"):
            path += ".rproj"
        try:
            self.save_project_file(path)
        except Exception as exc:
            QMessageBox.warning(self, "Ошибка сохранения проекта", str(exc))

    def dragEnterEvent(self, event: QDragEnterEvent) -> None:
        md = event.mimeData()
        if md is not None and md.hasUrls():
            for u in md.urls():
                if u.isLocalFile() and Path(u.toLocalFile()).suffix.lower() in _DROP_EXTS:
                    event.acceptProposedAction()
                    return
        event.ignore()

    def dropEvent(self, event: QDropEvent) -> None:
        md = event.mimeData()
        if md is None or not md.hasUrls():
            return
        paths = [
            u.toLocalFile()
            for u in md.urls()
            if u.isLocalFile() and Path(u.toLocalFile()).suffix.lower() in _DROP_EXTS
        ]
        if paths:
            self.load_paths(paths)
            event.acceptProposedAction()

    # ------------------------------------------------------------------
    # Async Slicing via JobManager (SLICE lane)
    # ------------------------------------------------------------------

    def start_slice(self) -> JobHandle | None:
        """Start asynchronous slicing of the active plate via `JobManager` (`SLICE` lane)."""
        plate = self.project.active_plate()
        visible = [n for n in plate.nodes if n.visible]
        if not visible:
            self.show_toast("Добавьте хотя бы одну видимую модель на стол", tone="warn")
            return None
        if any(n.supports_delta() is not None for n in visible):
            self._slice_after_supports = plate.plate_id
            if self._sup_handle is None:
                self._rebuild_supports()
            self.set_status("Сначала перестрою опоры, потом нарежу…")
            return None

        if not self._confirm_out_of_bounds(plate):
            self.set_status("Нарезка не начата: модель выходит за область печати")
            return None
        if not self._confirm_stale_supports(plate):
            self.set_status("Нарезка не начата: опоры стоят от прежнего положения модели")
            return None

        plate_id = plate.plate_id
        project = self.project
        source_sig = plate_signature(project, plate_id)
        printer = copy.deepcopy(self.project.printer)
        settings = copy.deepcopy(self.project.settings)
        support_profile = copy.deepcopy(self.project.support_profile)
        z_max_mm = plate.max_z_mm()
        estimate_snapshot = self.project.estimate_plate(plate_id)

        # Snapshot inputs on main thread so worker is completely thread-safe
        support_graphs: list[tuple[str, SupportGraph]] = []  # их сетка строится уже в потоке
        inputs = _build_slice_inputs_for_plate(plate, self.engine, support_profile, support_graphs)
        if not inputs:
            self.show_toast("Нет геометрии для нарезки", tone="warn")
            return None

        self.slice_panel.set_busy(True, 0.0, "Подготовка нарезки...")
        self.process_bar.set_active("slice", mark_previous_done=True)
        self.set_status("Нарезка слоёв...")

        def _slice_worker(progress_cb, cancel_flag):
            z_centers, l_heights, exposures = self.engine.compute_z_schedule(z_max_mm, settings)
            opts = SliceOpts.from_settings(settings, printer)
            for nid, graph in support_graphs:
                sv, sf = self.engine.build_support_mesh(graph, support_profile)
                if len(sf) > 0:
                    inputs.append(
                        SliceInput(
                            node_id=f"{nid}__supports", verts=sv, faces=sf, consistent_winding=True, is_support=True
                        )
                    )
            res = self.engine.slice_plate(
                inputs,
                z_centers,
                printer.res_xy,
                printer.pixel_mm,
                opts,
                progress_cb=lambda f, m: progress_cb(f * 0.90, m),
                cancel_flag=cancel_flag,
                layer_heights=l_heights,
                exposures=exposures,
            )

            # Fast suction-cup check on primary model inputs
            suction_hits = []
            for inp in inputs:
                if inp.is_support or cancel_flag.is_set():
                    continue
                try:
                    hits = self.engine.detect_suction_cups(
                        inp.verts,
                        inp.faces,
                        holes=inp.holes,
                        layer_h=max(0.1, float(settings.layer_height_mm) * 4.0),
                        voxel_mm=0.8,
                        cancel_flag=cancel_flag,
                    )
                    suction_hits.extend(hits)
                except Exception:
                    pass
            res.suction_cups = suction_hits
            estimate_snapshot.layer_count = len(res.layers)
            estimate_snapshot.island_count = len(res.islands)
            estimate_snapshot.island_danger = sum(hit.dangerous for hit in res.islands)
            estimate_snapshot.suction_count = len(res.suction_cups)
            res.estimate = estimate_snapshot
            progress_cb(1.0, "Нарезка завершена")
            return res

        def _on_progress(frac: float, msg: str) -> None:
            self.slice_panel.set_busy(True, frac, msg)

        def _on_finished(res: SliceResult) -> None:
            self._slice_handle = None
            self.slice_panel.set_busy(False)
            if self.project is not project or project.get_plate(plate_id) is None:
                self.set_status("Нарезка отброшена: стол или проект уже закрыты")
                return
            stack = SliceStack.from_slice_result(res)
            stack.source_sig = source_sig
            project.set_slice_stack(plate_id, stack)
            if project.active_plate_id != plate_id:
                self.show_toast(f"Стол «{plate.name}» нарезан: {stack.layer_count} слоёв", tone="ok")
                return
            if not slice_is_fresh(project, plate_id):  # модель правили, пока шла нарезка
                self._sync_slice_freshness()
                self.show_toast("Пока шла нарезка, модель изменилась — нарежьте заново", tone="warn")
                return
            self.set_workspace("slice")
            self.layer_preview.set_slice_result(res)
            self._sync_clip_scrubber_from_stack(stack)
            if stack.layer_count > 0:
                self._apply_layer_to_3d_viewport(0)
            self._update_process_bar()
            danger = sum(hit.dangerous for hit in stack.islands)
            self.set_status(
                f"Нарезано {stack.layer_count} сл. · Опасных островов: {danger} (всего {len(stack.islands)})"
                f" · Присосок: {len(stack.suction_cups)}"
            )
            self.show_toast(
                f"Нарезка завершена: {stack.layer_count} слоёв"
                + (f". Островов без опоры: {danger} — «Анализ» → «Островки»" if danger else ""),
                tone="warn" if danger else "ok",
            )

        def _on_error(exc: Exception) -> None:
            self._slice_handle = None
            self.slice_panel.set_busy(False)
            self.process_bar.set_stage_state("slice", "error")
            self.set_status(f"Ошибка нарезки: {exc}")
            self.show_toast(f"Ошибка нарезки: {exc}", tone="error")

        def _on_cancelled() -> None:
            self._slice_handle = None
            self.slice_panel.set_busy(False)
            self.set_status("Нарезка отменена")
            self.show_toast("Нарезка отменена", tone="info")

        self._slice_handle = self.job_manager.submit(
            JobLane.SLICE,
            _slice_worker,
            label="Slice Plate",
            on_progress=_on_progress,
            on_finished=_on_finished,
            on_error=_on_error,
            on_cancelled=_on_cancelled,
        )
        return self._slice_handle

    def cancel_slice(self) -> None:
        if self._slice_handle is not None and not self._slice_handle.is_done:
            self._slice_handle.cancel()

    # ------------------------------------------------------------------
    # Dialog Launchers
    # ------------------------------------------------------------------

    def open_settings_dialog(self, initial_tab: int = 0) -> SettingsDialog:
        dlg = SettingsDialog(self.project, self.profile_store, initial_tab=initial_tab, parent=self)
        dlg.exec()
        return dlg

    def open_printer_manager_dialog(self) -> PrinterManagerDialog:
        dlg = PrinterManagerDialog(self.project, self.profile_store, parent=self)
        dlg.exec()
        self.slice_panel.refresh_profiles()
        return dlg

    def open_export_dialog(self) -> ExportDialog | None:
        stack = self.project.get_slice_stack()
        if stack is None:
            self.show_toast("Сначала выполните нарезку (SLICE)", tone="warn")
            return None
        if stack.loaded_from:
            self.show_toast("Это просмотр уже готового файла — записывать его заново не нужно", tone="info")
            return None
        if not slice_is_fresh(self.project):
            self._sync_slice_freshness()
            self.show_toast("После нарезки сцена изменилась — сначала нарежьте заново", tone="warn")
            return None
        try:
            refresh_exposures(stack, self.project.settings)
        except ValueError as exc:
            self.show_toast(str(exc), tone="error")
            return None
        preview_rgb = _qimage_to_rgb_array(self.viewport.grab_preview_image((448, 336)))
        dlg = ExportDialog(
            self.project,
            stack,
            self.job_manager,
            registry=self.exporter_registry,
            preview_rgb=preview_rgb,
            default_dir=self._export_dir(),
            parent=self,
        )
        if dlg.exec() == ExportDialog.DialogCode.Accepted and dlg.exported_path is not None:
            self._last_exported_file = str(dlg.exported_path)
            self._last_export_state = (plate_signature(self.project), repr(self.project.settings))
            self._update_process_bar()
            self.show_toast(f"Экспортировано: {dlg.exported_path.name}", tone="ok")
        return dlg

    def _export_is_current(self) -> bool:
        """Записан ли последний файл по нынешней сцене и нынешним настройкам."""
        if not self._last_exported_file:
            return False
        return self._last_export_state == (plate_signature(self.project), repr(self.project.settings))

    def _export_dir(self) -> str:
        """Папка прошлого экспорта, иначе папка проекта, иначе папка самой модели."""
        sources = [n.source_path for n in self.project.active_plate().nodes]
        for f in (self._last_exported_file, self.project.project_path, *sources):
            if f and Path(f).parent.is_dir():
                return str(Path(f).resolve().parent)
        return ""

    def open_sdcp_dialog(self) -> SDCPDialog:
        dlg = SDCPDialog(
            self.project,
            self.job_manager,
            initial_file=self._last_exported_file if self._export_is_current() else "",
            parent=self,
        )
        dlg.exec()
        return dlg

    def open_rd_calibrator_dialog(self) -> RDCalibratorDialog:
        dlg = RDCalibratorDialog(self.project, registry=self.exporter_registry, parent=self)
        dlg.rerf_loaded.connect(self._on_rerf_loaded)
        dlg.exec()
        return dlg

    def _on_rerf_loaded(self, rerf: RERFPlateResult) -> None:
        stack = SliceStack(
            layers=list(rerf.layers),
            res_xy=rerf.res_xy,
            pixel_mm=rerf.pixel_mm,
            layer_heights_mm=[rerf.layer_height_mm] * len(rerf.layers),
            estimate=EstimateInfo(
                layer_count=len(rerf.layers),
                height_mm=round(len(rerf.layers) * rerf.layer_height_mm, 3),
            ),
            backend="rd-calibrator",
        )
        self.project.set_slice_stack(self.project.active_plate_id, stack)
        self.set_workspace("slice")
        self.show_toast(f"R_E_R_F загружен в предпросмотр ({len(rerf.zones)} зон)", tone="ok")

    # ------------------------------------------------------------------
    # Status, Toast, Language & About
    # ------------------------------------------------------------------

    def set_status(self, message: str, _timeout_ms: int = 0) -> None:
        self.status_msg_label.setText(message)

    def show_toast(self, message: str, tone: str = "info", duration_ms: int = 3200) -> None:
        self.toast.show_toast(message, tone=tone, duration_ms=duration_ms)

    def _switch_language(self, lang: str) -> None:
        set_language(lang)
        self.show_toast(f"Язык переключён: {get_language().upper()}", tone="info")

    def step_layer(self, delta: int) -> bool:
        """Стрелки: слой выше или ниже. Вне просмотра слоёв клавиша свободна (`False`)."""
        scrubber = self.layer_preview.scrubber
        if self._workspace_mode != "slice" or scrubber.layer_count() == 0:
            return False
        scrubber.set_layer(scrubber.current_layer() + delta)
        return True

    def hotkey_groups(self) -> list[tuple[str, list[tuple[str, str]]]]:
        """Клавиши и мышь по разделам. Клавиши берутся из самих действий, поэтому список не устаревает."""
        fmt = QKeySequence.SequenceFormat.NativeText
        by_prefix: dict[str, list[tuple[str, str]]] = {}
        for name, act in self.actions.all_actions().items():
            if not act.shortcut().isEmpty():
                row = (act.shortcut().toString(fmt), act.text().rstrip("."))
                by_prefix.setdefault(name.split(".")[0], []).append(row)
        mouse = [
            ("Левая кнопка", "Выбрать модель; с Ctrl — добавить к выбранным; протянуть по пустому месту — рамкой"),
            ("Правая кнопка", "Протянуть — вращать вид; щёлкнуть — меню модели"),
            ("Средняя кнопка", "Сдвинуть вид; то же самое — Shift и правая кнопка"),
            ("Колесо", "Приблизить и отдалить к месту под курсором"),
            ("Shift", "Держать, пока тянете стрелки или кольца на модели: ровный шаг"),
        ]
        canvas = [
            ("Пробел", "Держать и тянуть — сдвинуть картинку слоя"),
            ("[  ]", "Кисть меньше и больше"),
            ("Ctrl+Z  Ctrl+Y", "Отменить и вернуть правку слоя"),
        ]
        return [
            ("Мышь в 3D-виде", mouse),
            ("Модели", by_prefix.get("edit", []) + by_prefix.get("nav", [])),
            ("Стрелки, кольца и кубики на модели", by_prefix.get("gizmo", [])),
            ("Вид", by_prefix.get("view", [])),
            ("Просмотр слоёв", by_prefix.get("layer", []) + canvas),
            ("Файл и справка", by_prefix.get("file", []) + by_prefix.get("help", [])),
        ]

    def show_hotkeys(self) -> None:
        HotkeysDialog(self.hotkey_groups(), self).exec()

    def _show_about(self) -> None:
        QMessageBox.about(
            self,
            "О программе Resin Slicer v2",
            f"<b>Resin Slicer v2</b><br>"
            f"Движок: <code>{self.engine.backend_name}</code><br>"
            f"Форматы экспорта: .goo, .sl1s, .sl1, .pwmb, PNG Stack / ZIP<br>"
            f"Поддержка Custom R&D принтеров, R_E_R_F, SDCP v3.0.0 LAN.<br><br>"
            f"Лицензия GNU AGPL 3.0, без гарантий. Полный текст в файле LICENSE.<br>"
            f'Исходный код: <a href="{SOURCE_URL}">{SOURCE_URL.removeprefix("https://")}</a>',
        )

    def closeEvent(self, event) -> None:
        if not self._confirm_discard():
            event.ignore()
            return
        self.autosaver.close()
        self.job_manager.cancel_all()
        self.job_manager.wait_for_done(2000)
        super().closeEvent(event)


__all__ = ["MainWindow", "WORKSPACE_MODES"]
