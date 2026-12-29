"""Auto Supports (`SupportsAutoTool`) and Magic Support 1-Click Pipeline (`SupportsMagicTool`)."""
from __future__ import annotations

import copy
from contextlib import nullcontext
from dataclasses import replace

import numpy as np
from PySide6.QtWidgets import (
    QCheckBox,
    QHBoxLayout,
    QLabel,
    QPlainTextEdit,
    QProgressBar,
    QPushButton,
    QVBoxLayout,
    QWidget,
)

from slicer.engine.contracts import JobHandle, hole_specs
from slicer.engine.support_builder import (
    MagicSupportResult,
    clear_holes,
    drop_detached,
    magic_support_pipeline,
    rebuild_supports,
)
from slicer.model.contracts import SupportGraph, SupportNodeKind, SupportProfile, Transform
from slicer.model.scene import BuildPlate, ModelNode, compute_mesh_sha256
from slicer.model.undo import Command, SupportsCommand, TransformCommand
from slicer.ui.common.icons import icon as load_icon
from slicer.ui.common.theme import mono_font
from slicer.ui.common.widgets import CollapsibleSection, LabeledRow, SliderSpin
from slicer.ui.tools.prepare._helpers import ReplaceMeshCommand
from slicer.ui.tools.tool_base import ToolBase, ToolContext
from slicer.ui.viewport.gizmos import euler_matrix, matrix_to_euler_deg
from slicer.ui.viewport.mesh_gpu import MeshGPUData, _build_mesh_gpu_data

from ._common import (
    active_plate,
    commit_support_graph,
    current_profile,
    hole_note,
    node_mesh_arrays,
    submit_compute_job,
    sync_viewport,
    target_node,
)
from .profile_box import SupportProfileBox


def _spacing_to_density(spacing_mm: float) -> float:
    # Map spacing [1.0..10.0 mm] -> density [100%..10%] intuitively
    return max(10.0, min(100.0, round(100.0 - (spacing_mm - 1.0) * 10.0, 1)))


def _density_to_spacing(density_pct: float) -> float:
    return max(1.0, min(10.0, round(1.0 + (100.0 - density_pct) / 10.0, 2)))


# ---------------------------------------------------------------------------
# SupportsAutoTool
# ---------------------------------------------------------------------------


class SupportsAutoTool(ToolBase):
    """Automatic support generator (`tool_id='support_auto'`) running on `JobLane.COMPUTE`."""

    tool_id = "support_auto"
    title = "Авто-поддержки"
    category = "supports"

    def __init__(self, ctx: ToolContext, parent: QWidget | None = None) -> None:
        super().__init__(ctx, parent)
        self._active_job: JobHandle | None = None
        self._syncing = False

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

        sec = CollapsibleSection("Параметры генерации", expanded=True, parent=self)
        prof = current_profile(ctx)
        self.sp_density = SliderSpin(
            10.0, 100.0, _spacing_to_density(prof.spacing), step=5.0, decimals=0, suffix=" %"
        )
        self.sp_spacing = SliderSpin(0.8, 12.0, prof.spacing, step=0.25, decimals=2, suffix=" мм")
        self.sp_angle = SliderSpin(15.0, 75.0, prof.angle, step=1.0, decimals=0, suffix=" °")
        self.sp_lift = SliderSpin(0.0, 25.0, prof.lift, step=0.5, decimals=1, suffix=" мм")

        self.sp_density.value_changed.connect(self._on_density_changed)
        self.sp_spacing.value_changed.connect(self._on_spacing_changed)

        self.sp_tips = SliderSpin(0.05, 1.0, prof.tips_h or 0.2, step=0.05, decimals=2, suffix=" мм")
        self.cb_tips = QCheckBox("Подпирать висящие выступы", sec)
        self.cb_tips.setToolTip(
            "Мелкие выступы снизу модели, которые иначе начали бы печататься в воздухе.\n"
            "«Выступ от» — сколько миллиметров он висит, пока не срастётся с деталью."
        )
        self.cb_tips.toggled.connect(self.sp_tips.setEnabled)
        self.cb_tips.setChecked(prof.tips_h > 0)
        self.sp_tips.setEnabled(prof.tips_h > 0)

        self.cb_preserve_manual = QCheckBox("Сохранить уже стоящие поддержки", sec)
        self.cb_preserve_manual.setChecked(True)
        self.cb_trees = QCheckBox("Объединять в деревья", sec)
        self.cb_trees.setChecked(bool(prof.tree_enabled))
        self.cb_braces = QCheckBox("Авто-связи между стойками и деревьями", sec)
        self.cb_braces.setChecked(bool(prof.brace_auto))
        self.cb_raft = QCheckBox("Добавить рафт", sec)
        self.cb_raft.setChecked(bool(prof.raft))

        sec.add_widget(LabeledRow("Плотность:", self.sp_density, label_width=102))
        sec.add_widget(LabeledRow("Шаг опор:", self.sp_spacing, label_width=102))
        sec.add_widget(LabeledRow("Угол свеса:", self.sp_angle, label_width=102))
        sec.add_widget(LabeledRow("Подъём Z:", self.sp_lift, label_width=102))
        sec.add_widget(self.cb_tips)
        sec.add_widget(LabeledRow("Выступ от:", self.sp_tips, label_width=102))
        sec.add_widget(self.cb_preserve_manual)
        sec.add_widget(self.cb_trees)
        sec.add_widget(self.cb_braces)
        sec.add_widget(self.cb_raft)
        root.addWidget(sec)

        self.progress = QProgressBar(self)
        self.progress.setRange(0, 100)
        self.progress.setVisible(False)
        root.addWidget(self.progress)

        self.btn_cancel_job = QPushButton("Отменить", self)
        self.btn_cancel_job.setVisible(False)
        self.btn_cancel_job.clicked.connect(self._cancel_active_job)
        root.addWidget(self.btn_cancel_job)

        btn_row = QHBoxLayout()
        btn_row.setSpacing(6)
        self.btn_generate = QPushButton("Сгенерировать", self)
        self.btn_generate.setIcon(load_icon("support_auto", size=15))
        self.btn_generate.setProperty("accent", True)
        self.btn_generate.clicked.connect(self.generate)

        self.btn_clear = QPushButton("Очистить все", self)
        self.btn_clear.setIcon(load_icon("delete", size=14))
        self.btn_clear.setProperty("danger", True)
        self.btn_clear.clicked.connect(self.clear_supports)

        btn_row.addWidget(self.btn_generate, 1)
        btn_row.addWidget(self.btn_clear, 0)
        root.addLayout(btn_row)
        root.addStretch(1)

    def _on_profile_changed(self, sp: SupportProfile) -> None:
        self._syncing = True
        try:
            self.sp_spacing.set_value(sp.spacing, emit=False)
            self.sp_density.set_value(_spacing_to_density(sp.spacing), emit=False)
            self.sp_angle.set_value(sp.angle, emit=False)
            self.sp_lift.set_value(sp.lift, emit=False)
            self.cb_trees.setChecked(bool(sp.tree_enabled))
            self.cb_braces.setChecked(bool(sp.brace_auto))
            self.cb_raft.setChecked(bool(sp.raft))
            self.cb_tips.setChecked(sp.tips_h > 0)
            if sp.tips_h > 0:
                self.sp_tips.set_value(sp.tips_h, emit=False)
        finally:
            self._syncing = False

    def _on_density_changed(self, val: float) -> None:
        if self._syncing:
            return
        self._syncing = True
        try:
            self.sp_spacing.set_value(_density_to_spacing(val), emit=False)
        finally:
            self._syncing = False

    def _on_spacing_changed(self, val: float) -> None:
        if self._syncing:
            return
        self._syncing = True
        try:
            self.sp_density.set_value(_spacing_to_density(val), emit=False)
        finally:
            self._syncing = False

    def _cancel_active_job(self) -> None:
        if self._active_job is not None:
            self._active_job.cancel()
            self._active_job = None

    def activate(self) -> None:
        super().activate()
        if self.ctx.project is not None:
            self.profile_box.set_profile(self.ctx.project.support_profile, emit=False)
            self._on_profile_changed(self.profile_box.current_profile())

    def deactivate(self) -> None:
        self._cancel_active_job()
        super().deactivate()

    def build_effective_profile(self) -> SupportProfile:
        prof = self.profile_box.current_profile()
        prof.spacing = float(self.sp_spacing.value())
        prof.angle = float(self.sp_angle.value())
        prof.lift = float(self.sp_lift.value())
        prof.tree_enabled = self.cb_trees.isChecked()
        prof.brace_auto = self.cb_braces.isChecked()
        prof.raft = self.cb_raft.isChecked()
        prof.tips_h = float(self.sp_tips.value()) if self.cb_tips.isChecked() else 0.0
        return prof

    def generate(self) -> JobHandle | None:
        """Asynchronously generate auto supports for the active target model."""
        node = target_node(self.ctx)
        plate = active_plate(self.ctx)
        if node is None or plate is None:
            self.ctx.set_status("Нет активной модели для генерации поддержек", 3000)
            return None

        self._cancel_active_job()
        prof = self.build_effective_profile()
        preserve = self.cb_preserve_manual.isChecked()

        before_tf = copy.deepcopy(node.transform)
        after_tf = copy.deepcopy(before_tf)
        need_lift = prof.lift > 0.0 and before_tf.lift_mm < prof.lift - 0.05
        if need_lift:
            after_tf.lift_mm = float(prof.lift)

        # Build lifted mesh vertices for compute thread (without mutating scene prematurely)
        sim_node = node.clone(new_name=node.name)
        if need_lift:
            sim_node.set_transform(after_tf)
        verts, faces = node_mesh_arrays(sim_node)
        pose = sim_node.pose()  # опоры считаются для этого положения; модель тем временем могут сдвинуть
        was_stale = bool(node.supports_stale)
        delta = sim_node.supports_delta() if was_stale else None

        existing_graph = copy.deepcopy(node.supports) if (preserve and not node.supports.is_empty()) else None
        if existing_graph is not None and need_lift and delta is None:
            dz = after_tf.lift_mm - before_tf.lift_mm
            for sn in existing_graph.nodes:
                if str(sn.kind) != "foot":
                    sn.pos = (sn.pos[0], sn.pos[1], sn.pos[2] + dz)

        engine = self.ctx.engine
        nid = node.node_id
        pid = plate.plate_id
        dropped = [0]
        holes = hole_specs(sim_node)
        at_holes: dict[str, int] = {}

        def _worker(progress_cb, cancel_flag) -> SupportGraph:
            graph, info = clear_holes(verts, faces, _generate(progress_cb, cancel_flag), holes, prof)
            at_holes.update(info)
            return graph

        def _generate(progress_cb, cancel_flag) -> SupportGraph:
            nonlocal existing_graph
            if existing_graph is not None and delta is not None:
                # Модель повернули только что: прежние опоры сначала переезжают вместе с ней
                existing_graph, info = rebuild_supports(verts, faces, existing_graph, delta, prof, refill=False)
                dropped[0] = info["removed"]
            elif existing_graph is not None and was_stale:
                # Модель повернули: опоры, которые её больше не касаются, сохранять нельзя
                existing_graph, dropped[0] = drop_detached(existing_graph, verts, faces)
            if engine is not None and hasattr(engine, "generate_auto"):
                return engine.generate_auto(
                    verts,
                    faces,
                    prof,
                    existing=existing_graph,
                    progress_cb=progress_cb,
                    cancel_flag=cancel_flag,
                )
            from slicer.engine.adapters import generate_auto_supports

            return generate_auto_supports(
                verts,
                faces,
                prof,
                existing=existing_graph,
                progress_cb=progress_cb,
                cancel_flag=cancel_flag,
            )

        def _on_done(graph: SupportGraph) -> None:
            self._active_job = None
            pl = self.ctx.project.get_plate(pid) if self.ctx.project is not None else None
            nd = pl.get_node(nid) if pl is not None else None
            if nd is None or pl is None:
                return

            now = copy.deepcopy(nd.transform)
            lifted = copy.deepcopy(now)
            if need_lift and now.lift_mm < prof.lift - 0.05:
                lifted.lift_mm = float(prof.lift)

            def _commit() -> None:
                if lifted != now:
                    tcmd = TransformCommand(
                        self.ctx.project,
                        pid,
                        {nid: now},
                        {nid: lifted},
                        label="Подъём под поддержки",
                    )
                    if self.ctx.undo_stack is not None:
                        self.ctx.undo_stack.push(tcmd, execute=True)
                    else:
                        tcmd.execute()
                scmd = SupportsCommand(
                    self.ctx.project,
                    pid,
                    nid,
                    nd.supports,
                    graph,
                    label="Авто-поддержки",
                    auto_profile=prof if not graph.is_empty() else None,
                    origin=pose,
                )
                if self.ctx.undo_stack is not None:
                    self.ctx.undo_stack.push(scmd, execute=True)
                else:
                    scmd.execute()

            if self.ctx.undo_stack is not None and need_lift:
                with self.ctx.undo_stack.transaction("Авто-поддержки"):
                    _commit()
            else:
                _commit()

            if {h.id for h in hole_specs(nd)} != {h.id for h in holes}:
                nd.recheck_supports()  # пока считали, просверлили или убрали отверстие
                self.ctx.project.signals.supports_changed.emit(nid)
            sync_viewport(self.ctx)
            n_tips = sum(1 for n in graph.nodes if str(n.kind) == "tip")
            note = f" · убрано старых, не касавшихся модели: {dropped[0]}" if dropped[0] else ""
            self.ctx.set_status(f"Авто-поддержки готовы: {n_tips} точек контакта{note}{hole_note(at_holes)}", 4000)

        self._active_job = submit_compute_job(
            self.ctx,
            _worker,
            label="Авто-поддержки",
            on_finished=_on_done,
            progress_bar=self.progress,
            cancel_btn=self.btn_cancel_job,
        )
        return self._active_job

    def clear_supports(self) -> None:
        node = target_node(self.ctx)
        if node is None or node.supports.is_empty():
            return
        before = copy.deepcopy(node.supports)
        after = SupportGraph(profile_name=before.profile_name)
        commit_support_graph(self.ctx, node, before, after, label="Очистить поддержки")
        self.ctx.set_status("Все поддержки удалены", 2500)

    def apply(self) -> None:
        self.generate()


# ---------------------------------------------------------------------------
# SupportsMagicTool (Magic Support "В один клик")
# ---------------------------------------------------------------------------


def _hand_spots(node: ModelNode) -> np.ndarray:
    """Где на модели стоят ручные опоры — в координатах её сетки: от места и поворота на столе они не зависят."""
    delta = node.supports_delta()
    m = np.linalg.inv(node.world_matrix_f64()) @ (np.eye(4) if delta is None else delta)
    hands = [
        n.pos for n in node.supports.nodes
        if n.kind == SupportNodeKind.TIP and n.id.startswith("m") and n.normal[2] <= 0.5
    ]
    return np.array(hands, dtype=np.float64).reshape(-1, 3) @ m[:3, :3].T + m[:3, 3]


def _was_changed(start: ModelNode, node: ModelNode) -> bool:
    """Модель изменили так, что опоры, посчитанные для `start`, ей не подходят. Сдвиг по столу не в счёт."""

    def shape(tf: Transform) -> Transform:
        return replace(tf, pos_xyz=(0.0, 0.0, tf.pos_xyz[2]))

    if node.locked or node.source_mesh is not start.source_mesh or shape(node.transform) != shape(start.transform):
        return True
    was, now = _hand_spots(start), _hand_spots(node)

    def lost(a: np.ndarray, b: np.ndarray) -> bool:
        return any(not len(b) or np.linalg.norm(b - p, axis=1).min() > 0.1 for p in a)

    # Модель повернули перед самым запуском: её опоры тем временем перестроила сама программа, и лишние исчезли
    return lost(now, was) or (not start.supports_stale and lost(was, now))


class SupportsMagicTool(ToolBase):
    """Magic Support 1-click multi-step pipeline (`tool_id='support_magic'`)."""

    tool_id = "support_magic"
    title = "Магическая поддержка"
    category = "supports"

    def __init__(self, ctx: ToolContext, parent: QWidget | None = None) -> None:
        super().__init__(ctx, parent)
        self._active_job: JobHandle | None = None
        self._last_result: MagicSupportResult | None = None

        root = QVBoxLayout(self)
        root.setContentsMargins(6, 6, 6, 6)
        root.setSpacing(6)

        self.profile_box = SupportProfileBox(
            project=ctx.project,
            show_complexity=False,
            show_actions=False,
            parent=self,
        )
        root.addWidget(self.profile_box)

        # Toggleable 7-step Magic pipeline checklist
        pipe_sec = CollapsibleSection("Этапы конвейера Magic Support", expanded=True, parent=self)
        self.cb_repair = QCheckBox("1. Ремонт сетки", pipe_sec)
        self.cb_orient = QCheckBox("2. Автоориентация", pipe_sec)
        self.cb_lift = QCheckBox("3. Подъём модели над столом", pipe_sec)
        self.cb_supports = QCheckBox("4. Многоуровневые поддержки", pipe_sec)
        self.cb_trees = QCheckBox("5. Объединение в деревья", pipe_sec)
        self.cb_braces = QCheckBox("6. Поперечные связи", pipe_sec)
        self.cb_raft = QCheckBox("7. Рафт (подошва)", pipe_sec)

        self.cb_repair.setToolTip("Закрыть открытые рёбра и выправить нормали")
        self.cb_orient.setToolTip("Поворот с наименьшими свесами и усилием отрыва")
        self.cb_supports.setToolTip("Тяжёлые, средние и лёгкие опоры — по месту")
        self.cb_braces.setToolTip("Связи между стойками и стволами деревьев")

        for cb in (
            self.cb_repair,
            self.cb_orient,
            self.cb_lift,
            self.cb_supports,
            self.cb_trees,
            self.cb_braces,
            self.cb_raft,
        ):
            cb.setChecked(True)
            pipe_sec.add_widget(cb)

        self.sp_candidates = SliderSpin(8.0, 64.0, 32.0, step=8.0, decimals=0, suffix=" вар.")
        pipe_sec.add_widget(LabeledRow("Варианты ориент.:", self.sp_candidates, label_width=116))
        root.addWidget(pipe_sec)

        self.progress = QProgressBar(self)
        self.progress.setRange(0, 100)
        self.progress.setVisible(False)
        root.addWidget(self.progress)

        self.btn_cancel_job = QPushButton("Отменить", self)
        self.btn_cancel_job.setVisible(False)
        self.btn_cancel_job.clicked.connect(self._cancel_active_job)
        root.addWidget(self.btn_cancel_job)

        self.btn_magic = QPushButton("В один клик (Magic Support)", self)
        self.btn_magic.setIcon(load_icon("support_magic", size=16))
        self.btn_magic.setProperty("accent", True)
        self.btn_magic.setMinimumHeight(32)
        self.btn_magic.clicked.connect(self.run_magic)
        root.addWidget(self.btn_magic)

        log_lbl = QLabel("Журнал выполнения:", self)
        log_lbl.setProperty("muted", True)
        root.addWidget(log_lbl)

        self.log_view = QPlainTextEdit(self)
        self.log_view.setReadOnly(True)
        self.log_view.setFont(mono_font(8.0))
        self.log_view.setMaximumHeight(110)
        self.log_view.setPlaceholderText("Нажмите «В один клик» для запуска конвейера...")
        root.addWidget(self.log_view)
        root.addStretch(1)

    @property
    def last_result(self) -> MagicSupportResult | None:
        return self._last_result

    def step_flags(self) -> dict[str, bool]:
        return {
            "do_repair": self.cb_repair.isChecked(),
            "do_orient": self.cb_orient.isChecked(),
            "do_lift": self.cb_lift.isChecked(),
            "do_supports": self.cb_supports.isChecked(),
            "do_trees": self.cb_trees.isChecked(),
            "do_braces": self.cb_braces.isChecked(),
            "do_raft": self.cb_raft.isChecked(),
        }

    def _cancel_active_job(self) -> None:
        if self._active_job is not None:
            self._active_job.cancel()
            self._active_job = None

    def activate(self) -> None:
        super().activate()
        if self.ctx.project is not None:
            self.profile_box.set_profile(self.ctx.project.support_profile, emit=False)

    def deactivate(self) -> None:
        self._cancel_active_job()
        super().deactivate()

    def run_magic(self) -> JobHandle | None:
        """Run `magic_support_pipeline` asynchronously on `JobLane.COMPUTE`."""
        node = target_node(self.ctx)
        plate = active_plate(self.ctx)
        if node is None or plate is None:
            self.ctx.set_status("Нет модели для «Магии»", 3000)
            return None
        if node.locked:
            self.ctx.set_status("Модель закреплена: сначала снимите замок в списке моделей", 5000)
            return None

        self._cancel_active_job()
        self.log_view.setPlainText("«Магия» считает…")

        prof = self.profile_box.current_profile()
        flags = self.step_flags()
        # С этими же настройками опоры потом добираются после поворота модели
        prof.raft, prof.tree_enabled, prof.brace_auto = flags["do_raft"], flags["do_trees"], flags["do_braces"]
        if not flags["do_supports"]:  # подошва прежних опор тоже требует места под моделью
            flags["do_raft"] = not node.supports.is_empty() and node.supports.raft.enabled
        candidates = int(round(self.sp_candidates.value()))

        start = node.clone(new_name=node.name)  # модель на момент запуска: пока идёт расчёт, её могут изменить
        work_mesh = start.placed_mesh()
        holes = hole_specs(start)
        bed = self.ctx.project.printer.size_xyz
        nid, pid = node.node_id, plate.plate_id
        engine = self.ctx.engine
        run = engine.magic_support if hasattr(engine, "magic_support") else magic_support_pipeline

        def _worker(progress_cb, cancel_flag) -> tuple[MagicSupportResult, MeshGPUData | None]:
            hands, delta = start.supports, start.supports_delta()
            if start.supports_stale and delta is None:  # для какого положения стояли опоры, неизвестно
                hands, _gone = drop_detached(hands, work_mesh.vertices, work_mesh.faces)
            res = run(
                work_mesh,
                prof,
                **flags,
                orient_candidates=candidates,
                holes=holes,
                bed_mm=bed,
                axes=euler_matrix(*start.transform.rot_deg_xyz),
                hands=hands,
                hands_delta=delta,
                build_mesh=False,
                own_cavity=start.own_cavity,
                progress_cb=progress_cb,
                cancel_flag=cancel_flag,
            )
            if res.repaired is None:
                return res, None
            # Исправленная сетка — в координатах модели; объём и показ считаются здесь, чтобы окно не замирало
            fixed = res.repaired
            fixed.apply_transform(np.linalg.inv(start.world_matrix_f64()))
            _ = fixed.volume
            return res, _build_mesh_gpu_data(compute_mesh_sha256(fixed), fixed)

        def _on_done(done: tuple[MagicSupportResult, MeshGPUData | None]) -> None:
            res, shown = done
            self._active_job = None
            self._last_result = res
            self.log_view.setPlainText("\n".join(res.steps_log))
            pl = self.ctx.project.get_plate(pid)
            nd = pl.get_node(nid) if pl is not None else None
            if nd is None or pl is None:
                return
            if _was_changed(start, nd):
                text = "Модель изменили, пока считала «Магия», поэтому всё осталось как есть. Запустите её ещё раз"
            else:
                if shown is not None and self.ctx.viewport is not None:
                    self.ctx.viewport.adopt_mesh_data(shown)
                text = self._commit(pl, nd, start, res, flags, prof)
            self.log_view.appendPlainText(text)
            self.ctx.set_status(text, 8000)

        def _on_error(exc: Exception) -> None:
            self._active_job = None
            self.log_view.setPlainText(f"Не получилось: {exc}")

        def _on_cancelled() -> None:
            if self._active_job is None:  # иначе уже идёт следующий расчёт
                self.log_view.setPlainText("Отменено, модель не изменилась")

        self._active_job = submit_compute_job(
            self.ctx,
            _worker,
            label="Магическая поддержка",
            on_finished=_on_done,
            on_error=_on_error,
            on_cancelled=_on_cancelled,
            progress_bar=self.progress,
            cancel_btn=self.btn_cancel_job,
        )
        return self._active_job

    def _commit(
        self, plate: BuildPlate, node: ModelNode, start: ModelNode, res: MagicSupportResult,
        flags: dict[str, bool], prof: SupportProfile,
    ) -> str:
        """Перенести итог в сцену одним шагом отмены и вернуть строку о том, что получилось."""
        project, undo = self.ctx.project, self.ctx.undo_stack
        now = node.transform
        after = copy.deepcopy(now)
        if flags["do_lift"]:
            after.lift_mm = float(res.lift_mm)
            after.pos_xyz = (now.pos_xyz[0], now.pos_xyz[1], 0.0)

        # Пока шёл расчёт, модель могли сдвинуть по столу: итог встаёт на её новое место
        away = np.subtract(now.pos_xyz, start.transform.pos_xyz)[:2]
        crowded, turned = False, not np.allclose(res.turn, np.eye(3), atol=1e-9)
        if turned:
            after.rot_deg_xyz = matrix_to_euler_deg(res.turn @ euler_matrix(*now.rot_deg_xyz))
            lo, hi = (b[:2] + away for b in res.mesh.bounds)
            boxes = [(lo, hi)]
            feet = [n.pos[:2] for n in res.graph.nodes if n.kind == SupportNodeKind.FOOT]
            if feet:
                pad = 0.5 * prof.foot_d + (prof.raft_margin if prof.raft else 0.0)
                boxes.insert(
                    0, (np.minimum(lo, np.min(feet, axis=0) + away - pad), np.maximum(hi, np.max(feet, axis=0) + away + pad))
                )
            dx, dy, crowded = plate.place_after_turn(node, boxes, project.printer)
            after.pos_xyz = (after.pos_xyz[0] + dx, after.pos_xyz[1] + dy, after.pos_xyz[2])
        moved = np.subtract(after.pos_xyz, now.pos_xyz)[:2]
        for n in res.graph.nodes:
            n.pos = (float(n.pos[0] + away[0] + moved[0]), float(n.pos[1] + away[1] + moved[1]), n.pos[2])

        def push(cmd: Command) -> None:
            if undo is not None:
                undo.push(cmd, execute=True)
            else:
                cmd.execute()

        pid, nid = plate.plate_id, node.node_id
        with undo.transaction("Магическая поддержка") if undo is not None else nullcontext():
            if res.repaired is not None:
                push(ReplaceMeshCommand(project, pid, nid, res.repaired, label="Ремонт сетки"))
            if after != now:
                push(TransformCommand(project, pid, {nid: now}, {nid: after}, label="Поворот и подъём"))
            if flags["do_supports"]:
                push(
                    SupportsCommand(
                        project, pid, nid, node.supports, res.graph, after_stale=False, label="Опоры",
                        auto_profile=prof if not res.graph.is_empty() else None,
                    )
                )
        if {h.id for h in hole_specs(node)} != {h.id for h in res.holes}:
            node.recheck_supports()  # пока считали, просверлили или убрали отверстие
            project.signals.supports_changed.emit(nid)
        sync_viewport(self.ctx)

        did = []
        if flags["do_supports"]:
            did.append(f"опор {sum(n.kind == SupportNodeKind.TIP and n.normal[2] <= 0.5 for n in res.graph.nodes)}")
        if flags["do_lift"]:
            did.append(f"подъём {res.lift_mm:.1f} мм")
        if res.repaired is not None:
            did.append("сетка исправлена" if "summary" in res.repair_report else "залиты полости с тонкой стенкой")
        text = "«Магия» готова: " + (", ".join(did) or ("модель повёрнута" if turned else "менять было нечего"))
        if res.info.get("hands_lost"):
            text += f" · ручных не вернулось: {res.info['hands_lost']} (смотрят вверх или нет места)"
        text += hole_note({**res.info, "hole_manual": 0})
        if crowded:
            text += " · свободного места на столе нет, модели пересекаются: нужна авто-расстановка"
        elif np.hypot(*moved) > 1e-6:
            text += " · сдвинута: на прежнем месте тесно"
        if not node.fits_on_bed(project.printer, tol=0.02):
            big = (np.subtract(node.extents_xyz(), project.printer.size_xyz) > 0.02).any()
            text += " · модель не влезает на стол" if big else " · модель выходит за край области печати"
        return text

    def apply(self) -> None:
        self.run_magic()
