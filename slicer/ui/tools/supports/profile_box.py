"""Reusable Support Profile selector & manager widget (`SupportProfileBox`)."""
from __future__ import annotations

import copy
from pathlib import Path
from typing import Any

from PySide6.QtCore import Qt, Signal
from PySide6.QtWidgets import (
    QComboBox,
    QFileDialog,
    QFrame,
    QGridLayout,
    QHBoxLayout,
    QInputDialog,
    QLabel,
    QMessageBox,
    QPushButton,
    QSizePolicy,
    QToolButton,
    QVBoxLayout,
    QWidget,
)

from slicer.model.contracts import SupportComplexity, SupportProfile
from slicer.model.profiles import (
    ProfileStore,
    builtin_support_profiles,
    support_profile_to_dict,
)
from slicer.ui.common.icons import icon as load_icon
from slicer.ui.common.theme import TOKENS, mono_font, ui_font
from slicer.ui.common.widgets import SegmentedControl

BUILTIN_SUPPORT_NAMES: tuple[str, ...] = ("Лёгкий", "Средний", "Тяжёлый")


class SupportProfileBox(QFrame):
    """Reusable support profile bar.

    Provides:
    - Quick tier buttons: `Лёгкий` / `Средний` / `Тяжёлый`
    - Profile dropdown listing built-in + custom profiles
    - Modified `✎` badge when parameters diverge from the stored preset
    - Basic / Advanced / Pro complexity segmented toggle
    - Copy / Rename / Delete / Reset / Import JSON / Export JSON actions
    """

    profile_changed = Signal(object)  # SupportProfile
    complexity_changed = Signal(str)  # "basic" | "advanced" | "pro"
    profile_saved = Signal(str)  # profile name

    def __init__(
        self,
        profile_store: ProfileStore | None = None,
        project: Any | None = None,
        *,
        show_complexity: bool = True,
        show_actions: bool = True,
        parent: QWidget | None = None,
    ) -> None:
        super().__init__(parent)
        self.setObjectName("SupportProfileBox")
        self.setStyleSheet(
            f"#SupportProfileBox {{"
            f" background-color: {TOKENS['bg.card']};"
            f" border: 1px solid {TOKENS['border.subtle']};"
            f" border-radius: {TOKENS['radius.md']};"
            f"}}"
        )

        self._store = profile_store if profile_store is not None else ProfileStore()
        self._project = project
        self._syncing = False
        self._modified = False

        if project is not None and getattr(project, "support_profile", None) is not None:
            self._profile = copy.deepcopy(project.support_profile)
        else:
            self._profile = self._store.default_support_profile()

        self._builtins_map: dict[str, SupportProfile] = {
            sp.name: sp for sp in builtin_support_profiles()
        }

        root = QVBoxLayout(self)
        root.setContentsMargins(8, 8, 8, 8)
        root.setSpacing(6)

        # Row 1: Quick tier pills (Light / Medium / Heavy) + modified badge
        tier_row = QHBoxLayout()
        tier_row.setSpacing(4)
        self._tier_buttons: dict[str, QPushButton] = {}
        for name in BUILTIN_SUPPORT_NAMES:
            btn = QPushButton(name, self)
            btn.setCheckable(True)
            btn.setCursor(Qt.CursorShape.PointingHandCursor)
            btn.setFixedHeight(24)
            btn.clicked.connect(lambda _=False, n=name: self.select_profile(n))
            self._tier_buttons[name] = btn
            tier_row.addWidget(btn, 1)

        self._modified_badge = QLabel("✎", self)
        self._modified_badge.setToolTip("Профиль изменён относительно сохранённой версии")
        self._modified_badge.setFont(mono_font(9.5, bold=True))
        self._modified_badge.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self._modified_badge.setFixedSize(22, 22)
        self._modified_badge.setStyleSheet(
            f"background-color: {TOKENS['status.warn']};"
            f" color: {TOKENS['text.on_accent']};"
            f" border-radius: 11px;"
        )
        self._modified_badge.setVisible(False)
        tier_row.addWidget(self._modified_badge, 0)
        root.addLayout(tier_row)

        # Row 2: Profile dropdown (built-in + custom)
        combo_row = QHBoxLayout()
        combo_row.setSpacing(4)
        lbl = QLabel("Профиль:", self)
        lbl.setProperty("muted", True)
        lbl.setFont(ui_font(8.5))
        self._combo = QComboBox(self)
        self._combo.currentTextChanged.connect(self._on_combo_changed)
        combo_row.addWidget(lbl, 0)
        combo_row.addWidget(self._combo, 1)
        root.addLayout(combo_row)

        # Row 3: Action toolbar (Copy / Rename / Delete / Reset / Import / Export)
        self._actions_row = QWidget(self)
        act_layout = QGridLayout(self._actions_row)  # 2 ряда по 3: в один ряд панель не влезала
        act_layout.setContentsMargins(0, 0, 0, 0)
        act_layout.setSpacing(3)

        def _make_action(text: str, tip: str, icon_name: str, slot) -> QToolButton:
            b = QToolButton(self._actions_row)
            b.setText(text)
            b.setToolTip(tip)
            b.setIcon(load_icon(icon_name, size=14))
            b.setToolButtonStyle(Qt.ToolButtonStyle.ToolButtonTextBesideIcon)
            b.setCursor(Qt.CursorShape.PointingHandCursor)
            b.setFixedHeight(24)
            b.clicked.connect(slot)
            return b

        self.btn_copy = _make_action("Копия", "Копировать профиль", "copy", self._on_copy_clicked)
        self.btn_rename = _make_action("Имя", "Переименовать профиль", "support_edit", self._on_rename_clicked)
        self.btn_delete = _make_action("Удал.", "Удалить пользовательский профиль", "delete", self._on_delete_clicked)
        self.btn_reset = _make_action("Сброс", "Сбросить к заводским / сохранённым параметрам", "reset", self._on_reset_clicked)
        self.btn_import = _make_action("Импорт", "Импорт профиля из JSON", "open", self._on_import_clicked)
        self.btn_export = _make_action("Экспорт", "Экспорт профиля в JSON", "export", self._on_export_clicked)

        for i, b in enumerate((
            self.btn_copy,
            self.btn_rename,
            self.btn_delete,
            self.btn_reset,
            self.btn_import,
            self.btn_export,
        )):
            b.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Fixed)
            act_layout.addWidget(b, i // 3, i % 3)

        self._actions_row.setVisible(show_actions)
        root.addWidget(self._actions_row)

        # Row 4: Basic / Advanced / Pro complexity segmented toggle
        self.complexity_seg = SegmentedControl(
            [
                (SupportComplexity.BASIC.value, "Базовый"),
                (SupportComplexity.ADVANCED.value, "Продвинутый"),
                (SupportComplexity.PRO.value, "Про"),
            ],
            parent=self,
        )
        self.complexity_seg.current_changed.connect(self._on_complexity_changed)
        self.complexity_seg.setVisible(show_complexity)
        root.addWidget(self.complexity_seg)

        self.refresh_list()
        self.set_profile(self._profile, emit=False)

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    @property
    def store(self) -> ProfileStore:
        return self._store

    def current_profile(self) -> SupportProfile:
        return copy.deepcopy(self._profile)

    def complexity(self) -> SupportComplexity:
        key = self.complexity_seg.current_key()
        try:
            return SupportComplexity(key)
        except ValueError:
            return SupportComplexity.BASIC

    def set_complexity(self, tier: SupportComplexity | str, emit: bool = True) -> None:
        val = tier.value if isinstance(tier, SupportComplexity) else str(tier)
        if val not in ("basic", "advanced", "pro"):
            val = "basic"
        self._profile.complexity = SupportComplexity(val)
        self.complexity_seg.set_current_key(val, emit=False)
        if emit:
            self.complexity_changed.emit(val)
            self._sync_to_project()

    def is_modified(self) -> bool:
        return self._modified

    def set_modified(self, modified: bool) -> None:
        self._modified = bool(modified)
        self._modified_badge.setVisible(self._modified)

    def refresh_list(self) -> None:
        """Reload available profiles from `ProfileStore` into the dropdown."""
        stored = self._store.list_supports()
        names: list[str] = []
        for bn in BUILTIN_SUPPORT_NAMES:
            if any(p.name == bn for p in stored) or bn in self._builtins_map:
                names.append(bn)
        for p in sorted(stored, key=lambda x: x.name.lower()):
            if p.name not in names:
                names.append(p.name)
        if self._profile.name and self._profile.name not in names:
            names.append(self._profile.name)

        self._syncing = True
        try:
            self._combo.clear()
            for n in names:
                self._combo.addItem(n)
            idx = self._combo.findText(self._profile.name)
            if idx >= 0:
                self._combo.setCurrentIndex(idx)
        finally:
            self._syncing = False
        self._update_tier_and_buttons()

    def set_profile(self, profile: SupportProfile, emit: bool = True) -> None:
        """Load `profile` into the box and sync dropdown/tiers/modified badge."""
        self._profile = copy.deepcopy(profile)
        self._syncing = True
        try:
            if self._combo.findText(self._profile.name) < 0:
                self._combo.addItem(self._profile.name)
            self._combo.setCurrentText(self._profile.name)
            cval = (
                self._profile.complexity.value
                if isinstance(self._profile.complexity, SupportComplexity)
                else str(self._profile.complexity)
            )
            self.complexity_seg.set_current_key(cval, emit=False)
        finally:
            self._syncing = False

        self._recompute_modified()
        self._update_tier_and_buttons()
        if emit:
            self._sync_to_project()
            self.profile_changed.emit(self.current_profile())

    def select_profile(self, name: str, emit: bool = True) -> SupportProfile | None:
        """Select a profile by name from the store (or built-ins)."""
        prof = self._store.get_support(name) or self._builtins_map.get(name)
        if prof is None:
            return None
        self.set_profile(prof, emit=emit)
        return self.current_profile()

    def update_live_profile(self, profile: SupportProfile, emit: bool = False) -> None:
        """Update the in-memory profile from an external editor and refresh the `✎` badge."""
        self._profile = copy.deepcopy(profile)
        self._recompute_modified()
        self._sync_to_project()
        if emit:
            self.profile_changed.emit(self.current_profile())

    def save_current_profile(self) -> Path:
        """Persist current profile to `ProfileStore` and clear the `✎` badge."""
        path = self._store.save_support(self._profile)
        self.set_modified(False)
        self.refresh_list()
        self._sync_to_project()
        self.profile_saved.emit(self._profile.name)
        return path

    def copy_profile(self, new_name: str) -> SupportProfile:
        """Duplicate current profile under `new_name`, save it, and select it."""
        clean = new_name.strip()
        if not clean:
            raise ValueError("Profile name must not be empty")
        cloned = copy.deepcopy(self._profile)
        cloned.name = clean
        self._store.save_support(cloned)
        self._profile = cloned
        self.refresh_list()
        self.set_profile(cloned, emit=True)
        self.profile_saved.emit(cloned.name)
        return self.current_profile()

    def rename_profile(self, new_name: str) -> SupportProfile:
        """Rename a non-builtin profile (or clone builtin under `new_name`)."""
        clean = new_name.strip()
        if not clean:
            raise ValueError("Profile name must not be empty")
        old_name = self._profile.name
        if old_name == clean:
            return self.current_profile()
        renamed = copy.deepcopy(self._profile)
        renamed.name = clean
        self._store.save_support(renamed)
        if old_name not in BUILTIN_SUPPORT_NAMES:
            self._store.delete_support(old_name)
        self._profile = renamed
        self.refresh_list()
        self.set_profile(renamed, emit=True)
        self.profile_saved.emit(renamed.name)
        return self.current_profile()

    def delete_current_profile(self) -> bool:
        """Delete current custom profile (refuses built-in Light/Medium/Heavy)."""
        name = self._profile.name
        if name in BUILTIN_SUPPORT_NAMES:
            return False
        ok = self._store.delete_support(name)
        fallback = self._store.default_support_profile()
        self._profile = fallback
        self.refresh_list()
        self.set_profile(fallback, emit=True)
        return ok

    def reset_current_profile(self) -> SupportProfile:
        """Reset current profile to its built-in defaults (or saved disk copy)."""
        name = self._profile.name
        if name in self._builtins_map:
            restored = copy.deepcopy(self._builtins_map[name])
            self._store.save_support(restored)
        else:
            restored = self._store.get_support(name) or copy.deepcopy(self._profile)
        self.set_profile(restored, emit=True)
        self.set_modified(False)
        return self.current_profile()

    def export_profile_json(self, dest: Path | str) -> Path:
        """Export current profile to JSON (saving latest edits if unsaved)."""
        self._store.save_support(self._profile)
        return self._store.export_json("support", self._profile.name, dest)

    def import_profile_json(self, src: Path | str) -> SupportProfile:
        """Import a support profile JSON, save to store, and select it."""
        loaded = self._store.import_json("support", src, save=True)
        assert isinstance(loaded, SupportProfile)
        self.refresh_list()
        self.set_profile(loaded, emit=True)
        return self.current_profile()

    # ------------------------------------------------------------------
    # Internals & UI Slots
    # ------------------------------------------------------------------

    def _sync_to_project(self) -> None:
        if self._project is not None and hasattr(self._project, "set_support_profile"):
            self._project.set_support_profile(self._profile)

    def _recompute_modified(self) -> None:
        saved = self._store.get_support(self._profile.name) or self._builtins_map.get(self._profile.name)
        if saved is None:
            self.set_modified(True)
            return
        d_cur = support_profile_to_dict(self._profile)
        d_sav = support_profile_to_dict(saved)
        # Ignore UI complexity tier when computing parameter-modified badge
        d_cur.pop("complexity", None)
        d_sav.pop("complexity", None)
        self.set_modified(d_cur != d_sav)

    def _update_tier_and_buttons(self) -> None:
        cur = self._profile.name
        is_builtin = cur in BUILTIN_SUPPORT_NAMES
        for name, btn in self._tier_buttons.items():
            btn.blockSignals(True)
            btn.setChecked(name == cur)
            btn.blockSignals(False)
        self.btn_delete.setEnabled(not is_builtin)
        self.btn_rename.setEnabled(not is_builtin)

    def _on_combo_changed(self, text: str) -> None:
        if self._syncing or not text:
            return
        self.select_profile(text, emit=True)

    def _on_complexity_changed(self, key: str) -> None:
        if self._syncing:
            return
        try:
            self._profile.complexity = SupportComplexity(key)
        except ValueError:
            self._profile.complexity = SupportComplexity.BASIC
        self._sync_to_project()
        self.complexity_changed.emit(self._profile.complexity.value)

    def _on_copy_clicked(self) -> None:
        default_name = f"{self._profile.name} (копия)"
        name, ok = QInputDialog.getText(
            self, "Копировать профиль", "Имя нового профиля:", text=default_name
        )
        if ok and name.strip():
            self.copy_profile(name.strip())

    def _on_rename_clicked(self) -> None:
        if self._profile.name in BUILTIN_SUPPORT_NAMES:
            return
        name, ok = QInputDialog.getText(
            self, "Переименовать профиль", "Новое имя профиля:", text=self._profile.name
        )
        if ok and name.strip():
            self.rename_profile(name.strip())

    def _on_delete_clicked(self) -> None:
        if self._profile.name in BUILTIN_SUPPORT_NAMES:
            return
        ans = QMessageBox.question(
            self,
            "Удалить профиль",
            f"Удалить пользовательский профиль «{self._profile.name}»?",
            QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No,
        )
        if ans == QMessageBox.StandardButton.Yes:
            self.delete_current_profile()

    def _on_reset_clicked(self) -> None:
        self.reset_current_profile()

    def _on_import_clicked(self) -> None:
        path, _ = QFileDialog.getOpenFileName(
            self, "Импорт профиля поддержек", "", "JSON (*.json)"
        )
        if path:
            try:
                self.import_profile_json(path)
            except Exception as exc:  # noqa: BLE001
                QMessageBox.warning(self, "Ошибка импорта", str(exc))

    def _on_export_clicked(self) -> None:
        path, _ = QFileDialog.getSaveFileName(
            self,
            "Экспорт профиля поддержек",
            f"{self._profile.name}.json",
            "JSON (*.json)",
        )
        if path:
            try:
                self.export_profile_json(path)
            except Exception as exc:  # noqa: BLE001
                QMessageBox.warning(self, "Ошибка экспорта", str(exc))
