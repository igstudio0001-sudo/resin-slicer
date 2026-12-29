# `resin_core` — Native Rust PyO3 Acceleration Core

Нативное ядро ускорения для **`slicer`** на Rust + PyO3 (`abi3-py312` Stable ABI, совместимо с Python 3.12–3.15+ без пересборки под минорные версии CPython).

> **Состояние: черновик, для печати не использовать.** Ядро ни разу не собиралось вместе с нынешней программой и не видело её исправлений после 25.12.2026. Если его собрать и установить, программа сама переключится на него, и слои могут выйти неверными. Нужен человек, который знает Rust: догнать Python-версию и сверить с ней слои.

`slicer` работает «из коробки» на чистом Python / NumPy / OpenCV / OpenGL, а при установке и сборке `resin_core` автоматически переключает `dispatcher.py` на нативный Rust-движок (ускорение нарезки, BVH-трассировки, полостей/инфилла, поиска островов и RLE-кодирования в 5–20×).

---

## Что ускоряет `resin_core` / What `resin_core` Accelerates

| Модуль / Module | Экспорт / Exports | Назначение / Purpose |
| :--- | :--- | :--- |
| `raster.rs` | `PreparedMesh`, `EncodedLayer`, `slice_layers` | Z-bucketed triangle slicing, scanline nonzero/even-odd + sub-row AA, grey-level remapping, Gaussian blur, XY/bottom A/B tolerance (2D EDT), Rayon parallel loop, tight-crop RLE+zlib |
| `bvh.rs` | `MeshBVH` | Binned SAH + median-split BVH, Möller–Trumbore `raycast_batch`, `overhang_mask`, `check_support_segments` (capsule-triangle), `closest_points` |
| `sdf.rs` | `SparseSDF`, `SuctionCupReport` | Memory-capped (`<= 256 MB`) 8×8×8 sparse brick SDF via exact 3D EDT, `hollow_slice` + Grid/Hive/Scaffold infill, Surface Nets `bake_hollow_mesh`, `detect_cavities_and_suction` |
| `islands.rs` | `IslandHit`, `find_islands` | Rayon-parallel chunked island detection on compressed layers + 2D EDT interior anchor point (`anchor_xy_mm`) |
| `encode.rs` | `encode_goo_rle`, `encode_pw0_rle` | Elegoo `.goo` v1.2 RLE encoder (100% pixel coverage + `(-sum) & 0xFF` checksum) and Anycubic 4-bit PW0 RLE encoder |

---

## Установка и сборка на Windows / Windows Install & Build

Рассчитано на Windows 10/11 и окружение Python из основного `README.md` (`%USERPROFILE%\.venvs\slicer`). Команды для PowerShell.

### Шаг 1. Установите Rust (`rustup`) / Install Rust
Откройте PowerShell и выполните:

```powershell
winget install Rustlang.Rustup
```

Закройте и заново откройте PowerShell (чтобы обновился `PATH`), затем проверьте:

```powershell
rustc --version
cargo --version
```

> **Примечание о линковщике (Linker note):**
> - Вариант A (рекомендуемый на Windows): установите **Visual Studio Build Tools 2022** с компонентом *Desktop development with C++* (`winget install Microsoft.VisualStudio.2022.BuildTools`).
> - Вариант B (лёгкий, без VS Build Tools, занимает меньше диска и ОЗУ): переключите тулчейн на GNU:
>   ```powershell
>   rustup toolchain install stable-x86_64-pc-windows-gnu
>   rustup default stable-x86_64-pc-windows-gnu
>   ```

### Шаг 2. Установите `maturin` в venv слайсера / Install `maturin`

```powershell
& "$env:USERPROFILE\.venvs\slicer\Scripts\python.exe" -m pip install maturin
```

### Шаг 3. Соберите и установите `resin_core` (Release) / Build & Install

```powershell
cd native_core
$env:VIRTUAL_ENV = "$env:USERPROFILE\.venvs\slicer"
& "$env:USERPROFILE\.venvs\slicer\Scripts\maturin.exe" develop --release
```

> **Если памяти 8 ГБ:** в `Cargo.toml` уже включён `lto = "thin"`, чтобы не превысить лимит ОЗУ при линковке. Если нужно снизить нагрузку при компиляции, добавьте `-j 2`:
> ```powershell
> & "$env:USERPROFILE\.venvs\slicer\Scripts\maturin.exe" develop --release -- -j 2
> ```

### Шаг 4. Проверьте импорт и тесты / Verify Import & Rust Unit Tests

```powershell
# Проверка модуля из Python:
& "$env:USERPROFILE\.venvs\slicer\Scripts\python.exe" -c "import resin_core; print('resin_core', resin_core.version(), dir(resin_core))"

# Встроенные Rust unit-тесты (encode, bvh, sdf):
cargo test --no-default-features
```

Примечание: для запуска `cargo test` на cdylib с `extension-module` на Windows может понадобиться временно убрать `extension-module` (или использовать `cargo test --lib` после добавления `rlib` в `crate-type` при разработке). Для штатной сборки Python-модуля используйте `maturin develop --release`.
