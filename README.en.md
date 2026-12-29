# Resin Slicer

[Русский](README.md)

A slicer for resin (MSLA) 3D printers. It opens a model, helps to repair and place it, builds supports, slices it into layers and writes a file for the printer. The main target is the Anycubic Photon M3 Plus (`.pwmb`).

![A small dragon on supports in the program window](docs/images/supports.png)

> **For learning and personal use.** The author asks you not to use this project commercially. See [License](#license).

> **Early version, no test print yet.** `.pwmb` files have only been checked on a computer: automated tests read them back and compare the layers with the sliced ones. Nobody has printed them on a real machine so far. If you want to be the first, start with a small part and stay near the printer.

## What it does
- **Prepare:** copies and arrangement, auto-orientation, hollowing with infill, drain holes, cutting with connectors, booleans, text, lay flat, ruler
- **Repair:** check, auto-repair, quad remesh that stays within a set distance of the original surface (0.02 mm by default)
- **Supports:** one-click "Magic", automatic, manual, dragging with the mouse, area, mirror, raft, braces, trees, profiles
- **Analysis:** overhangs, suction cups, collisions, islands
- **Slicing:** layer preview, pixel brush, export to `.pwmb`, `.goo`, `.sl1`, `.sl1s` and PNG

It opens STL, OBJ, PLY, 3MF, its own `.rproj` projects and finished `.pwmb` files. The window is in Russian; only part of it is translated into English.

More pictures are in the [Russian description](README.md#как-это-выглядит).

## Install and run
You need Windows (tested on 11), 64-bit [Python 3.15](https://www.python.org/downloads/) and a graphics card with OpenGL 3.3. Download the project (**Code**, **Download ZIP**), unpack it, open PowerShell in the folder with `run.bat` and run:

```powershell
py -3.15 -m venv "$env:USERPROFILE\.venvs\slicer"
```
```powershell
& "$env:USERPROFILE\.venvs\slicer\Scripts\python.exe" -m pip install -r requirements.txt
```
```powershell
.\run.bat
```

## Join the project
Test prints on a Photon M3 Plus matter most right now. Programmers, designers, translators and people who want to tell others about the project are welcome too.

- Found a bug or printed something: [Issues](https://github.com/igstudio0001-sudo/resin-slicer/issues/new/choose)
- Ideas and questions: [Discussions](https://github.com/igstudio0001-sudo/resin-slicer/discussions)
- Code: [CONTRIBUTING.md](CONTRIBUTING.md) (in Russian). English is fine in issues and pull requests.

## License
[GNU AGPL 3.0](LICENSE), without any warranty. You may use, study, change and share the program. If you share it, or let others use your changed version over a network, you must offer the source code under the same terms.

**A request from the author.** This project is made for learning and personal use; please do not use it to earn money. This is a request, not a license term: the AGPL does not forbid commercial use.

Why AGPL: writing `.pwmb` files and their layer compression follow the code of [UVtools](https://github.com/sn4k3/UVtools) (Tiago Conceição, PTRTECH), which is under this license. Thanks to its authors.

Anycubic, Photon, Elegoo, Prusa and other names belong to their owners. This project is not affiliated with them.
