"""`.rproj` ZIP archive persistence (save & load) for slicer."""
from __future__ import annotations

import copy
import io
import json
import os
import tempfile
import zipfile
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import trimesh

from .contracts import (
    ModifierSpec,
    RaftConfig,
    SupportEdge,
    SupportEdgeKind,
    SupportGraph,
    SupportNode,
    SupportNodeKind,
    Transform,
)
from .profiles import (
    print_settings_from_dict,
    print_settings_to_dict,
    printer_from_dict,
    printer_to_dict,
    resin_from_dict,
    resin_to_dict,
    support_profile_from_dict,
    support_profile_to_dict,
)
from .scene import BuildPlate, ModelNode, Project

SCHEMA_VERSION = "2.0"
APP_VERSION = "2.0.0"


# ---------------------------------------------------------------------------
# SupportGraph Serialization
# ---------------------------------------------------------------------------


def support_graph_to_dict(graph: SupportGraph) -> dict[str, Any]:
    return {
        "profile_name": str(graph.profile_name),
        "raft": {
            "enabled": bool(graph.raft.enabled),
            "shape": str(graph.raft.shape),
            "thickness_mm": float(graph.raft.thickness_mm),
            "margin_mm": float(graph.raft.margin_mm),
            "slope_deg": float(graph.raft.slope_deg),
            "density_pct": float(graph.raft.density_pct),
        },
        "nodes": [
            {
                "id": str(n.id),
                "pos": [float(n.pos[0]), float(n.pos[1]), float(n.pos[2])],
                "kind": str(n.kind.value if isinstance(n.kind, SupportNodeKind) else n.kind),
                "normal": [float(n.normal[0]), float(n.normal[1]), float(n.normal[2])],
            }
            for n in graph.nodes
        ],
        "edges": [
            {
                "id": str(e.id),
                "a": str(e.a),
                "b": str(e.b),
                "d_start": float(e.d_start),
                "d_end": float(e.d_end),
                "kind": str(e.kind.value if isinstance(e.kind, SupportEdgeKind) else e.kind),
            }
            for e in graph.edges
        ],
    }


def support_graph_from_dict(data: dict[str, Any]) -> SupportGraph:
    raft_d = data.get("raft", {})
    shape = raft_d.get("shape", "skate")
    if shape not in ("skate", "plate", "cross_grid", "contour"):
        shape = "skate"
    raft = RaftConfig(
        enabled=bool(raft_d.get("enabled", True)),
        shape=shape,
        thickness_mm=float(raft_d.get("thickness_mm", 1.0)),
        margin_mm=float(raft_d.get("margin_mm", 1.5)),
        slope_deg=float(raft_d.get("slope_deg", 45.0)),
        density_pct=float(raft_d.get("density_pct", 100.0)),
    )

    nodes: list[SupportNode] = []
    for nd in data.get("nodes", []):
        pos = nd["pos"]
        nrm = nd.get("normal", (0.0, 0.0, -1.0))
        raw_kind = nd.get("kind", nd.get("type", "tip"))
        try:
            kind: SupportNodeKind | str = SupportNodeKind(raw_kind)
        except ValueError:
            kind = SupportNodeKind.TIP
        nodes.append(
            SupportNode(
                id=str(nd["id"]),
                pos=(float(pos[0]), float(pos[1]), float(pos[2])),
                kind=kind,
                normal=(float(nrm[0]), float(nrm[1]), float(nrm[2])),
            )
        )

    edges: list[SupportEdge] = []
    for ed in data.get("edges", []):
        raw_ekind = ed.get("kind", "mid")
        try:
            ekind: SupportEdgeKind | str = SupportEdgeKind(raw_ekind)
        except ValueError:
            ekind = SupportEdgeKind.MID
        edges.append(
            SupportEdge(
                a=str(ed["a"]),
                b=str(ed["b"]),
                d_start=float(ed["d_start"]),
                d_end=float(ed["d_end"]),
                kind=ekind,
                id=str(ed.get("id", "")),
            )
        )

    return SupportGraph(
        nodes=nodes,
        edges=edges,
        raft=raft,
        profile_name=str(data.get("profile_name", "Средний")),
    )


def _encode_preview_png(preview: np.ndarray | bytes) -> bytes:
    if isinstance(preview, (bytes, bytearray)):
        return bytes(preview)
    from PIL import Image

    arr = np.asarray(preview, dtype=np.uint8)
    img = Image.fromarray(arr)
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    return buf.getvalue()


def _export_mesh_stl_bytes(mesh: trimesh.Trimesh) -> bytes:
    data = mesh.export(file_type="stl")
    if isinstance(data, str):
        return data.encode("utf-8")
    return bytes(data)


def _load_mesh_stl_bytes(payload: bytes) -> trimesh.Trimesh:
    loaded = trimesh.load(io.BytesIO(payload), file_type="stl", process=True)
    if isinstance(loaded, trimesh.Scene):
        geoms = [g for g in loaded.geometry.values() if isinstance(g, trimesh.Trimesh)]
        if not geoms:
            return trimesh.Trimesh()
        return trimesh.util.concatenate(geoms)
    if isinstance(loaded, trimesh.Trimesh):
        return loaded
    raise TypeError(f"Expected Trimesh from STL payload, got {type(loaded).__name__}")


def _json_bytes(obj: Any) -> bytes:
    return json.dumps(obj, ensure_ascii=False, indent=2).encode("utf-8")


# ---------------------------------------------------------------------------
# Save / Load `.rproj` ZIP Archive
# ---------------------------------------------------------------------------


def save_project(
    project: Project,
    path: Path | str,
    preview_rgb: np.ndarray | bytes | None = None,
) -> Path:
    """Save a `Project` atomically to a `.rproj` ZIP archive (matching #12 schema)."""
    dest = write_snapshot(snapshot_project(project, preview_rgb), path)
    project.project_path = dest
    project.mark_dirty(False)
    return dest


def snapshot_project(
    project: Project, preview_rgb: np.ndarray | bytes | None = None
) -> list[tuple[str, Any]]:
    """Содержимое будущего `.rproj` на эту минуту: `[(имя внутри архива, данные)]`.

    Занимает миллисекунды: сетки не копируются (они неизменны), в файл всё пишет `write_snapshot` —
    хоть из другого потока, пока проект правят дальше.
    """
    now_utc = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
    manifest = {
        "schema_version": SCHEMA_VERSION,
        "app_version": APP_VERSION,
        "name": project.name,
        "active_plate_id": project.active_plate_id,
        "plate_order": [p.plate_id for p in project.plates],
        "units": "mm",
        "created_utc": now_utc,
        "modified_utc": now_utc,
        "project_path": str(project.project_path or ""),
        "models": [n.name for p in project.plates for n in p.nodes],
    }
    entries: list[tuple[str, Any]] = [
        ("manifest.json", manifest),
        ("profiles/printer.json", printer_to_dict(project.printer)),
        ("profiles/resin.json", resin_to_dict(project.resin)),
        ("profiles/print_settings.json", print_settings_to_dict(project.settings)),
        ("profiles/support_profile.json", support_profile_to_dict(project.support_profile)),
    ]
    written_meshes: set[str] = set()
    for plate in project.plates:
        plate_nodes: list[dict[str, Any]] = []
        for node in plate.nodes:
            sha = node.mesh_sha256
            mesh_arc = f"meshes/{sha}.stl"
            if sha not in written_meshes:
                entries.append((mesh_arc, node.source_mesh))
                written_meshes.add(sha)

            sup_ref: str | None = None
            if not node.supports.is_empty():
                sup_ref = f"supports/sup_{node.node_id}.json"
                entries.append((sup_ref, support_graph_to_dict(node.supports)))

            plate_nodes.append(
                {
                    "node_id": node.node_id,
                    "name": node.name,
                    "mesh_sha256": sha,
                    "mesh_ref": mesh_arc,
                    "transform": node.transform.to_dict(),
                    "visible": bool(node.visible),
                    "locked": bool(node.locked),
                    "modifier_stack": copy.deepcopy([m.to_dict() for m in node.modifier_stack]),
                    "supports_stale": bool(node.supports_stale),
                    "supports_delta": None if (d := node.supports_delta()) is None else d.tolist(),
                    "auto_profile": support_profile_to_dict(node.auto_profile) if node.auto_profile else None,
                    "own_cavity": bool(node.own_cavity),
                    "support_graph_ref": sup_ref,
                    "source_path": node.source_path,
                }
            )

        entries.append(
            (
                f"plates/plate_{plate.plate_id}.json",
                {
                    "plate_id": plate.plate_id,
                    "name": plate.name,
                    "selected_ids": sorted(plate.selected_ids),
                    "nodes": plate_nodes,
                },
            )
        )
    if preview_rgb is not None:
        entries.append(("thumbnails/preview.png", preview_rgb))
    return entries


def write_snapshot(entries: list[tuple[str, Any]], path: Path | str, compress_meshes: bool = True) -> Path:
    """Записать снимок проекта. Старый файл заменяется, только когда новый готов целиком."""
    dest = Path(path)
    dest.parent.mkdir(parents=True, exist_ok=True)

    fd, tmp_name = tempfile.mkstemp(prefix=".rproj_tmp_", suffix=".zip", dir=str(dest.parent))
    os.close(fd)
    tmp_path = Path(tmp_name)

    try:
        with zipfile.ZipFile(
            tmp_path,
            mode="w",
            compression=zipfile.ZIP_DEFLATED,
            compresslevel=3,
        ) as zf:
            for name, data in entries:
                if isinstance(data, trimesh.Trimesh):
                    how = zipfile.ZIP_DEFLATED if compress_meshes else zipfile.ZIP_STORED
                    zf.writestr(name, _export_mesh_stl_bytes(data), compress_type=how)
                elif isinstance(data, dict):
                    zf.writestr(name, _json_bytes(data))
                else:
                    zf.writestr(name, _encode_preview_png(data))

        os.replace(tmp_path, dest)
    except Exception:
        if tmp_path.exists():
            try:
                tmp_path.unlink()
            except OSError:
                pass
        raise
    return dest


def load_project(path: Path | str) -> Project:
    """Load a `Project` from a `.rproj` ZIP archive, deduplicating shared meshes in memory."""
    src = Path(path)
    with zipfile.ZipFile(src, mode="r") as zf:
        names = set(zf.namelist())
        if "manifest.json" not in names:
            raise ValueError(f"Invalid .rproj archive (missing manifest.json): {src}")

        manifest = json.loads(zf.read("manifest.json").decode("utf-8"))

        printer = (
            printer_from_dict(json.loads(zf.read("profiles/printer.json").decode("utf-8")))
            if "profiles/printer.json" in names
            else None
        )
        resin = (
            resin_from_dict(json.loads(zf.read("profiles/resin.json").decode("utf-8")))
            if "profiles/resin.json" in names
            else None
        )
        settings = (
            print_settings_from_dict(
                json.loads(zf.read("profiles/print_settings.json").decode("utf-8"))
            )
            if "profiles/print_settings.json" in names
            else None
        )
        support_profile = (
            support_profile_from_dict(
                json.loads(zf.read("profiles/support_profile.json").decode("utf-8"))
            )
            if "profiles/support_profile.json" in names
            else None
        )

        # Deduplicated mesh cache: sha256 -> shared immutable Trimesh instance
        mesh_cache: dict[str, trimesh.Trimesh] = {}

        plate_order = manifest.get("plate_order")
        if plate_order:
            plate_files = [f"plates/plate_{pid}.json" for pid in plate_order]
        else:
            plate_files = sorted(n for n in names if n.startswith("plates/plate_") and n.endswith(".json"))

        plates: list[BuildPlate] = []
        for pf in plate_files:
            if pf not in names:
                continue
            pdata = json.loads(zf.read(pf).decode("utf-8"))
            nodes: list[ModelNode] = []
            for nd in pdata.get("nodes", []):
                sha = str(nd["mesh_sha256"])
                mesh_arc = str(nd.get("mesh_ref") or f"meshes/{sha}.stl")
                if sha not in mesh_cache:
                    mesh_cache[sha] = _load_mesh_stl_bytes(zf.read(mesh_arc))
                mesh = mesh_cache[sha]

                tf = Transform.from_dict(nd.get("transform", {}))
                mods = [ModifierSpec.from_dict(m) for m in nd.get("modifier_stack", [])]

                sup_ref = nd.get("support_graph_ref")
                if sup_ref and sup_ref in names:
                    supports = support_graph_from_dict(json.loads(zf.read(sup_ref).decode("utf-8")))
                else:
                    fallback_sup = f"supports/sup_{nd['node_id']}.json"
                    if fallback_sup in names:
                        supports = support_graph_from_dict(
                            json.loads(zf.read(fallback_sup).decode("utf-8"))
                        )
                    else:
                        supports = SupportGraph()

                node = ModelNode(
                    node_id=str(nd["node_id"]),
                    name=str(nd["name"]),
                    source_mesh=mesh,
                    mesh_sha256=sha,
                    transform=tf,
                    visible=bool(nd.get("visible", True)),
                    locked=bool(nd.get("locked", False)),
                    modifier_stack=mods,
                    supports=supports,
                    supports_stale=bool(nd.get("supports_stale", False)),
                    source_path=str(nd.get("source_path", "")),
                    auto_profile=support_profile_from_dict(nd["auto_profile"]) if nd.get("auto_profile") else None,
                    own_cavity=bool(nd.get("own_cavity", False)),
                )
                if node.supports_stale and nd.get("supports_delta"):
                    delta = np.array(nd["supports_delta"], dtype=np.float64).reshape(4, 4)
                    node.set_support_origin(((), np.linalg.inv(delta) @ node.world_matrix_f64()))
                nodes.append(node)

            valid_ids = {n.node_id for n in nodes}
            sel = {str(s) for s in pdata.get("selected_ids", []) if str(s) in valid_ids}
            plates.append(
                BuildPlate(
                    plate_id=str(pdata["plate_id"]),
                    name=str(pdata.get("name", pdata["plate_id"])),
                    nodes=nodes,
                    selected_ids=sel,
                )
            )

    project = Project(
        name=str(manifest.get("name", src.stem)),
        printer=printer,
        resin=resin,
        settings=settings,
        support_profile=support_profile,
        plates=plates or None,
        active_plate_id=manifest.get("active_plate_id"),
    )
    project.project_path = src
    project.dirty = False
    return project


def read_project_manifest(path: Path | str) -> dict[str, Any]:
    """Quickly read `manifest.json` from a `.rproj` archive without loading meshes."""
    with zipfile.ZipFile(Path(path), mode="r") as zf:
        return json.loads(zf.read("manifest.json").decode("utf-8"))


def read_project_thumbnail(path: Path | str) -> bytes | None:
    """Return raw PNG bytes of `thumbnails/preview.png` if present, else None."""
    with zipfile.ZipFile(Path(path), mode="r") as zf:
        if "thumbnails/preview.png" in zf.namelist():
            return zf.read("thumbnails/preview.png")
    return None
