"""Shared support-graph topology helpers and async execution utilities for support tools."""
from __future__ import annotations

import copy
import math
import uuid
from dataclasses import replace
from typing import Any, Callable

import numpy as np
from PySide6.QtWidgets import QProgressBar, QPushButton

from slicer.algorithms.supports import RADIUS_TOL
from slicer.engine.contracts import JobHandle, JobLane, hole_specs
from slicer.engine.support_builder import (
    NoRoomForSupport,
    clear_holes,
    contacts,
    hole_blockers,
    manual_support,
    without_edges,
)
from slicer.model.contracts import (
    RaftConfig,
    SupportEdge,
    SupportEdgeKind,
    SupportGraph,
    SupportNode,
    SupportNodeKind,
    SupportProfile,
)
from slicer.model.scene import BuildPlate, ModelNode
from slicer.model.undo import SupportsCommand
from slicer.ui.tools.tool_base import ToolContext


# ---------------------------------------------------------------------------
# Scene & Undo Helpers
# ---------------------------------------------------------------------------


def active_plate(ctx: ToolContext) -> BuildPlate | None:
    if ctx.project is None:
        return None
    return ctx.project.active_plate()


def target_nodes(ctx: ToolContext) -> list[ModelNode]:
    """Return selected visible nodes, or all visible nodes if none selected."""
    plate = active_plate(ctx)
    if plate is None:
        return []
    sel = [n for n in plate.selected_nodes() if n.visible]
    if sel:
        return sel
    return [n for n in plate.nodes if n.visible]


def target_node(ctx: ToolContext) -> ModelNode | None:
    """Return primary target model node (first selected, or first visible)."""
    nodes = target_nodes(ctx)
    return nodes[0] if nodes else None


def sync_viewport(ctx: ToolContext) -> None:
    """Safely synchronize active plate with the 3D viewport if attached."""
    vp = ctx.viewport
    plate = active_plate(ctx)
    if vp is not None and plate is not None:
        vp.sync_plate(plate)
        vp.request_render()


def hole_note(info: dict[str, int]) -> str:
    """Дописка к сообщению: что сделано с опорами, которые закрывали дренажные отверстия (`clear_holes`)."""
    if not info.get("hole"):
        return ""
    text = f" · у отверстий убрано опор: {info['hole']}, рядом поставлено: {info['hole_new']}"
    if info["hole_manual"]:
        text += f", ручных не вернулось: {info['hole_manual']}"
    if info["hole_lost"]:
        text += f". Без опоры осталось мест: {info['hole_lost']}, проверьте их"
    return text


def commit_support_graph(
    ctx: ToolContext,
    node: ModelNode,
    before: SupportGraph,
    after: SupportGraph,
    label: str = "Редактирование поддержек",
) -> str:
    """Commit a `SupportGraph` change through `UndoStack` (or directly if absent).

    Опоры, которые после правки закрыли бы дренажное отверстие больше чем на 30 %, встают рядом с ним;
    возвращается дописка об этом к сообщению инструмента. Пока модель ждёт перестройки опор, их координаты
    старые — тогда отверстия проверит сама перестройка.
    """
    note = ""
    holes = hole_specs(node) if node.supports_delta() is None else []
    if holes and len(hole_blockers(after, holes)) > len(hole_blockers(before, holes)):
        verts, faces = node_mesh_arrays(node)
        after, info = clear_holes(verts, faces, after, holes, node.auto_profile or current_profile(ctx))
        note = hole_note(info)
    plate = active_plate(ctx)
    if ctx.project is None or plate is None:
        node.supports = copy.deepcopy(after)
        node.mark_supports_fresh()
        sync_viewport(ctx)
        return note

    cmd = SupportsCommand(
        project=ctx.project,
        plate_id=plate.plate_id,
        node_id=node.node_id,
        before=before,
        after=after,
        label=label,
    )
    if ctx.undo_stack is not None:
        ctx.undo_stack.push(cmd, execute=True)
    else:
        cmd.execute()
    sync_viewport(ctx)
    return note


def node_mesh_arrays(node: ModelNode) -> tuple[np.ndarray, np.ndarray]:
    """Return world-space `(verts_f32, faces_u32)` for `node`."""
    mesh = node.placed_mesh()
    verts = np.ascontiguousarray(mesh.vertices, dtype=np.float32)
    faces = np.ascontiguousarray(mesh.faces, dtype=np.uint32)
    return verts, faces


def current_profile(ctx: ToolContext) -> SupportProfile:
    """Return a deep copy of the project's active `SupportProfile`."""
    if ctx.project is not None and getattr(ctx.project, "support_profile", None) is not None:
        return copy.deepcopy(ctx.project.support_profile)
    return SupportProfile()


# ---------------------------------------------------------------------------
# Радиус между опорами: внутрь чужого круга опору ставят, но с предупреждением (решение пользователя от 15.12.2026)
# ---------------------------------------------------------------------------

TINT_OK = (0.13, 0.78, 0.91)  # ставить можно
TINT_CLOSE = (0.96, 0.62, 0.04)  # встанет, но до соседней меньше радиуса
TINT_BAD = (0.94, 0.27, 0.27)  # не встанет


def contact_spots(node: ModelNode, graph: SupportGraph | None = None) -> np.ndarray:
    """Где опоры держат модель сейчас, (N, 3). Опоры, которые ждут перестройки, считаются уехавшими за моделью.

    `graph` — взять не все опоры модели, а только эти."""
    spots = np.array([n.pos for n in contacts(node.supports if graph is None else graph)], dtype=np.float64).reshape(-1, 3)
    delta = node.supports_delta()
    return spots if delta is None else spots @ delta[:3, :3].T + delta[:3, 3]


def gaps_to(spots: np.ndarray, pos: tuple[float, float, float]) -> np.ndarray:
    """Расстояния от точки до контактов `contact_spots`, по прямой."""
    return np.linalg.norm(spots - np.asarray(pos, dtype=np.float64), axis=1)


def inside_circle(gaps: np.ndarray, radius: float) -> np.ndarray:
    """В чьи круги попала точка. Стоять на самом контуре можно."""
    return gaps < radius - RADIUS_TOL


def close_note(gaps: np.ndarray, radius: float) -> str:
    """Предупреждение, если точка внутри чужого круга, иначе пусто."""
    if not inside_circle(gaps, radius).any():
        return ""
    return f"до соседней {gaps.min():.1f} мм, меньше радиуса {round(radius, 2)} мм"


def check_unlocked(node: ModelNode) -> None:
    if node.locked:
        raise NoRoomForSupport("модель закреплена, замок в списке слева")


def new_support(
    node: ModelNode,
    pos: tuple[float, float, float],
    normal: tuple[float, float, float],
    prof: SupportProfile,
    raft: RaftConfig,
    *,
    tilt: bool = True,
    mini: bool = False,
) -> SupportGraph:
    """Одна опора с контактом в точке модели, отдельно от стоящих. Её рисует предпросмотр, её же ставит щелчок.

    `tilt` — опоре можно наклоняться, иначе она строго отвесная. Если места нет, `NoRoomForSupport`."""
    check_unlocked(node)
    new = manual_support(
        *node_mesh_arrays(node), pos, normal, replace(prof, adaptive=tilt), raft, allow_tilt=tilt, mini=mini
    )
    blocked = hole_blockers(new, hole_specs(node))  # отверстие можно закрыть не больше чем на 30 %
    if blocked:
        share = max(s for _part, s in blocked)
        raise NoRoomForSupport(
            "здесь дренажное отверстие, опереться не на что"
            if share >= 1.0
            else f"она закроет дренажное отверстие на {share:.0%}, а можно до 30%"
        )
    return new


# ---------------------------------------------------------------------------
# SupportGraph Topology Manipulation Helpers
# ---------------------------------------------------------------------------


def kind_str(kind: Any) -> str:
    return str(kind.value if hasattr(kind, "value") else kind)


def clamp_foot_tilt(
    neck_pos: tuple[float, float, float],
    target_xy: tuple[float, float],
    base_z: float,
    max_tilt_deg: float = 30.0,
) -> tuple[tuple[float, float, float], float]:
    """Clamp a dragged foot's XY offset from `neck_pos` to `<= max_tilt_deg` (default 30°).

    Returns `((fx, fy, base_z), actual_tilt_deg)`.
    """
    nx, ny, nz = float(neck_pos[0]), float(neck_pos[1]), float(neck_pos[2])
    bz = float(base_z)
    h = max(0.05, nz - bz)
    dx = float(target_xy[0]) - nx
    dy = float(target_xy[1]) - ny
    dist = math.hypot(dx, dy)
    max_rad = math.radians(max(1.0, min(30.0, float(max_tilt_deg))))
    max_r = h * math.tan(max_rad)
    if dist > max_r and dist > 1e-9:
        scale = max_r / dist
        dx *= scale
        dy *= scale
        dist = max_r
    actual_deg = math.degrees(math.atan2(dist, h))
    return (nx + dx, ny + dy, bz), actual_deg


def expand_support_selection_to_unit(graph: SupportGraph, seed_ids: set[str]) -> tuple[set[str], set[str]]:
    """Expand picked support node/edge IDs into the full set of nodes & edges to delete.

    - Selecting a `brace` edge deletes only that brace edge (and its `br_*` orphan anchors).
    - Selecting a `tip` / `neck` / `foot` node or `top`/`mid`/`mini` edge deletes its
      entire single-pillar chain (tip + neck + foot/land + incident braces), while keeping
      a shared tree trunk alive if other branches remain attached to it!
    """
    nmap = graph.node_map()
    adj: dict[str, list[SupportEdge]] = {}
    for e in graph.edges:
        adj.setdefault(e.a, []).append(e)
        adj.setdefault(e.b, []).append(e)

    del_nodes: set[str] = set()
    del_edges: set[int] = set()  # indices into graph.edges

    # Resolve seed edge IDs first
    seed_nodes: set[str] = set()
    for idx, e in enumerate(graph.edges):
        eid = e.id or f"edge_{idx}"
        if eid in seed_ids:
            ek = kind_str(e.kind)
            del_edges.add(idx)
            if ek == "brace":
                # Only remove brace endpoints if they are dedicated br_ anchors
                if e.a.startswith("br_"):
                    del_nodes.add(e.a)
                if e.b.startswith("br_"):
                    del_nodes.add(e.b)
            else:
                seed_nodes.add(e.a)
                seed_nodes.add(e.b)

    for sid in seed_ids:
        if sid in nmap:
            seed_nodes.add(sid)

    # Walk pillar chains without crossing shared tree junctions unless directly picked
    queue = list(seed_nodes)
    visited: set[str] = set()
    while queue:
        nid = queue.pop()
        if nid in visited or nid not in nmap:
            continue
        visited.add(nid)
        del_nodes.add(nid)

        nd = nmap[nid]
        nk = kind_str(nd.kind)
        inc = adj.get(nid, [])

        # Is this node a shared tree trunk junction? (multiple tree branches arriving + trunk down)
        tree_edges = [e for e in inc if kind_str(e.kind) == "tree"]
        is_shared_tree_joint = nk == "joint" and len(tree_edges) >= 3 and nid not in seed_ids

        if is_shared_tree_joint:
            # Don't wipe the whole tree unless it was explicitly selected
            del_nodes.discard(nid)
            continue

        for e in inc:
            ek = kind_str(e.kind)
            other = e.b if e.a == nid else e.a
            if ek in ("top", "mid", "mini"):
                if other not in visited:
                    queue.append(other)
            elif ek == "tree":
                # Follow from neck to tip, or if tree trunk joint was explicitly selected, down to foot
                other_nd = nmap.get(other)
                if other_nd is None:
                    continue
                ok = kind_str(other_nd.kind)
                if nid in seed_ids and (ok == "foot" or len(tree_edges) >= 2):
                    if other not in visited:
                        queue.append(other)
                elif ok == "foot" and nid in del_nodes:
                    if other not in visited:
                        queue.append(other)

    # Mark any edge touching a deleted node for removal
    for idx, e in enumerate(graph.edges):
        if e.a in del_nodes or e.b in del_nodes:
            del_edges.add(idx)

    # Iteratively prune orphaned nodes (nodes with 0 remaining edges)
    rem_edges = [e for idx, e in enumerate(graph.edges) if idx not in del_edges]
    used_nodes: set[str] = set()
    for e in rem_edges:
        used_nodes.add(e.a)
        used_nodes.add(e.b)

    # Also prune tree trunks that lost all their incoming branches (only 1 tree edge left to foot)
    changed = True
    while changed:
        changed = False
        deg: dict[str, list[SupportEdge]] = {}
        for e in rem_edges:
            deg.setdefault(e.a, []).append(e)
            deg.setdefault(e.b, []).append(e)
        drop_nids: set[str] = set()
        for n in graph.nodes:
            if n.id in del_nodes:
                continue
            inc = deg.get(n.id, [])
            if not inc:
                drop_nids.add(n.id)
                continue
            nk = kind_str(n.kind)
            if nk == "joint" and len(inc) == 1:
                # Dangling joint with no upper tip/branch
                other_id = inc[0].b if inc[0].a == n.id else inc[0].a
                other_nd = nmap.get(other_id)
                if other_nd is not None and kind_str(other_nd.kind) == "foot":
                    drop_nids.add(n.id)
                    drop_nids.add(other_id)
        if drop_nids:
            del_nodes |= drop_nids
            rem_edges = [e for e in rem_edges if e.a not in del_nodes and e.b not in del_nodes]
            changed = True

    del_edge_ids = {
        (graph.edges[idx].id or f"edge_{idx}") for idx in del_edges
    }
    return del_nodes, del_edge_ids


def split_supports(graph: SupportGraph, ids: set[str]) -> tuple[SupportGraph, SupportGraph]:
    """Отделить опоры, к которым относятся узлы и связи `ids`: `(остальные, отделённые)`.

    Распорки отделённых опор пропадают: без стойки им не на чем держаться."""
    nodes, edges = expand_support_selection_to_unit(graph, ids)
    gone = {
        i for i, e in enumerate(graph.edges) if (e.id or f"edge_{i}") in edges or e.a in nodes or e.b in nodes
    }
    own = [graph.edges[i] for i in sorted(gone)]
    names = {i for e in own for i in (e.a, e.b)}
    taken = SupportGraph(
        nodes=[n for n in graph.nodes if n.id in names], edges=own, raft=graph.raft, profile_name=graph.profile_name
    )
    return without_edges(graph, gone), taken


def delete_support_selection(graph: SupportGraph, selected_ids: set[str]) -> tuple[SupportGraph, int]:
    """Return `(new_graph, removed_node_or_edge_count)` deleting `selected_ids` cleanly."""
    if graph.is_empty() or not selected_ids:
        return graph, 0
    left, _gone = split_supports(graph, selected_ids)
    return left, len(graph.nodes) - len(left.nodes) + len(graph.edges) - len(left.edges)


def mirror_support_graph(
    graph: SupportGraph,
    axis: str = "x",
    *,
    replace: bool = False,
    plane_coord: float = 0.0,
) -> SupportGraph:
    """Mirror all support nodes and edges across X (`x = plane_coord`) or Y (`y = plane_coord`)."""
    if graph.is_empty():
        return copy.deepcopy(graph)

    ax = 0 if axis.lower() == "x" else 1
    suffix = f"_mir_{uuid.uuid4().hex[:5]}"

    def _mir_pos(p: tuple[float, float, float]) -> tuple[float, float, float]:
        arr = [float(p[0]), float(p[1]), float(p[2])]
        arr[ax] = 2.0 * float(plane_coord) - arr[ax]
        return (arr[0], arr[1], arr[2])

    def _mir_nrm(n: tuple[float, float, float]) -> tuple[float, float, float]:
        arr = [float(n[0]), float(n[1]), float(n[2])]
        arr[ax] = -arr[ax]
        return (arr[0], arr[1], arr[2])

    mirrored_nodes: list[SupportNode] = []
    id_map: dict[str, str] = {}
    for n in graph.nodes:
        new_id = n.id if replace else f"{n.id}{suffix}"
        id_map[n.id] = new_id
        mirrored_nodes.append(
            SupportNode(
                id=new_id,
                pos=_mir_pos(n.pos),
                kind=n.kind,
                normal=_mir_nrm(n.normal),
            )
        )

    mirrored_edges: list[SupportEdge] = []
    for idx, e in enumerate(graph.edges):
        base_eid = e.id or f"edge_{idx}"
        new_eid = base_eid if replace else f"{base_eid}{suffix}"
        mirrored_edges.append(
            SupportEdge(
                a=id_map.get(e.a, e.a),
                b=id_map.get(e.b, e.b),
                d_start=float(e.d_start),
                d_end=float(e.d_end),
                kind=e.kind,
                id=new_eid,
            )
        )

    if replace:
        return SupportGraph(
            nodes=mirrored_nodes,
            edges=mirrored_edges,
            raft=copy.deepcopy(graph.raft),
            profile_name=graph.profile_name,
        )

    return SupportGraph(
        nodes=[copy.deepcopy(n) for n in graph.nodes] + mirrored_nodes,
        edges=[copy.deepcopy(e) for e in graph.edges] + mirrored_edges,
        raft=copy.deepcopy(graph.raft),
        profile_name=graph.profile_name,
    )


def clear_braces_in_graph(graph: SupportGraph) -> SupportGraph:
    """Remove all `brace` edges and dedicated `br_*` brace anchor nodes."""
    new_edges = [copy.deepcopy(e) for e in graph.edges if kind_str(e.kind) != "brace"]
    used = {e.a for e in new_edges} | {e.b for e in new_edges}
    new_nodes = [
        copy.deepcopy(n)
        for n in graph.nodes
        if not n.id.startswith("br_") and (n.id in used or not new_edges)
    ]
    if not new_edges:
        new_nodes = [copy.deepcopy(n) for n in graph.nodes if not n.id.startswith("br_")]
    return SupportGraph(
        nodes=new_nodes,
        edges=new_edges,
        raft=copy.deepcopy(graph.raft),
        profile_name=graph.profile_name,
    )


def split_trees_in_graph(graph: SupportGraph, profile: SupportProfile) -> SupportGraph:
    """Split merged tree trunks back into standalone vertical pillars on the build plate."""
    if graph.is_empty():
        return copy.deepcopy(graph)

    nmap = graph.node_map()
    base_z = float(graph.raft.thickness_mm if graph.raft.enabled else 0.0)

    # Identify tree trunk joints & feet vs upper neck joints connected via TREE edges
    tree_edges = [e for e in graph.edges if kind_str(e.kind) == "tree"]
    if not tree_edges:
        return copy.deepcopy(graph)

    # A tree trunk edge ends at a FOOT node; branch edges go from a neck JOINT to a trunk JOINT.
    trunk_joints: set[str] = set()
    trunk_feet: set[str] = set()
    for e in tree_edges:
        na, nb = nmap.get(e.a), nmap.get(e.b)
        if na is None or nb is None:
            continue
        if kind_str(nb.kind) == "foot":
            trunk_joints.add(na.id)
            trunk_feet.add(nb.id)
        elif kind_str(na.kind) == "foot":
            trunk_joints.add(nb.id)
            trunk_feet.add(na.id)

    # Collect neck joints that were branching into trunk joints
    necks_to_ground: list[tuple[str, float]] = []
    for e in tree_edges:
        if e.a in trunk_joints and e.b not in trunk_feet and e.b not in trunk_joints:
            necks_to_ground.append((e.b, float(e.d_end)))
        elif e.b in trunk_joints and e.a not in trunk_feet and e.a not in trunk_joints:
            necks_to_ground.append((e.a, float(e.d_start)))

    drop_nodes = trunk_joints | trunk_feet
    new_edges: list[SupportEdge] = [
        copy.deepcopy(e)
        for e in graph.edges
        if kind_str(e.kind) != "tree" and e.a not in drop_nodes and e.b not in drop_nodes
    ]
    new_nodes: list[SupportNode] = [
        copy.deepcopy(n) for n in graph.nodes if n.id not in drop_nodes
    ]

    seen_necks: set[str] = set()
    for nid, pillar_d in necks_to_ground:
        if nid in seen_necks or nid not in nmap:
            continue
        seen_necks.add(nid)
        neck = nmap[nid]
        fid = f"foot_sp_{uuid.uuid4().hex[:6]}"
        foot_pos = (float(neck.pos[0]), float(neck.pos[1]), base_z)
        new_nodes.append(
            SupportNode(id=fid, pos=foot_pos, kind=SupportNodeKind.FOOT, normal=(0.0, 0.0, -1.0))
        )
        new_edges.append(
            SupportEdge(
                a=nid,
                b=fid,
                d_start=float(pillar_d or profile.pillar_d),
                d_end=float(profile.pillar_bottom_d),
                kind=SupportEdgeKind.MID,
                id=f"em_sp_{uuid.uuid4().hex[:6]}",
            )
        )

    return SupportGraph(
        nodes=new_nodes,
        edges=new_edges,
        raft=copy.deepcopy(graph.raft),
        profile_name=graph.profile_name,
    )


# ---------------------------------------------------------------------------
# Async Compute Runner Mixin Helper
# ---------------------------------------------------------------------------


def submit_compute_job(
    ctx: ToolContext,
    fn: Callable[..., Any],
    label: str,
    *,
    on_finished: Callable[[Any], None],
    on_error: Callable[[Exception], None] | None = None,
    on_progress: Callable[[float, str], None] | None = None,
    on_cancelled: Callable[[], None] | None = None,
    progress_bar: QProgressBar | None = None,
    cancel_btn: QPushButton | None = None,
) -> JobHandle | None:
    """Run `fn(progress_cb, cancel_flag)` on `JobLane.COMPUTE`, or inline if no `JobManager`."""
    if progress_bar is not None:
        progress_bar.setVisible(True)
        progress_bar.setValue(0)
    if cancel_btn is not None:
        cancel_btn.setVisible(True)
        cancel_btn.setEnabled(True)

    def _finish_ui() -> None:
        if progress_bar is not None:
            progress_bar.setVisible(False)
        if cancel_btn is not None:
            cancel_btn.setVisible(False)

    def _prog(frac: float, msg: str) -> None:
        if progress_bar is not None:
            progress_bar.setValue(max(0, min(100, int(round(frac * 100.0)))))
        if msg:
            ctx.set_status(msg, 0)
        if on_progress is not None:
            on_progress(frac, msg)

    def _done(res: Any) -> None:
        _finish_ui()
        on_finished(res)

    def _err(exc: Exception) -> None:
        _finish_ui()
        ctx.set_status(f"Ошибка: {exc}", 5000)
        if on_error is not None:
            on_error(exc)

    def _cancel() -> None:
        _finish_ui()
        ctx.set_status("Операция отменена", 3000)
        if on_cancelled is not None:
            on_cancelled()

    if ctx.job_manager is None:
        class _NeverCancel:
            def is_set(self) -> bool:
                return False

        try:
            res = fn(_prog, _NeverCancel())
        except Exception as exc:  # noqa: BLE001
            _err(exc)
            return None
        _done(res)
        return None

    return ctx.job_manager.submit(
        JobLane.COMPUTE,
        fn,
        label=label,
        on_finished=_done,
        on_error=_err,
        on_progress=_prog,
        on_cancelled=_cancel,
    )
