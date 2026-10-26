# snowrunner_importer.py
# SPDX-License-Identifier: MIT
"""
SnowRunner / MudRunner "CombineXMesh" importer for Maya.
Converted from the Blender addon by Brooen (v2.0.0).

v3.3 更新日志：
核心逻辑更新说明：
  * 【终极修复】UV 写入时机：现在 _apply_uvs_to_mesh 被强制放在 _apply_skinning 之前调用。
    因为在带蒙皮(skinCluster)的历史链上，后期修改 UV 拓扑会被 Maya 依赖图(DG)静默丢弃。
  * 【终极修复】UV 写入 API：改用 API 2.0 的 MFnMesh.setUVs() + assignUVs()。
    通过顶点索引到 UV 索引的映射，完美处理游戏模型大量的 UV 接缝(Seam)，不再产生拉伸或全黑。
  * UV 集创建使用 mesh_fn.createUVSet()，避免 cmds.polyUVSet(create=True) 插入历史节点。
  * 材质系统支持纹理路径解析、sRGB/Raw 色彩空间设置、纯色 Fallback 兜底。
  * 蒙皮权重写入前进行零初始化与逐顶点归一化，防止幽灵权重导致顶点塌陷或飞散。
  * 骨骼构建支持长名绑定，避免短名冲突。
  * 包含 CombineXMesh 节点级重同步(Resync)机制，处理 cdt 碰撞网格尾部多余数据。
UV写入时机：
  * 在蒙皮（skinning）之前，使用 API 2.0 的 MFnMesh.setUVs() + assignUVs() 写入 UV。
    这能正确处理 UV 接缝（顶点到 UV 的映射），并避免了在应用 skinCluster（蒙皮）之后
    写入 UV 拓扑时发生的静默失败。使用 MFnMesh.createUVSet() 替代 cmds.polyUVSet()，
    以避免插入 createUVSet 历史节点（这会阻断数据流）。
其他修改：
  * 通过 -type "string"（"sRGB"/"Raw"）设置 file.colorSpace（色彩空间）。
  * 使用 doubleSided=True（双面显示）来原生修复黑面问题。
  * 骨骼创建使用 'orientation' 控制旋转，并使用 'absolute=True' 进行父子级绑定。
  * 通过移除强制的 '#' 自动编号，修复了材质命名冲突问题。
  * 每次导入时统一汇总缺失纹理的警告，而不是每个材质打印一条。
  * UV 失败现在会打印详细的 traceback（调用栈），而不是被静默吞掉。
  * 纹理文件夹路径通过 optionVar 持久化保存（跨会话记忆）。
  * 增加了用于查看二进制文件中内嵌 XML 头部（来自 CombineXMesh）的 XML 查看器。
  * “查看 XML”功能会自动使用上次导入的 CombineXMesh 文件；只有在没有记忆文件
    （或文件已丢失）时才会弹窗提示选择文件。
  * XML 查看器窗口使用 formLayout，使滚动文本框（scrollField）能够自动填满整个窗口。

蒙皮稳定性修复：
  * 在填充之前，显式地对 weights_flat 进行零初始化（之前的 setLength() 留下了未初始化的
    内存，导致在骨骼名称未能匹配到影响名称的顶点上产生垃圾权重，例如 1e80）。
  * 在写入之前，按每个顶点将权重归一化，确保总和为 1.0。
  * 没有解析出任何权重（所有槽位被丢弃）的顶点，将 100% 绑定到网格的父关节
    （fallback_joint），从而防止这些顶点“飞出”或塌陷到原点。
  * 当网格存在未解决的零权重顶点，或没有任何权重条目能匹配上影响骨骼时，会打印诊断警告。
  * _compute_vertex_weights（调色板 / linkedNodes 解析逻辑）与 v2.4 版本保持一致（未作改动）；
    仅仅是写入路径得到了加固。

节点级重同步（Resync）修复：
  * 一些 CombineXMesh 文件在碰撞（cdt）网格的 flag > 100 之后包含额外的尾部数据。
    其格式是未知的（量化/压缩的碰撞描述符），且长度不定（241字节 ~ 约10KB）。之前这会导致
    _parse_mesh 在节点中间停止，导致后续所有节点头部错位（引发“Bad string length”错误）。
  * 解析完每个节点后，parse_combinexmesh 会验证下一个偏移量是否看起来像一个合法的节点头。
    如果不是，它会向前扫描（每次 1 字节步进，最多 65536 字节），寻找下一个合法的头部并跳转过去。
    正常节点不受影响（验证会立即通过，零额外开销）。

骨骼长名绑定修复：
  * _apply_skinning 现在接收 joint_long_names（在骨骼创建时由 _build_skeleton 捕获，保证唯一），
    并传递给 cmds.skinCluster，而不是使用短名。这修复了当网格的短名与其父关节的短名冲突
    （例如 Ural5920m_half 中的 Ramabaza）时引发的 
    “ValueError: more than one object matches name '<joint>'”错误。
  * infl_name_to_idx 仍然基于 partialPathName()（短名）进行键值匹配，因此权重字典的匹配逻辑
    保持不变。
"""

from __future__ import print_function

import os
import re
import struct
import math
import traceback

import maya.api.OpenMaya as om
import maya.api.OpenMayaAnim as oma
import maya.cmds as cmds
import maya.mel as mel


# ===========================================================================
# Safe Maya naming
# ===========================================================================

_ILLEGAL_MAYA_CHARS = re.compile(r'[^A-Za-z0-9_]')


def _safe_maya_name(name, fallback="node"):
    if not name:
        return fallback
    s = _ILLEGAL_MAYA_CHARS.sub("_", str(name))
    if not s:
        return fallback
    if s[0].isdigit():
        s = "_" + s
    return s[:200]


def _rename_safe(node, desired_base):
    base = _safe_maya_name(desired_base, "node")
    try:
        return cmds.rename(node, base)
    except Exception as e:
        print("SnowRunnerImporter: rename %s -> %s failed: %r"
              % (node, base, e))
        return node


def _unique_scene_name(base):
    """Return a scene-wide unique node name derived from `base`."""
    base = _safe_maya_name(base, "mesh")
    if not cmds.objExists(base):
        return base
    i = 1
    while cmds.objExists("%s%d" % (base, i)):
        i += 1
    return "%s%d" % (base, i)


# ===========================================================================
# Binary parser
# ===========================================================================

ITEM_POSITION = 0x0000
ITEM_UV       = 0x0005
ITEM_NORMAL   = 0x0105
ITEM_UNK205   = 0x0205
ITEM_UNK305   = 0x0305
ITEM_WEIGHT   = 0x0405
ITEM_LINK     = 0x0505
ITEM_UV2      = 0x0605

ITEM_SIZES = {
    ITEM_POSITION: 12, ITEM_UV: 8, ITEM_NORMAL: 4, ITEM_UNK205: 4,
    ITEM_UNK305: 4, ITEM_WEIGHT: 4, ITEM_LINK: 4, ITEM_UV2: 8,
}


class MeshFormatError(Exception):
    pass


class Reader(object):
    __slots__ = ("d", "o")

    def __init__(self, data):
        self.d = data
        self.o = 0

    def tell(self):
        return self.o

    def seek(self, o):
        self.o = o

    def read(self, n):
        b = self.d[self.o:self.o + n]
        if len(b) != n:
            raise MeshFormatError(
                "Unexpected end of file (wanted %d bytes at 0x%X)" % (n, self.o))
        self.o += n
        return b

    def s32(self):
        return struct.unpack_from("<i", self.d, self._adv(4))[0]

    def u32(self):
        return struct.unpack_from("<I", self.d, self._adv(4))[0]

    def s16(self):
        return struct.unpack_from("<h", self.d, self._adv(2))[0]

    def u16(self):
        return struct.unpack_from("<H", self.d, self._adv(2))[0]

    def f32(self):
        return struct.unpack_from("<f", self.d, self._adv(4))[0]

    def f32s(self, n):
        return struct.unpack_from("<%df" % n, self.d, self._adv(4 * n))

    def _adv(self, n):
        o = self.o
        if o + n > len(self.d):
            raise MeshFormatError(
                "Unexpected end of file (wanted %d bytes at 0x%X)" % (n, o))
        self.o = o + n
        return o

    def name(self):
        ln = self.s32()
        if ln <= 0 or ln > 4096:
            raise MeshFormatError("Bad string length %d at 0x%X" % (ln, self.o - 4))
        s = self.read(ln - 1).decode("cp1251", errors="replace")
        self.read(1)
        return s

    def matrix_rows(self):
        return [list(self.f32s(4)) for _ in range(4)]


def _parse_vertex_type(r):
    count = r.s32()
    if count < 0 or count > 64:
        raise MeshFormatError("Bad vertexType count %d at 0x%X" % (count, r.tell() - 4))
    defs = []
    for _ in range(count):
        r.s16(); off = r.s16(); dt = r.u16(); it = r.u16()
        if it not in ITEM_SIZES:
            raise MeshFormatError("Unknown vertex item type 0x%04X" % it)
        defs.append((off, dt, it))
    r.s32(); r.s32()
    return defs


def _parse_vertices(r, defs, count):
    positions = []
    normals = [] if any(d[2] == ITEM_NORMAL for d in defs) else None
    uv = [] if any(d[2] == ITEM_UV for d in defs) else None
    uv2 = [] if any(d[2] == ITEM_UV2 for d in defs) else None
    weights = [] if any(d[2] == ITEM_WEIGHT for d in defs) else None
    links = [] if any(d[2] == ITEM_LINK for d in defs) else None

    for _ in range(count):
        for _, _, it in defs:
            if it == ITEM_POSITION:
                positions.append(r.f32s(3))
            elif it == ITEM_UV:
                uv.append(r.f32s(2))
            elif it == ITEM_NORMAL:
                b = r.read(4)
                normals.append(tuple(
                    (float(c) - 128.0) / (127.0 if c >= 128 else 128.0)
                    for c in b[:3]))
            elif it == ITEM_UV2:
                uv2.append(r.f32s(2))
            elif it == ITEM_WEIGHT:
                b = r.read(4)
                weights.append((b[0] / 255.0, b[1] / 255.0, b[2] / 255.0, b[3] / 255.0))
            elif it == ITEM_LINK:
                links.append(tuple(r.read(4)))
            else:
                r.read(ITEM_SIZES[it])

    return {"positions": positions, "normals": normals, "uv": uv, "uv2": uv2,
            "weights": weights, "links": links}


def _parse_submesh_header(r):
    return {"materialIndex": r.u32(), "triangleOffset": r.u32(),
            "triangleCount": r.u32(), "vertexOffset": r.u32(),
            "vertexCount": r.u32()}


def _parse_mesh(r, link_in_count):
    m = {}
    m["vertexCount"] = r.s32()
    m["triangleCount"] = r.s32()
    m["name"] = r.name()
    r.s32()
    material_count = r.s32()
    r.s32()
    if not (0 <= material_count <= 4096):
        raise MeshFormatError("Bad material count %d" % material_count)
    m["materials"] = [r.name() for _ in range(material_count)]

    link_out = r.s32()
    if not (0 <= link_out <= 4096):
        raise MeshFormatError("Bad linkOutCount %d" % link_out)
    m["linkOutCount"] = link_out
    m["linkMatrices"] = [r.matrix_rows() for _ in range(link_out)]
    r.s16()

    if link_out == 0:
        r.f32s(6)
        submesh_count = r.s32()
        m["submeshes"] = [_parse_submesh_header(r) for _ in range(submesh_count)]
        for s in m["submeshes"]:
            s["indices"] = None
        m["linkedNodes"] = []
        defs = _parse_vertex_type(r)
        m["vertexDefs"] = defs
        m["vdata"] = _parse_vertices(r, defs, m["vertexCount"])
        m["triangles"] = list(struct.iter_unpack("<3H", r.read(6 * m["triangleCount"])))
        if link_in_count != 0:
            r.s16()
    else:
        r.s16()
        submesh_count = r.s32()
        index_counts = [r.s32() for _ in range(submesh_count)]
        subs = []
        for i in range(submesh_count):
            s = _parse_submesh_header(r)
            s["indices"] = [r.s32() for _ in range(index_counts[i])]
            subs.append(s)
        m["submeshes"] = subs
        m["linkedNodes"] = [r.s16() for _ in range(link_out)]
        r.f32s(6)
        r.read(4 * 6)
        defs = _parse_vertex_type(r)
        m["vertexDefs"] = defs
        m["vdata"] = _parse_vertices(r, defs, m["vertexCount"])
        m["triangles"] = list(struct.iter_unpack("<3H", r.read(6 * m["triangleCount"])))
        r.s16()

    flag = r.s16()
    if 4 <= flag <= 17:
        r.read(1)
        count = r.s16()
        r.read(1)
        r.read(count + 16)
        flag2 = r.s16()
        if flag2 > 100:
            r.matrix_rows()
    if flag > 100:
        r.matrix_rows()
    return m


def _parse_node(r):
    n = {}
    n["parentId"] = r.s16()
    n["id"] = r.s16()
    n["linkInCount"] = r.s16()
    r.s16()
    n["name"] = r.name()
    n["matrix"] = r.matrix_rows()
    pos = r.tell()
    vertex_count = r.s32()
    r.seek(pos)
    if vertex_count != 0:
        n["mesh"] = _parse_mesh(r, n["linkInCount"])
    else:
        r.read(4)
        n["mesh"] = None
    return n


def _is_valid_node_start(data, offset, min_nid=-1):
    """检查 offset 处是否是合法节点头。

    只在用户勾选 "Enable node resync" 时才被调用。
    对于不需要 resync 的文件（如 Zetros），此函数完全不参与解析，
    因此不会引入误判。
    """
    if offset + 12 + 80 + 64 + 4 > len(data):
        return False
    try:
        pid, nid, lin, pad = struct.unpack_from("<hhhh", data, offset)
        if nid <= min_nid:
            return False
        if not (-1000 <= pid <= 65535 and 0 <= nid <= 65535
                and 0 <= lin <= 10 and pad == 0):
            return False
        nl = struct.unpack_from("<i", data, offset + 8)[0]
        if not (1 <= nl <= 80):
            return False
        name_start = offset + 12
        name_end = name_start + nl - 1
        if name_end + 1 > len(data):
            return False
        for i in range(name_start, name_end):
            if not (32 <= data[i] < 127):
                return False
        matrix_start = name_end + 1
        if matrix_start + 64 > len(data):
            return False
        w = struct.unpack_from("<f", data, matrix_start + 60)[0]
        if not (0.99 <= w <= 1.01):
            return False
        return True
    except Exception:
        return False


# 扫描上限：单次最多向后扫描 64KB 寻找合法节点头。
# Ural5920m_half 的 cdt 尾部最大 1188 字节；BWL_crawlers_lite 的 cdt
# 尾部更长（>4096），故放宽到 64KB 以覆盖所有车型。
_RESYNC_SCAN_LIMIT = 65536


def parse_combinexmesh(filepath, enable_resync=False):
    """解析 CombineXMesh 二进制文件。

    enable_resync=False（默认）：
        保持 v2.4 原始行为。遇到 cdt 碰撞网格尾部附带未知数据时，
        后续节点偏移会错位，报 "Bad string length" 错误。
    enable_resync=True：
        每解析完一个节点，校验下一偏移是否为合法节点头；不是则按
        1 字节步进向后扫描（上限 64KB），跳过多余字节。适用于
        Ural5920m_half / BWL_crawlers_lite 等带 cdt 尾部数据的文件。
        注意：对 Zetros 等 nid 重置的文件可能造成误判，导致层级错误，
        仅在遇到解析失败时开启。
    """
    with open(filepath, "rb") as fh:
        data = fh.read()
    r = Reader(data)

    xml_length = r.s32()
    if not (2 < xml_length < len(data)):
        raise MeshFormatError("Not a CombineXMesh file (bad XML header length)")
    xml = r.read(xml_length - 2).decode("cp1251", errors="replace")
    if "<" not in xml[:64]:
        raise MeshFormatError("Not a CombineXMesh file (missing XML header)")
    r.read(6)

    node_count = r.s32()
    r.f32s(6)
    r.s32()
    if not (0 < node_count <= 65535):
        raise MeshFormatError("Bad node count %d" % node_count)

    nodes = []
    for i in range(node_count):
        try:
            nodes.append(_parse_node(r))
        except MeshFormatError as e:
            raise MeshFormatError(
                "Failed parsing node %d/%d: %s" % (i, node_count, e))

        # --- Resync: 若当前偏移不是合法节点头，扫描到下一个合法起点 ---
        # 用于处理 cdt 碰撞网格在 flag>100 之后附带额外数据的情况，
        # 那部分数据格式未知（量化/压缩的碰撞描述），长度范围 241..~10KB。
        # 扫描步进 1 字节，上限 64KB。正常节点读完后偏移立即通过校验，
        # 零额外开销。
        if enable_resync and i < node_count - 1:
            prev_nid = nodes[-1]["id"]
            if not _is_valid_node_start(r.d, r.tell(), min_nid=prev_nid):
                base = r.tell()
                found = False
                for delta in range(1, _RESYNC_SCAN_LIMIT):
                    if _is_valid_node_start(r.d, base + delta,
                                             min_nid=prev_nid):
                        r.seek(base + delta)
                        found = True
                        print("SnowRunnerImporter: resync after node %d (%r): "
                              "skipped %d byte(s) at 0x%X"
                              % (i, nodes[-1].get("name", "?"), delta, base))
                        break
                if not found:
                    raise MeshFormatError(
                        "Cannot resync after node %d (%r): no valid node "
                        "header within %d bytes (at 0x%X)"
                        % (i, nodes[-1].get("name", "?"),
                           _RESYNC_SCAN_LIMIT, base))
    return {"xml": xml, "nodes": nodes}


def parse_xml_materials(xml):
    result = {}
    for tag, block in re.findall(r"<(MaterialOverride|Material)\b(.*?)/>", xml, re.S):
        attrs = dict(re.findall(r'(\w+)\s*=\s*"([^"]*)"', block))
        name = attrs.get("TargetMaterialName") if tag == "MaterialOverride" \
            else attrs.get("Name")
        if name:
            merged = result.setdefault(name, {})
            merged.update(attrs)
    return result


# ===========================================================================
# Pure-Python matrix math (row-vector convention: v' = v * M)
# ===========================================================================

def _mat4_mul(a, b):
    out = [[0.0] * 4 for _ in range(4)]
    for i in range(4):
        ai0, ai1, ai2, ai3 = a[i]
        for j in range(4):
            out[i][j] = (ai0 * b[0][j] + ai1 * b[1][j] +
                         ai2 * b[2][j] + ai3 * b[3][j])
    return out


def _mat4_xform_point(m, p):
    x, y, z = p[0], p[1], p[2]
    return (x * m[0][0] + y * m[1][0] + z * m[2][0] + m[3][0],
            x * m[0][1] + y * m[1][1] + z * m[2][1] + m[3][1],
            x * m[0][2] + y * m[1][2] + z * m[2][2] + m[3][2])


def _mat3_inverse_transpose(m3):
    """Return inverse-transpose of a 3x3 matrix, or None if singular."""
    a, b, c = m3[0]
    d, e, f = m3[1]
    g, h, i = m3[2]
    det = (a * (e * i - f * h)
           - b * (d * i - f * g)
           + c * (d * h - e * g))
    if abs(det) < 1e-12:
        return None
    inv_det = 1.0 / det
    return [
        [(e * i - f * h) * inv_det, (c * h - b * i) * inv_det,
         (b * f - c * e) * inv_det],
        [(f * g - d * i) * inv_det, (a * i - c * g) * inv_det,
         (c * d - a * f) * inv_det],
        [(d * h - e * g) * inv_det, (b * g - a * h) * inv_det,
         (a * e - b * d) * inv_det],
    ]


def _mat3_xform_vec(m3, v):
    x, y, z = v[0], v[1], v[2]
    return (x * m3[0][0] + y * m3[1][0] + z * m3[2][0],
            x * m3[0][1] + y * m3[1][1] + z * m3[2][1],
            x * m3[0][2] + y * m3[1][2] + z * m3[2][2])


def _mirror_x_point(p):
    return (-p[0], p[1], p[2])


def _compute_world_matrices(nodes):
    by_id = {}
    for i, n in enumerate(nodes):
        by_id.setdefault(n["id"], i)
    worlds = [None] * len(nodes)

    def world(i):
        if worlds[i] is not None:
            return worlds[i]
        n = nodes[i]
        local = n["matrix"]
        pid = n["parentId"]
        if pid >= 0 and pid in by_id and by_id[pid] != i:
            m = _mat4_mul(local, world(by_id[pid]))
        else:
            m = local
        worlds[i] = m
        return m

    for i in range(len(nodes)):
        world(i)
    return worlds, by_id


def _unique_names(nodes):
    names = {}
    used = set()
    for i, n in enumerate(nodes):
        base = n.get("name") or ("node_%d" % n["id"])
        name = base
        k = 1
        while name in used:
            name = "%s_%03d" % (base, k)
            k += 1
        used.add(name)
        names[i] = name
    return names


# ===========================================================================
# Determining which nodes are REAL joints
# ===========================================================================

def _nodes_needing_joint(nodes, by_id):
    needed = set()
    for n in nodes:
        pid = n["parentId"]
        if pid >= 0 and pid in by_id:
            pidx = by_id[pid]
            if pidx != by_id.get(n["id"], -1):
                needed.add(pidx)
    for n in nodes:
        m = n.get("mesh")
        if not m or m.get("linkOutCount", 0) <= 0:
            continue
        for linked_id in m.get("linkedNodes", []):
            if linked_id in by_id:
                needed.add(by_id[linked_id])
    return needed


def _nearest_joint_ancestor_index(nodes, by_id, need_joint, i):
    pid = nodes[i]["parentId"]
    seen = {i}
    while pid >= 0 and pid in by_id:
        pidx = by_id[pid]
        if pidx in seen:
            return None
        seen.add(pidx)
        if pidx in need_joint:
            return pidx
        pid = nodes[pidx]["parentId"]
    return None


# ===========================================================================
# Color helpers
# ===========================================================================

def _hsv_to_rgb(h, s, v):
    if s <= 0.0:
        return (v, v, v)
    h = h % 1.0
    i = int(h * 6.0)
    f = h * 6.0 - i
    p = v * (1.0 - s)
    q = v * (1.0 - s * f)
    t = v * (1.0 - s * (1.0 - f))
    i %= 6
    if i == 0: return (v, t, p)
    if i == 1: return (q, v, p)
    if i == 2: return (p, v, t)
    if i == 3: return (p, q, v)
    if i == 4: return (t, p, v)
    return (v, p, q)


def _color_for_name(name, index=0):
    h = 0
    for ch in (name or ""):
        h = (h * 131 + ord(ch)) & 0xFFFFFFFF
    hue = ((h % 360) / 360.0 + index * 0.137) % 1.0
    return _hsv_to_rgb(hue, 0.85, 0.95)


# ===========================================================================
# Skeleton construction
# ===========================================================================

def _get_maya_matrix(w):
    """将行主序矩阵转换为 Maya 列主序（X 轴镜像），并剥离缩放。"""
    tx, ty, tz = -w[3][0], w[3][1], w[3][2]

    def normalize(v):
        l = math.sqrt(v[0]**2 + v[1]**2 + v[2]**2)
        if l > 1e-8:
            return [x / l for x in v]
        return v

    x_axis = normalize([-w[0][0], -w[1][0], -w[2][0]])
    y_axis = normalize([ w[0][1],  w[1][1],  w[2][1]])
    z_axis = normalize([ w[0][2],  w[1][2],  w[2][2]])

    return [
        x_axis[0], x_axis[1], x_axis[2], 0.0,
        y_axis[0], y_axis[1], y_axis[2], 0.0,
        z_axis[0], z_axis[1], z_axis[2], 0.0,
        tx,        ty,        tz,        1.0
    ]


def _build_skeleton(nodes, worlds, joint_names, need_joint, scale=1.0):
    by_id = {}
    for i, n in enumerate(nodes):
        by_id.setdefault(n["id"], i)

    joint_by_index = [None] * len(nodes)
    actual_names = [None] * len(nodes)
    joint_long_names = [None] * len(nodes)

    def create_joint(i):
        if joint_by_index[i] is not None:
            return joint_by_index[i]

        parent_j = None
        pidx = _nearest_joint_ancestor_index(nodes, by_id, need_joint, i)
        if pidx is not None:
            parent_j = create_joint(pidx)

        cmds.select(clear=True)

        w = worlds[i]
        m = _get_maya_matrix(w)
        if scale != 1.0:
            for r in range(3):
                for c in range(4):
                    m[r * 4 + c] *= scale

        temp = cmds.spaceLocator(absolute=True)[0]
        cmds.xform(temp, matrix=m, worldSpace=True)
        rot = cmds.getAttr(temp + ".rotate")[0]
        cmds.delete(temp)

        pos = (-w[3][0], w[3][1], w[3][2])
        if scale != 1.0:
            pos = (pos[0] * scale, pos[1] * scale, pos[2] * scale)

        j = cmds.joint(position=pos, orientation=rot, name=joint_names[i])

        actual_names[i] = j
        joint_by_index[i] = j

        if parent_j:
            cmds.parent(j, parent_j, absolute=True)

        try:
            longs = cmds.ls(j, long=True)
            if longs:
                joint_long_names[i] = longs[0]
        except Exception:
            pass
        return j

    for i in range(len(nodes)):
        if i in need_joint:
            create_joint(i)
    cmds.select(clear=True)

    created = sum(1 for j in joint_by_index if j is not None)
    print("SnowRunnerImporter: created %d joint(s) (of %d node(s))"
          % (created, len(nodes)))

    return actual_names, joint_long_names


# ===========================================================================
# Mesh creation
# ===========================================================================

def _make_mpoint_array(positions):
    arr = om.MPointArray()
    arr.setLength(len(positions))
    for i, p in enumerate(positions):
        arr[i] = om.MPoint(p[0], p[1], p[2])
    return arr


def _create_mesh(desired_name, verts, faces, uv_layers, normals,
                 parent_long=None, flip_v=True):
    pts = _make_mpoint_array(verts)

    poly_counts = om.MIntArray()
    poly_connects = om.MIntArray()
    for f in faces:
        poly_counts.append(3)
        poly_connects.append(f[0])
        poly_connects.append(f[1])
        poly_connects.append(f[2])

    # 1. 创建无 UV 的网格
    mesh_fn = om.MFnMesh()
    transform_mobj = mesh_fn.create(pts, poly_counts, poly_connects)

    if transform_mobj is None or transform_mobj.isNull():
        return None, None

    transform_long = ""
    try:
        dag_fn = om.MFnDagNode(transform_mobj)
        short_name = dag_fn.partialPathName()
        ls_res = cmds.ls(short_name, long=True)
        transform_long = ls_res[0] if ls_res else short_name
    except Exception as e:
        print("SnowRunnerImporter: cannot resolve name for new mesh %r: %r" % (desired_name, e))
        return None, None

    safe = _safe_maya_name(desired_name, "mesh")
    try:
        transform_long = cmds.rename(transform_long, safe)
        if transform_long and not transform_long.startswith("|"):
            transform_long = (cmds.ls(transform_long, long=True) or [transform_long])[0]
    except Exception as e:
        print("SnowRunnerImporter: rename %s -> %s failed: %r" % (transform_long, safe, e))

    # 2. 解决黑面并平滑
    try:
        shapes = cmds.listRelatives(transform_long, shapes=True) or []
        for s in shapes:
            cmds.setAttr(s + ".doubleSided", 1)
        for i in range(mesh_fn.numEdges):
            mesh_fn.setEdgeSmoothing(i, True)
    except Exception:
        pass

    # 3. 赋予法线
    if normals:
        n_arr = om.MFloatVectorArray()
        for n in normals:
            n_arr.append(om.MFloatVector(n[0], n[1], n[2]))
        try:
            mesh_fn.setVertexNormals(n_arr)
        except Exception:
            pass

    return transform_long, transform_mobj


def _apply_uvs_to_mesh(mesh_long, faces, uv_layers, flip_v):
    """
    在蒙皮前，用 API 2.0 的 MFnMesh.setUVs() + assignUVs() 写入面角 UV。
    """
    if not uv_layers:
        return
    try:
        shapes = cmds.listRelatives(mesh_long, shapes=True, fullPath=True) or []
        if not shapes:
            return
        shape_name = shapes[0]

        sel = om.MSelectionList()
        sel.add(shape_name)
        dag = sel.getDagPath(0)
        mesh_fn = om.MFnMesh(dag)

        for layer_idx, (uv_name, uv_data) in enumerate(uv_layers):
            if not uv_data:
                continue

            uv_set_name = "map1" if layer_idx == 0 else _safe_maya_name(uv_name, "uvSet")
            
            # 使用 API 创建 UV 集，避免插入 createUVSet 历史节点
            uv_sets = mesh_fn.getUVSetNames()
            if uv_set_name not in uv_sets:
                mesh_fn.createUVSet(uv_set_name)

            # 步骤 1：建立顶点索引 -> UV 索引映射（处理 UV 接缝）
            vert_to_uv = {}
            u_vals = []
            v_vals = []
            for face in faces:
                for vert_idx in face:
                    if vert_idx not in vert_to_uv:
                        if 0 <= vert_idx < len(uv_data):
                            u, v = uv_data[vert_idx]
                            vert_to_uv[vert_idx] = len(u_vals)
                            u_vals.append(float(u))
                            v_vals.append(1.0 - float(v) if flip_v else float(v))
                        else:
                            vert_to_uv[vert_idx] = len(u_vals)
                            u_vals.append(0.0)
                            v_vals.append(0.0)

            # 步骤 2：写入唯一 UV 坐标
            u_array = om.MFloatArray(u_vals)
            v_array = om.MFloatArray(v_vals)
            mesh_fn.setUVs(u_array, v_array, uv_set_name)

            # 步骤 3：构造 assignUVs 参数
            face_counts = om.MIntArray()
            face_uv_ids = om.MIntArray()
            for face in faces:
                face_counts.append(len(face))
                for vert_idx in face:
                    face_uv_ids.append(vert_to_uv[vert_idx])

            # 步骤 4：分配 UV ID 到面角
            mesh_fn.assignUVs(face_counts, face_uv_ids, uv_set_name)

            print("SnowRunnerImporter: UV applied via API on %s: %d face(s), %d uv(s), uvSet=%r"
                  % (shape_name, len(face_counts), len(u_vals), uv_set_name))

        # 最后强制切回 map1 作为激活集
        cmds.polyUVSet(shape_name, currentUVSet=True, uvSet="map1")

    except Exception:
        traceback.print_exc()
        print("SnowRunnerImporter: UV setup failed for %r" % mesh_long)


# ===========================================================================
# Material system
# ===========================================================================

TEXTURE_EXTS = (".dds", ".tga", ".png", ".jpg", ".tif")
NONCOLOR_KEYS = ("NormalMap", "ShadingMap")

COLLISION_MATERIAL_NAME = "SnowRunner_Collision"
COLLISION_COLOR = (1.0, 0.30, 0.05)
COLLISION_TRANSPARENCY = 0.35

_MATERIAL_CACHE = {}


def _set_file_color_space(file_node, key):
    """Maya 2018+ 里 file.colorSpace 是 enum 类型，不能用裸 int 设置。
    优先用字符串 + -type string，回退到旧版 int 写法。"""
    if key in NONCOLOR_KEYS:
        cs_str, cs_int = "Raw", 1
    else:
        cs_str, cs_int = "sRGB", 0

    try:
        cmds.setAttr(file_node + ".colorSpace", cs_str, type="string")
        return
    except Exception:
        pass
    try:
        cmds.setAttr(file_node + ".colorSpace", cs_int)
    except Exception as e:
        print("SnowRunnerImporter: could not set colorSpace on %s: %r"
              % (file_node, e))


class MaterialBuilder(object):
    def __init__(self, tex_dir):
        self.tex_dir = tex_dir
        self.file_index = self._index_textures(tex_dir)
        self.cache = {}
        # 记录本次导入中缺失纹理的材质名，用于最后统一警告
        self._missing_texture_mats = []

    @staticmethod
    def _index_textures(tex_dir):
        index = {}
        if tex_dir and os.path.isdir(tex_dir):
            for root, _dirs, files in os.walk(tex_dir):
                for f in files:
                    index.setdefault(f.lower(), os.path.join(root, f))
        return index

    def resolve_texture(self, ref):
        if not ref or (not self.file_index and not self.tex_dir):
            return None
        rel = ref.replace("\\", "/").strip("/")
        direct = os.path.join(self.tex_dir, rel)
        if os.path.isfile(direct):
            return direct
        stem = os.path.splitext(os.path.basename(rel))[0].lower()
        flat = os.path.splitext(rel)[0].replace("/", "_").lower()
        for base in (stem, flat):
            for ext in TEXTURE_EXTS:
                hit = self.file_index.get(base + ext)
                if hit:
                    return hit
        for ext in TEXTURE_EXTS:
            suffix = stem + ext
            for fname, path in self.file_index.items():
                if fname.endswith(suffix):
                    return path
        return None

    def get(self, name, props=None, fallback_color=None):
        if name in self.cache:
            return self.cache[name]
        if name in _MATERIAL_CACHE:
            self.cache[name] = _MATERIAL_CACHE[name]
            return _MATERIAL_CACHE[name]

        props = props or {}
        resolved = {}
        for key, value in props.items():
            if key.endswith("Map") and value:
                path = self.resolve_texture(value)
                if path:
                    resolved[key] = path

        try:
            if resolved:
                sg = self._build_textured(name, resolved)
            else:
                if props and name not in self._missing_texture_mats:
                    self._missing_texture_mats.append(name)
                color = fallback_color or _color_for_name(name)
                sg = self._build_solid_phong(name, color)
        except Exception:
            traceback.print_exc()
            print("SnowRunnerImporter: material %r build failed" % name)
            sg = None

        self.cache[name] = sg
        _MATERIAL_CACHE[name] = sg
        return sg

    def report_missing_textures(self):
        """将本次导入中所有缺失纹理的材质合并为一条警告。"""
        if not self._missing_texture_mats:
            return
        mats = self._missing_texture_mats
        self._missing_texture_mats = []
        print("SnowRunnerImporter: WARNING: no textures found for %d material(s): %s "
              "(check your textures folder!). Using solid color fallback."
              % (len(mats), ", ".join(repr(m) for m in mats)))

    def get_collision(self):
        if COLLISION_MATERIAL_NAME in _MATERIAL_CACHE:
            return _MATERIAL_CACHE[COLLISION_MATERIAL_NAME]
        try:
            sg = self._build_solid_phong(
                COLLISION_MATERIAL_NAME, COLLISION_COLOR,
                transparency=COLLISION_TRANSPARENCY)
        except Exception:
            traceback.print_exc()
            sg = None
        _MATERIAL_CACHE[COLLISION_MATERIAL_NAME] = sg
        return sg

    @staticmethod
    def _acquire_phong(name):
        safe = _safe_maya_name(name, "phong")
        if cmds.objExists(safe):
            if cmds.nodeType(safe) == "phong":
                return safe
            safe = safe + "#"
        try:
            return cmds.shadingNode("phong", asShader=True, name=safe)
        except Exception:
            return cmds.shadingNode("phong", asShader=True, name=safe + "#")

    def _build_solid_phong(self, name, rgb, transparency=0.0):
        sg_name = _safe_maya_name(name, "mat") + "_SG"
        shader = self._acquire_phong(name)

        cmds.setAttr(shader + ".color", rgb[0], rgb[1], rgb[2], type="double3")
        cmds.setAttr(shader + ".cosinePower", 15.0)
        cmds.setAttr(shader + ".specularColor", 0.15, 0.15, 0.15, type="double3")
        if transparency > 0.0:
            cmds.setAttr(shader + ".transparency",
                         transparency, transparency, transparency,
                         type="double3")
        return self._ensure_shading_group(sg_name, shader)

    def _build_textured(self, name, resolved_maps):
        sg_name = _safe_maya_name(name, "mat") + "_SG"
        shader = self._acquire_phong(name)
        cmds.setAttr(shader + ".color", 0.8, 0.8, 0.8, type="double3")
        cmds.setAttr(shader + ".cosinePower", 15.0)
        cmds.setAttr(shader + ".specularColor", 0.15, 0.15, 0.15, type="double3")
        for key, path in resolved_maps.items():
            self._wire_texture(shader, name, key, path)
        return self._ensure_shading_group(sg_name, shader)

    @staticmethod
    def _ensure_shading_group(sg_name, shader):
        if cmds.objExists(sg_name):
            sg = sg_name
        else:
            sg = cmds.sets(renderable=True, noSurfaceShader=True, empty=True)
            try:
                sg = cmds.rename(sg, sg_name)
            except Exception:
                try:
                    sg = cmds.rename(sg, sg_name + "#")
                except Exception:
                    pass
        try:
            cmds.connectAttr(shader + ".outColor", sg + ".surfaceShader",
                             force=True)
        except Exception as e:
            print("SnowRunnerImporter: connectAttr failed %s -> %s: %r"
                  % (shader, sg, e))
        return sg

    def _wire_texture(self, shader, mat_name, key, path):
        safe = _safe_maya_name(mat_name, "mat")
        file_node = cmds.shadingNode("file", asTexture=True,
                                     name="%s_%s_file#" % (safe, key))
        cmds.setAttr(file_node + ".fileTextureName", path, type="string")
        # Maya 2018+ colorSpace 是 enum，必须用 -type string 传字符串
        _set_file_color_space(file_node, key)
        p2d = cmds.shadingNode("place2dTexture", asUtility=True,
                               name="%s_%s_p2d#" % (safe, key))
        cmds.connectAttr(p2d + ".outUV", file_node + ".uvCoord", force=True)
        cmds.connectAttr(p2d + ".outUvFilterSize",
                         file_node + ".uvFilterSize", force=True)
        if key == "AlbedoMap":
            cmds.connectAttr(file_node + ".outColor", shader + ".color",
                             force=True)
        elif key == "NormalMap":
            bump = cmds.shadingNode("bump2d", asUtility=True,
                                    name="%s_%s_bump#" % (safe, key))
            cmds.connectAttr(file_node + ".outAlpha", bump + ".bumpValue",
                             force=True)
            cmds.connectAttr(bump + ".outNormal", shader + ".normalCamera",
                             force=True)


# ===========================================================================
# Skinning
# ===========================================================================

def _apply_skinning(mesh_name, joint_names, joint_long_names, vertex_weights,
                    fallback_joint=None):
    if not joint_names:
        return
    num_verts = len(vertex_weights)
    if num_verts == 0:
        return

    affected = set()
    for wmap in vertex_weights:
        affected.update(wmap.keys())

    # 收集有效关节：短名用于权重匹配，可信长名用于 skinCluster 绑定。
    # joint_long_names 由 _build_skeleton 在关节刚创建时用 cmds.ls(j, long=True)
    # 捕获，此刻场景里只有该关节，返回的长名绝对唯一。不调用 cmds.ls(列表)
    # 动态解析，避免之前短名解析膨胀导致 skinCluster 失败的问题。
    valid_joints_short = []
    valid_joints_long = []
    for idx, j in enumerate(joint_names):
        if j not in affected:
            continue
        if not cmds.objExists(j):
            continue
        long_name = None
        if idx < len(joint_long_names):
            long_name = joint_long_names[idx]
        if not long_name or not cmds.objExists(long_name):
            long_name = j  # 兜底：无长名时用短名
        valid_joints_short.append(j)
        valid_joints_long.append(long_name)

    if not valid_joints_long:
        print("SnowRunnerImporter: no valid joints for %s" % mesh_name)
        return

    try:
        result = cmds.skinCluster(
            mesh_name, *valid_joints_long,
            bindMethod=0, skinMethod=0, normalizeWeights=0,
            maximumInfluences=4, obeyMaxInfluences=True)
    except Exception as e:
        print("SnowRunnerImporter: skinCluster failed for %s: %r"
              % (mesh_name, e))
        return

    skin_cluster = None
    for node in result:
        if cmds.nodeType(node) == "skinCluster":
            skin_cluster = node
            break
    if skin_cluster is None:
        skin_cluster = result[0]

    sel = om.MSelectionList()
    sel.add(skin_cluster)
    skin_fn = oma.MFnSkinCluster(sel.getDependNode(0))

    influences = skin_fn.influenceObjects()
    num_infl = len(influences)
    infl_name_to_idx = {}
    infl_indices = om.MIntArray()
    for i in range(num_infl):
        # partialPathName() 返回短名，与权重字典的 key 匹配
        infl_name_to_idx[influences[i].partialPathName()] = i
        infl_indices.append(i)

    # 零初始化，避免 setLength 后未初始化内存带来的垃圾权重值。
    weights_flat = om.MDoubleArray()
    weights_flat.setLength(num_verts * num_infl)
    for i in range(len(weights_flat)):
        weights_flat[i] = 0.0

    fallback_idx = None
    if fallback_joint:
        fallback_idx = infl_name_to_idx.get(fallback_joint)

    matched_entries = 0
    zero_after_match = 0
    for vi in range(num_verts):
        wmap = vertex_weights[vi]
        s = 0.0
        for bone, w in wmap.items():
            idx = infl_name_to_idx.get(bone)
            if idx is None:
                continue
            weights_flat[vi * num_infl + idx] = float(w)
            s += float(w)
            matched_entries += 1
        if s > 1e-8:
            # 逐顶点归一化，保证权重和 = 1
            if abs(s - 1.0) > 1e-4:
                inv = 1.0 / s
                for k in range(num_infl):
                    weights_flat[vi * num_infl + k] *= inv
        else:
            # 零权重顶点兜底到 mesh 的父关节，避免塌陷到原点
            zero_after_match += 1
            if fallback_idx is not None:
                weights_flat[vi * num_infl + fallback_idx] = 1.0

    if matched_entries == 0:
        print("SnowRunnerImporter: WARNING: %s -- no weight entry matched any "
              "influence (mesh=%d verts, influence=%d, affected_bones=%d)"
              % (mesh_name, num_verts, num_infl, len(affected)))
    if zero_after_match > 0:
        print("SnowRunnerImporter: WARNING: %s -- %d zero-weight vertex(es), "
              "fallback=%s" % (mesh_name, zero_after_match,
                                fallback_joint or "<none>"))

    vids = om.MIntArray()
    vids.setLength(num_verts)
    for i in range(num_verts):
        vids[i] = i
    comp_fn = om.MFnSingleIndexedComponent()
    comp_obj = comp_fn.create(om.MFn.kMeshVertComponent)
    comp_fn.addElements(vids)

    mesh_sel = om.MSelectionList()
    mesh_sel.add(mesh_name)
    mesh_dag = mesh_sel.getDagPath(0)

    try:
        skin_fn.setWeights(mesh_dag, comp_obj, infl_indices,
                           weights_flat, False)
    except Exception as e:
        print("SnowRunnerImporter: setWeights failed for %s: %r"
              % (mesh_name, e))


# ===========================================================================
# Per-node mesh assembly
# ===========================================================================

def _is_collision_mesh(m, vdata):
    return vdata["uv"] is None and vdata["normals"] is None


def _build_normals(m, vdata, world, skinned, options):
    if not vdata["normals"] or not options.get("import_normals", True):
        return None

    if skinned:
        normal_mat = None
    else:
        world_3 = [row[:3] for row in world[:3]]
        normal_mat = _mat3_inverse_transpose(world_3)

    out = []
    for n in vdata["normals"]:
        if normal_mat is None:
            nx, ny, nz = n[0], n[1], n[2]
        else:
            nx, ny, nz = _mat3_xform_vec(normal_mat, n)
        nx = -nx
        length = (nx * nx + ny * ny + nz * nz) ** 0.5
        if length > 1e-8:
            out.append((nx / length, ny / length, nz / length))
        else:
            out.append((0.0, 0.0, 1.0))
    return out


def _parent_joint_index(node_index, nodes, by_id, need_joint):
    if node_index in need_joint:
        return node_index
    return _nearest_joint_ancestor_index(nodes, by_id, need_joint, node_index)


def _build_mesh_for_node(node, node_index, nodes, worlds, by_id,
                         actual_joint_names, joint_long_names, need_joint,
                         material_builder, overrides, options):
    m = node["mesh"]
    vdata = m["vdata"]
    positions = vdata["positions"]
    if not positions:
        return None

    is_collision = _is_collision_mesh(m, vdata)
    is_joint = node_index in need_joint
    print("  [mesh] %-45s v=%-6d t=%-6d mats=%d collision=%s joint=%s"
          % ((m["name"] or node["name"] or "?")[:45],
             len(positions), len(m["triangles"]),
             len(m["materials"]), is_collision, is_joint))

    skinned = m["linkOutCount"] > 0
    world = worlds[node_index]
    scale = options.get("scale", 1.0)

    # 【顶点计算】：保持版本 2 逻辑，蒙皮网格不乘 world（防止双重位移）
    verts = []
    if skinned:
        for p in positions:
            mp = _mirror_x_point(p)
            if scale != 1.0:
                verts.append((mp[0] * scale, mp[1] * scale, mp[2] * scale))
            else:
                verts.append(mp)
    else:
        for p in positions:
            world_p = _mat4_xform_point(world, p)
            mp = _mirror_x_point(world_p)
            if scale != 1.0:
                verts.append((mp[0] * scale, mp[1] * scale, mp[2] * scale))
            else:
                verts.append(mp)

    faces = [(t[0], t[2], t[1]) for t in m["triangles"]]

    uv_layers = []
    if vdata["uv"]:
        uv_layers.append(("UVMap", vdata["uv"]))
    if vdata["uv2"]:
        uv_layers.append(("UVMap2", vdata["uv2"]))

    normals_out = _build_normals(m, vdata, world, skinned, options)

    node_name_safe = _safe_maya_name(node.get("name") or "node", "node")
    if is_collision:
        desired = "cdt"
    else:
        base = m["name"] if m["name"] else node_name_safe
        if base[:5].lower() == "mesh_" and len(base) > 5:
            base = base[5:]
        desired = base

    mesh_long, _ = _create_mesh(
        desired, verts, faces, uv_layers, normals_out,
        parent_long=None,
        flip_v=options.get("flip_v", True))
    if not mesh_long:
        print("SnowRunnerImporter: mesh creation failed for %r" % desired)
        return None

    mat_names = m["materials"]
    if is_collision:
        sg = material_builder.get_collision()
        if sg:
            _assign_faces_to_sg(mesh_long, list(range(len(faces))), sg)
    elif mat_names:
        mat_idx = [0] * len(faces)
        if len(mat_names) > 1 and m["submeshes"]:
            for s in m["submeshes"]:
                mi = min(s["materialIndex"], len(mat_names) - 1)
                for t in range(s["triangleOffset"],
                               min(s["triangleOffset"] + s["triangleCount"],
                                   len(faces))):
                    mat_idx[t] = mi
        by_mat = {}
        for fi, mi in enumerate(mat_idx):
            by_mat.setdefault(mi, []).append(fi)
        for mi, face_list in by_mat.items():
            if mi >= len(mat_names):
                continue
            mat_name = mat_names[mi]
            props = overrides.get(mat_name, {})
            sg = material_builder.get(
                mat_name, props,
                fallback_color=_color_for_name(mat_name, index=mi))
            if sg is None:
                continue
            _assign_faces_to_sg(mesh_long, face_list, sg)
    else:
        default_name = (node.get("name") or desired) + "_default"
        sg = material_builder.get(default_name, {},
                                  fallback_color=_color_for_name(default_name))
        if sg:
            _assign_faces_to_sg(mesh_long, list(range(len(faces))), sg)

    parent_idx = _parent_joint_index(node_index, nodes, by_id, need_joint)
    parent_long = joint_long_names[parent_idx] if parent_idx is not None else None

    # =========================================================================
    # 【核心修复：解决移动根骨骼时偏移（Double Transform）】
    # 对于带有 skinCluster 的网格，绝对不能被 Parent，也不能改变 Pivot。
    # 只有静态网格（如 cdt 碰撞体）才执行这些操作。
    # =========================================================================
    if not skinned:
        if parent_long and cmds.objExists(parent_long):
            try:
                res = cmds.parent(mesh_long, parent_long, absolute=True, shape=False)
                if res:
                    mesh_long = res[0]
            except Exception as e:
                print("SnowRunnerImporter: parent %s -> %s failed: %r" % (mesh_long, parent_long, e))

        try:
            cmds.CenterPivot(mesh_long)
        except Exception as e:
            print("SnowRunnerImporter: CenterPivot failed for %s: %r" % (mesh_long, e))

    # 1. 在蒙皮前，强行写入 UV（此时网格尚未被蒙皮包裹，API 写入绝对生效）
    _apply_uvs_to_mesh(mesh_long, faces, uv_layers, options.get("flip_v", True))

    # 2. 最后再绑定蒙皮（蒙皮只改变顶点位置，不会清空 UV）
    if not is_collision:
        can_bind = skinned or is_joint
        if can_bind:
            try:
                vertex_weights = _compute_vertex_weights(
                    m, node_index, positions, vdata, actual_joint_names, by_id)
                fallback_joint = (actual_joint_names[parent_idx]
                                  if parent_idx is not None else None)
                _apply_skinning(mesh_long, actual_joint_names, joint_long_names,
                                vertex_weights, fallback_joint=fallback_joint)
            except Exception as e:
                print("SnowRunnerImporter: skinning failed for %s: %r" % (mesh_long, e))

    return mesh_long


def _assign_faces_to_sg(mesh_name, face_list, sg):
    if not face_list or not sg:
        return
    if not cmds.objExists(sg):
        print("SnowRunnerImporter: shading group %r does not exist; "
              "skipping %d face(s) on %s" % (sg, len(face_list), mesh_name))
        return
    face_str = _faces_to_component_string(mesh_name, face_list)
    if not face_str:
        return
    try:
        cmds.sets(face_str, edit=True, forceElement=sg)
        return
    except Exception:
        pass
    for fi in face_list:
        try:
            cmds.sets("%s.f[%d]" % (mesh_name, fi),
                      edit=True, forceElement=sg)
        except Exception:
            pass


def _faces_to_component_string(mesh_name, face_indices):
    if not face_indices:
        return ""
    faces = sorted(set(face_indices))
    ranges = []
    start = prev = faces[0]
    for f in faces[1:]:
        if f == prev + 1:
            prev = f
        else:
            ranges.append((start, prev))
            start = prev = f
    ranges.append((start, prev))
    parts = []
    for s, e in ranges:
        if s == e:
            parts.append("%s.f[%d]" % (mesh_name, s))
        else:
            parts.append("%s.f[%d:%d]" % (mesh_name, s, e))
    return " ".join(parts)


def _compute_vertex_weights(m, node_index, positions, vdata,
                             joint_names, by_id):
    num_verts = len(positions)
    weights = [dict() for _ in range(num_verts)]
    skinned = m["linkOutCount"] > 0

    if skinned and vdata["links"] and vdata["weights"]:
        linked = m["linkedNodes"]

        def bone_for_out(oi):
            if 0 <= oi < len(linked) and linked[oi] in by_id:
                return joint_names[by_id[linked[oi]]]
            return None

        default_palette = list(range(len(linked)))
        pal_per_vert = [default_palette] * num_verts
        for s in m["submeshes"]:
            pal = s["indices"] if s["indices"] else default_palette
            for vi in range(s["vertexOffset"],
                            min(s["vertexOffset"] + s["vertexCount"], num_verts)):
                pal_per_vert[vi] = pal

        links = vdata["links"]
        weights_src = vdata["weights"]
        for vi in range(num_verts):
            pal = pal_per_vert[vi]
            for slot in range(4):
                w = weights_src[vi][slot]
                if w <= 0.0:
                    continue
                li = links[vi][slot]
                oi = pal[li] if li < len(pal) else li
                bone = bone_for_out(oi)
                if bone:
                    weights[vi][bone] = weights[vi].get(bone, 0.0) + w
    else:
        bone = joint_names[node_index]
        for vi in range(num_verts):
            weights[vi][bone] = 1.0

    return weights


# ===========================================================================
# High-level import
# ===========================================================================

def import_combinexmesh(filepath, options):
    # 默认不 resync：保持 2.4 原行为（Zetros 等 nid 重置的文件层级正确）
    # 若抛出 MeshFormatError，自动用 resync=True 重试一次
    # （Ural / BWL 等 cdt 尾部偏移的文件可以成功导入）
    try:
        parsed = parse_combinexmesh(filepath, enable_resync=False)
    except MeshFormatError as e:
        if options.get("enable_resync") is False:
            raise
        print("SnowRunnerImporter: default parse failed (%r); "
              "retrying with node resync enabled..." % e)
        parsed = parse_combinexmesh(filepath, enable_resync=True)
    nodes = parsed["nodes"]
    overrides = parse_xml_materials(parsed["xml"])

    base = os.path.splitext(os.path.basename(filepath))[0] or "mesh"

    # 【修复撤销崩溃】：关闭 Undo 记录。
    # 因为底层的 API (setUVs, setWeights) 操作无法被 Maya 的 Chunk 完美撤销，
    # 强行撤销会导致场景残留半残的节点和幽灵数据。
    cmds.undoInfo(stateWithoutFlush=False)
    try:
        worlds, by_id = _compute_world_matrices(nodes)
        joint_names = _unique_names(nodes)

        need_joint = _nodes_needing_joint(nodes, by_id)
        skipped = len(nodes) - len(need_joint)
        if skipped:
            print("SnowRunnerImporter: %d node(s) treated as pure mesh "
                  "carriers (no joint created)." % skipped)

        actual_joint_names, joint_long_names = _build_skeleton(
            nodes, worlds, joint_names, need_joint,
            scale=options.get("scale", 1.0))

        builder = options.get("material_builder")
        if builder is None:
            builder = MaterialBuilder(options.get("tex_dir", ""))
            options["material_builder"] = builder

        imported = 0
        for i, n in enumerate(nodes):
            m = n["mesh"]
            if not m:
                continue
            is_collision = _is_collision_mesh(m, m["vdata"])
            if is_collision and not options.get("import_collision", False):
                continue
            try:
                result = _build_mesh_for_node(
                    n, i, nodes, worlds, by_id, actual_joint_names,
                    joint_long_names, need_joint, builder, overrides, options)
                if result:
                    imported += 1
            except Exception:
                traceback.print_exc()
                print("SnowRunnerImporter: mesh %s failed"
                      % n.get("name", "?"))

        print("SnowRunnerImporter: %s -> %d mesh(es), %d joint(s), %d node(s)"
              % (base, imported, len(need_joint), len(nodes)))
        builder.report_missing_textures()
        return imported, len(nodes)
    finally:
        # 恢复 Undo 记录，并清空历史，让用户无法撤回到半残状态
        cmds.undoInfo(stateWithoutFlush=True)
        cmds.flushUndo()


# ===========================================================================
# UI
# ===========================================================================

_UI_WINDOW  = "snowrunnerImporterWin"
_XML_WINDOW = "snowrunnerXmlViewerWin"

# optionVar keys
_OPT_TEX_DIR       = "snowrunnerTexDir"               # last-used textures folder
_OPT_LAST_MESH     = "snowrunnerLastCombineXMesh"     # last imported CombineXMesh


def _load_tex_dir():
    try:
        if cmds.optionVar(exists=_OPT_TEX_DIR):
            return cmds.optionVar(q=_OPT_TEX_DIR) or ""
    except Exception:
        pass
    return ""


def _save_tex_dir(path):
    try:
        cmds.optionVar(sv=(_OPT_TEX_DIR, path or ""))
    except Exception:
        pass


def _load_last_mesh_path():
    try:
        if cmds.optionVar(exists=_OPT_LAST_MESH):
            return cmds.optionVar(q=_OPT_LAST_MESH) or ""
    except Exception:
        pass
    return ""


def _save_last_mesh_path(path):
    try:
        cmds.optionVar(sv=(_OPT_LAST_MESH, path or ""))
    except Exception:
        pass


def _on_tex_dir_changed(*args):
    try:
        v = cmds.textFieldButtonGrp("srTexDir", q=True, text=True) or ""
    except Exception:
        v = ""
    _save_tex_dir(v)


def _browse_tex_dir(*args):
    kwargs = dict(fileMode=3, dialogStyle=2,
                  caption="Select Textures folder")
    cur = ""
    try:
        cur = cmds.textFieldButtonGrp("srTexDir", q=True, text=True) or ""
    except Exception:
        cur = ""
    if not cur:
        cur = _load_tex_dir()
    if cur and os.path.isdir(cur):
        kwargs["startingDirectory"] = cur

    result = cmds.fileDialog2(**kwargs)
    if result:
        cmds.textFieldButtonGrp("srTexDir", edit=True, text=result[0])
        _save_tex_dir(result[0])


def _get_tex_dir_for_import():
    """优先读 UI 上的值；UI 未打开时回退到 optionVar 持久化值。"""
    tex_dir = ""
    if cmds.textFieldButtonGrp("srTexDir", exists=True):
        tex_dir = cmds.textFieldButtonGrp("srTexDir", q=True, text=True) or ""
    if not tex_dir:
        tex_dir = _load_tex_dir()
    return tex_dir


# ---------------------------------------------------------------------------
# XML viewer (CombineXMesh header only)
# ---------------------------------------------------------------------------

def _format_xml_for_display(xml, max_chars=4 * 1024 * 1024):
    """在标签之间插入换行，让紧凑的单行 XML 可读；超过阈值截断。"""
    if not xml:
        return "(empty)"
    pretty = xml.replace("><", ">\n<")
    if len(pretty) > max_chars:
        pretty = pretty[:max_chars] + "\n\n... (truncated at %d chars, " \
                                       "original %d chars)" % (max_chars, len(xml))
    return pretty


def _show_xml_window(title, xml_text, note=""):
    if cmds.window(_XML_WINDOW, exists=True):
        cmds.deleteUI(_XML_WINDOW)
    
    # 加大默认窗口尺寸
    cmds.window(_XML_WINDOW, title=title, width=1000, height=800, sizeable=True)
    
    form = cmds.formLayout()
    
    if note:
        note_text = cmds.text(label=note, align="left", font="smallObliqueLabelFont")
        sf = cmds.scrollField(editable=False, wordWrap=False,
                              text=_format_xml_for_display(xml_text))
        
        # 使用 formLayout 让 scrollField 自动填满剩余空间
        cmds.formLayout(form, edit=True,
                        attachForm=[
                            (note_text, 'top', 6),
                            (note_text, 'left', 6),
                            (note_text, 'right', 6),
                            (sf, 'left', 6),
                            (sf, 'right', 6),
                            (sf, 'bottom', 6)
                        ],
                        attachControl=[
                            (sf, 'top', 6, note_text)
                        ])
    else:
        sf = cmds.scrollField(editable=False, wordWrap=False,
                              text=_format_xml_for_display(xml_text))
        
        cmds.formLayout(form, edit=True,
                        attachForm=[
                            (sf, 'top', 6),
                            (sf, 'left', 6),
                            (sf, 'right', 6),
                            (sf, 'bottom', 6)
                        ])
        
    cmds.showWindow(_XML_WINDOW)


def _show_combinexmesh_xml_window(path, xml):
    note = ("XML header from: %s  (%d byte(s))"
            % (os.path.basename(path), len(xml)))
    _show_xml_window("SnowRunner XML - " + os.path.basename(path), xml, note)
    # 提示用户当前显示的是哪个文件（尤其当它是记住的那个时）
    try:
        cmds.inViewMessage(
            amg="SnowRunner: showing XML from <hl>%s</hl>"
                % os.path.basename(path),
            pos="botCenter", fade=True)
    except Exception:
        pass


def _prompt_for_combinexmesh_path(caption="Select a CombineXMesh file to inspect"):
    kwargs = dict(fileMode=1, dialogStyle=2,
                  caption=caption,
                  fileFilter="All files (*)")
    start = ""
    last = _load_last_mesh_path()
    if last and os.path.isfile(last):
        start = os.path.dirname(last)
    if not start:
        start = _load_tex_dir()
    if start and os.path.isdir(start):
        kwargs["startingDirectory"] = start
    files = cmds.fileDialog2(**kwargs)
    if not files:
        return None
    return files[0]


def _view_xml_from_combinexmesh(*args):
    """若已记住上次导入的 CombineXMesh 文件则直接显示它的 XML；
    否则（从未导入过 / 文件已丢失 / 解析失败）弹框让用户选。"""
    path = _load_last_mesh_path()
    if path and os.path.isfile(path):
        try:
            parsed = parse_combinexmesh(path)
        except Exception as e:
            cmds.warning("SnowRunner: failed to parse remembered file %s: %r. "
                         "Please pick another file."
                         % (os.path.basename(path), e))
            _save_last_mesh_path("")     # forget so next call prompts
            path = None
        else:
            _show_combinexmesh_xml_window(path, parsed.get("xml", ""))
            return
    elif path:
        # 记住的文件已不存在
        print("SnowRunnerImporter: remembered file no longer exists: %s" % path)
        _save_last_mesh_path("")

    # 弹框
    path = _prompt_for_combinexmesh_path()
    if not path:
        return
    _save_last_mesh_path(path)
    try:
        parsed = parse_combinexmesh(path)
    except Exception as e:
        cmds.warning("SnowRunner: failed to parse %s: %r"
                     % (os.path.basename(path), e))
        return
    _show_combinexmesh_xml_window(path, parsed.get("xml", ""))


# ---------------------------------------------------------------------------
# Material XML dialog
# ---------------------------------------------------------------------------

def _show_material_dialog():
    files = cmds.fileDialog2(fileMode=4, dialogStyle=2,
                             caption="Select SnowRunner material XML file(s)",
                             fileFilter="XML files (*.xml);;All files (*)")
    if not files:
        return
    tex_dir = _get_tex_dir_for_import()
    builder = MaterialBuilder(tex_dir)
    count = 0
    for path in files:
        try:
            with open(path, "r", encoding="cp1251", errors="replace") as fh:
                xml = fh.read()
        except OSError as e:
            cmds.warning("%s: %s" % (os.path.basename(path), e))
            continue
        for name, props in parse_xml_materials(xml).items():
            builder.get(name, props)
            count += 1
    builder.report_missing_textures()
    cmds.inViewMessage(amg="SnowRunner: built/updated <hl>%d</hl> "
                           "material(s)." % count,
                       pos="midCenter", fade=True)


# ---------------------------------------------------------------------------
# Import flow
# ---------------------------------------------------------------------------

def _do_import_files(*args):
    files = cmds.fileDialog2(fileMode=4, dialogStyle=2,
                             caption="Select CombineXMesh file(s)",
                             fileFilter="All files (*)")
    if not files:
        return

    # 记住用户选中的第一个文件：View XML 会优先用它。
    # 即使这次导入中途失败，用户可能仍想看这个文件的 XML。
    _save_last_mesh_path(files[0])

    _MATERIAL_CACHE.clear()

    tex_dir = _get_tex_dir_for_import()
    options = {
        "import_collision": cmds.checkBox("srImportCollision", q=True, v=True),
        "import_normals":   cmds.checkBox("srImportNormals", q=True, v=True),
        "flip_v":           cmds.checkBox("srFlipV", q=True, v=True),
        # 不传 enable_resync 时走自动重试（默认行为）
        # 若 UI 有 srEnableResync checkbox 且勾选，则强制从 resync 开始
        "enable_resync": (
            True if (cmds.checkBox("srEnableResync", exists=True)
                     and cmds.checkBox("srEnableResync", q=True, v=True))
            else None
        ),
        "scale":            1.0,
        "tex_dir":          tex_dir,
        "material_builder": MaterialBuilder(tex_dir),
    }
    total = 0
    failed = []
    for path in files:
        try:
            count, _ = import_combinexmesh(path, options)
            total += count
        except MeshFormatError as e:
            failed.append("%s: %s" % (os.path.basename(path), e))
        except Exception as e:
            failed.append("%s: %r" % (os.path.basename(path), e))
    if failed:
        cmds.warning("SnowRunner: failed to import: " + "; ".join(failed))
    if total:
        cmds.inViewMessage(amg="SnowRunner: imported <hl>%d</hl> mesh(es)."
                               % total, pos="midCenter", fade=True)


# ---------------------------------------------------------------------------
# Main UI
# ---------------------------------------------------------------------------

def show_ui():
    if cmds.window(_UI_WINDOW, exists=True):
        cmds.deleteUI(_UI_WINDOW)
    cmds.window(_UI_WINDOW, title="SnowRunner Model Importer",
                width=460, sizeable=True)
    cmds.columnLayout(adjustableColumn=True, rowSpacing=8,
                      columnAttach=("both", 10))
    cmds.separator(height=6, style="none")
    cmds.text(label="SnowRunner CombineXMesh Importer",
              font="boldLabelFont", align="left")
    cmds.text(label="Import .[meshes] files as skinned rigs + materials.",
              align="left", font="smallObliqueLabelFont")
    cmds.separator(height=6, style="in")
    cmds.textFieldButtonGrp(
        "srTexDir", label="Textures folder:",
        text=_load_tex_dir(),
        buttonLabel="Browse",
        buttonCommand=_browse_tex_dir,
        changeCommand=_on_tex_dir_changed,
        adjustableColumn=2, columnWidth3=(100, 280, 70))
    cmds.checkBox("srImportCollision",
                  label="Import collision meshes (bright orange Phong)",
                  value=False)
    cmds.checkBox("srImportNormals",
                  label="Import custom per-vertex normals", value=True)
    cmds.checkBox("srFlipV", label="Flip V (UV convention)", value=True)
    cmds.checkBox("srEnableResync",
                  label="[debug] Force resync from first node (fix 'Bad string length' errors; "
                        "may cause hierarchy issues on some files)",
                  value=False)
    cmds.separator(height=8, style="in")
    cmds.button(label="Import CombineXMesh File(s)...",
                height=32, command=_do_import_files)
    cmds.button(label="Import / Refresh Material XML...",
                height=28, command=lambda *a: _show_material_dialog())
    cmds.separator(height=6, style="in")
    cmds.button(label="View XML (CombineXMesh header)...",
                height=26, command=_view_xml_from_combinexmesh)
    cmds.separator(height=6, style="none")
    cmds.showWindow(_UI_WINDOW)


# ===========================================================================
# Maya plugin entry points
# ===========================================================================

_MENU_NAME = "snowrunnerMenu"


def _menu_cb_import(*args):
    try:
        show_ui()
    except Exception:
        traceback.print_exc()


def _menu_cb_materials(*args):
    try:
        _show_material_dialog()
    except Exception:
        traceback.print_exc()


def _menu_cb_view_combinexmesh_xml(*args):
    try:
        _view_xml_from_combinexmesh()
    except Exception:
        traceback.print_exc()


def _install_menu():
    if cmds.menu(_MENU_NAME, exists=True):
        cmds.deleteUI(_MENU_NAME)
    try:
        gmain = mel.eval("$temp1 = $gMainWindow")
    except Exception:
        gmain = "MayaWindow"
    cmds.menu(_MENU_NAME, label="SnowRunner", parent=gmain, tearOff=True)
    cmds.menuItem(label="Import CombineXMesh...", command=_menu_cb_import)
    cmds.menuItem(label="Import / Refresh Material XML...",
                  command=_menu_cb_materials)
    cmds.menuItem(divider=True)
    cmds.menuItem(label="View XML (CombineXMesh header)...",
                  command=_menu_cb_view_combinexmesh_xml)


def _remove_menu():
    if cmds.menu(_MENU_NAME, exists=True):
        try:
            cmds.deleteUI(_MENU_NAME)
        except Exception:
            pass


def initializePlugin(mobject):
    _install_menu()
    cmds.snowrunnerImport = show_ui
    cmds.snowrunnerImportMaterials = _show_material_dialog
    cmds.snowrunnerViewXmlFromMesh = _view_xml_from_combinexmesh
    print("[snowrunner_importer] Plugin loaded.")


def uninitializePlugin(mobject):
    _remove_menu()
    for name in ("snowrunnerImport", "snowrunnerImportMaterials",
                 "snowrunnerViewXmlFromMesh"):
        if hasattr(cmds, name):
            try:
                delattr(cmds, name)
            except AttributeError:
                pass
    print("[snowrunner_importer] Plugin unloaded.")


if __name__ == "__main__":
    show_ui()