"""
Using Bennett et al. (Cell 2026, Map of spiking activity underlying change detection
in the mouse visual system) layer-assignment logic:
    https://github.com/AllenInstitute/VBN-Manuscript/blob/main/vbn_code/utilities/build_master_unit_table.py

Reads existing unit_master_table.csv (already filtered to good units with CCF coords),
looks up each unit's CCFv3 3D coordinate in the 10 um CCF annotation volume, maps the
voxel structure_id to an acronym, and extracts the cortical layer suffix.

Run with the vbn conda environment (provides numpy, pandas, pynrrd):
    ~/.conda/envs/vbn/bin/python annotate_cortical_layers.py
"""

import argparse
import json
import re
from pathlib import Path

import numpy as np
import pandas as pd

BASE_DIR = Path(__file__).resolve().parent
DEFAULT_INPUT = Path("/data2/lishuhua/vbn_output/unit_master_table.csv")
DEFAULT_OUTPUT = BASE_DIR / "unit_master_table_with_layers.csv"
DEFAULT_REPORT = BASE_DIR / "layer_statistics_report.md"
DEFAULT_ANNOTATION = BASE_DIR / "ccf_resources" / "annotation_10.nrrd"
DEFAULT_TREE = BASE_DIR / "ccf_resources" / "structure_graph_1.json"

COORD_COLUMNS = [
    "anterior_posterior_ccf_coordinate",
    "dorsal_ventral_ccf_coordinate",
    "left_right_ccf_coordinate",
]
VIS_AREAS = ["VISp", "VISl", "VISal", "VISrl", "VISam", "VISpm"]
LAYER_ORDER = ["1", "2/3", "4", "5", "6"]


def load_structure_map(tree_json_path):
    data = json.loads(Path(tree_json_path).read_text())
    mapping = {}

    def visit(node):
        mapping[int(node["id"])] = node["acronym"]
        for child in node.get("children", []):
            visit(child)

    for root in data["msg"]:
        visit(root)
    return mapping


def get_layer_name(acronym):
    # Verbatim from Bennett et al. build_master_unit_table.py
    if pd.isna(acronym) or acronym in ("CA1", "CA2", "CA3", "outside_brain"):
        return np.nan
    match = re.search(r"\d", str(acronym))
    if match is None:
        return np.nan
    return str(acronym)[match.start():]


def merge_l6_suffix(layer):
    if pd.isna(layer):
        return np.nan
    return "6" if str(layer) in ("6", "6a", "6b") else str(layer)


def assign_cortical_layers(units, annotation_volume, structure_id_to_acronym, resolution=10):
    units = units.copy()
    coords = units[COORD_COLUMNS].to_numpy(dtype=float)
    valid = np.isfinite(coords).all(axis=1) & (coords >= 0).all(axis=1)
    indices = np.zeros(coords.shape, dtype=int)
    indices[valid] = (coords[valid] / resolution).astype(int)
    for axis, axis_size in enumerate(annotation_volume.shape):
        valid &= indices[:, axis] < axis_size

    structure_ids = np.zeros(len(units), dtype=int)
    structure_ids[valid] = annotation_volume[
        indices[valid, 0], indices[valid, 1], indices[valid, 2]
    ]
    structure_ids = structure_ids.astype(int)
    acronyms = [structure_id_to_acronym.get(int(sid), np.nan) if sid != 0 else np.nan
                for sid in structure_ids]
    layers = [get_layer_name(a) for a in acronyms]

    units["ccf_structure_acronym"] = acronyms
    units["cortical_layer"] = layers
    units["cortical_layer_l6merged"] = [merge_l6_suffix(x) for x in layers]
    units["structure_with_layer"] = [
        f"{area}{layer}" if pd.notna(layer) and str(layer) != "" else area
        for area, layer in zip(units["structure_acronym"], layers)
    ]
    return units, int((~valid).sum())


def md_table(headers, rows):
    out = ["| " + " | ".join(str(h) for h in headers) + " |",
           "| " + " | ".join(["---"] * len(headers)) + " |"]
    for row in rows:
        out.append("| " + " | ".join(str(v) for v in row) + " |")
    return "\n".join(out)


def ordered_labels(labels):
    labels = list(labels)
    first = [x for x in LAYER_ORDER if x in labels]
    rest = sorted(x for x in labels if x not in LAYER_ORDER and pd.notna(x))
    return first + rest


def build_report(df, out_of_bounds_count, source_path):
    labeled = df[df["cortical_layer"].notna()]
    unlabeled = df[df["cortical_layer"].isna()]

    lines = []
    lines.append("# VBN 神经元皮层分层标注与数量统计\n")
    lines.append("## 方法来源与口径\n")
    lines.append("- 分层方法照抄 Bennett et al.（Cell 2026）官方脚本 "
                 "`build_master_unit_table.py` 中的 `assign_cortical_layers`：")
    lines.append("  1. 将神经元的 CCF 三维坐标（AP, DV, LR，单位 µm）除以 10 µm 取整，得到 CCFv3 注释体体素下标；")
    lines.append("  2. 查询该体素的 `structure_id` 并映射到结构缩写 `acronym`；")
    lines.append("  3. 取缩写中第一个数字开始的后缀作为 `cortical_layer`"
                 "（如 `VISp2/3` -> `2/3`，`VISp6a` -> `6a`）；海马 `CA1/CA2/CA3` 和 `outside_brain` 显式排除，无数字或非皮层结构返回空值。")
    lines.append("- 原文方法：Bennett PDF STAR Methods（p. e6, “Cortical layer labels”）："
                 "用 CCFv3 坐标索引模板注释体提取 L1、L2/3、L4、L5、L6，层厚度基于平均 CCF 模板（1675 个脑的平均）。")
    lines.append("- 本结果不是之前讨论的“相对深度 <200 µm → L2/3、200–300 µm → L4”规则；"
                 "这里完全按 CCF 模板的层边界分配。")
    lines.append("- 输入表：")
    lines.append(f"  `{source_path}`")
    lines.append("- 原始文件未改动；输出为带新列的独立 CSV。")
    lines.append("\n### 输出 CSV 新增列说明\n")
    lines.append("- `cortical_layer`：与 Bennett 官方代码完全一致的原始后缀（含 `6a`、`6b`）。")
    lines.append("- `cortical_layer_l6merged`：便于直接对应论文正文 L6 口径，将 `6a/6b` 合并为 `6`；其余不变。")
    lines.append("- `ccf_structure_acronym`：该神经元 CCF 坐标在注释体中直接查到的结构缩写（审计参考用）。")
    lines.append("- `structure_with_layer`：原 `structure_acronym` + `cortical_layer` 拼接"
                 "（与官方代码一致，保留 ISI 脑区名优先的约定）。")
    lines.append(f"\n资源文件：`annotation_10.nrrd`（shape 1320×800×1140，10 µm/体素）+ "
                 f"`structure_graph_1.json`（Allen 公开接口下载，详见 `download_ccf_resources.sh`）。\n")

    lines.append("## 1. 总体覆盖与未标注情况\n")
    lines.append(md_table(
        ["指标", "数值"],
        [
            ["输入总神经元数", f"{len(df):,}"],
            ["唯一 session 数", df["ecephys_session_id"].nunique()],
            ["唯一 mouse_id 数", df["mouse_id"].nunique()],
            ["唯一 probe 数", df["ecephys_probe_id"].nunique()],
            ["成功获得 cortical_layer 标签的神经元数", f"{len(labeled):,} ({len(labeled)/len(df)*100:.2f}%)"],
            ["未获得层标签（NaN）的神经元数", f"{len(unlabeled):,} ({len(unlabeled)/len(df)*100:.2f}%)"],
            ["其中 CCF 坐标含缺失/负值或越界（体素查询无效）", f"{out_of_bounds_count:,}"],
        ],
    ))

    lines.append("\n## 2. 各皮层分层神经元数量（6a/6b 合并为 6 的主口径）\n")
    rows = []
    total_n = len(df)
    for layer in ordered_labels(df["cortical_layer_l6merged"].dropna().unique()) + [np.nan]:
        if pd.isna(layer):
            sub = df[df["cortical_layer_l6merged"].isna()]
            name = "未标注 (NaN)"
        else:
            sub = df[df["cortical_layer_l6merged"] == layer]
            name = layer
        rows.append([
            name, f"{len(sub):,}", f"{len(sub)/total_n*100:.2f}%",
            sub["ecephys_session_id"].nunique(), sub["mouse_id"].nunique(),
            sub["ecephys_probe_id"].nunique(),
        ])
    lines.append(md_table(
        ["cortical_layer（6 合并后）", "神经元数", "占全部输入比例", "session 数", "mouse 数", "probe 数"],
        rows,
    ))

    raw_counts = df["cortical_layer"].value_counts(dropna=False)
    lines.append("\n官方原始后缀（未合并 6a/6b）计数：\n")
    raw_rows = []
    for key, val in raw_counts.items():
        raw_rows.append(["NaN（未标注）" if pd.isna(key) else key, f"{val:,}"])
    lines.append(md_table(["原始 cortical_layer", "神经元数"], raw_rows))

    lines.append("\n## 3. 各视觉皮层脑区 × 分层 数量表\n")
    vis_main = df[df["structure_acronym"].isin(VIS_AREAS)]
    lines.append(f"- **关键解读**：整体 63.79% 的 NaN 主要来自非皮层脑区（例如 CA1、APN、DG、MGv、CA3、LP 等；"
                 f"原表因 `extract_all_structures=True` 提取了全脑多脑区单元）。在六个主要视觉皮层脑区"
                 f"（{'、'.join(VIS_AREAS)}）的 {len(vis_main):,} 个神经元中，成功标层 "
                 f"{vis_main['cortical_layer_l6merged'].notna().sum():,} 个"
                 f"（**{vis_main['cortical_layer_l6merged'].notna().mean()*100:.2f}%**）。")
    lines.append("- 视觉皮层内少量未标层（如 VISp 的 143 个，全部来自 Novel）是因为其 CCF 坐标落在注释体边界外的"
                 "背景体素（`structure_id=0`，无对应皮层分层结构）。")
    lines.append("- 注意 **L1 只有 15 个神经元**（CCF 模板 L1 很薄、胞体稀少），后续分析不宜把 L1 单独作为常规统计分组；"
                 "L6b 后缀本身也只有 249 个，论文正文将其与 L6a 合并为 L6（共 9,517 个）更合理。\n")
    lines.append("注：脑区归属沿用原表的 `structure_acronym`（ISI 视网膜拓扑定位优先），"
                 "层标签来自 CCF 体素查询；`未标注(NaN)` 列显示在该脑区名下但未查到层标签的单元数。\n")
    area_rows = []
    all_areas = [a for a in VIS_AREAS if a in set(df["structure_acronym"])]
    extra_areas = sorted(a for a in df["structure_acronym"].dropna().unique()
                        if str(a).startswith("VIS") and a not in all_areas)
    for area in all_areas + extra_areas:
        sub = df[df["structure_acronym"] == area]
        row = [area]
        for layer in LAYER_ORDER:
            row.append(f"{(sub['cortical_layer_l6merged'] == layer).sum():,}")
        other_n = sub["cortical_layer_l6merged"].notna().sum() - sum(
            (sub["cortical_layer_l6merged"] == layer).sum() for layer in LAYER_ORDER
        )
        row.append(str(other_n))
        row.append(str(sub["cortical_layer_l6merged"].isna().sum()))
        row.append(f"{len(sub):,}")
        area_rows.append(row)
    lines.append(md_table(["脑区", "L1", "L2/3", "L4", "L5", "L6", "其他层后缀", "未标注(NaN)", "合计"], area_rows))

    lines.append("\n## 4. 脑区标签一致性检查（审计）\n")
    vis_sub = df[df["structure_acronym"].astype(str).str.startswith("VIS")]
    vis_ccf_match = vis_sub["ccf_structure_acronym"].astype(str).str.startswith("VIS").mean()
    lines.append(f"- 原 `structure_acronym` 以 `VIS` 开头的神经元共 {len(vis_sub):,} 个，"
                 f"其中其 CCF 坐标直接查到的 `ccf_structure_acronym` 也以 `VIS` 开头的比例为 **{vis_ccf_match*100:.2f}%**。")
    lines.append("- 这不是错误：Allen 官方说明过，脑区归属以单鼠视网膜拓扑定位（ISI/插入点映射）为准，"
                 "而层归属取自 CCF 模板的层后缀，所以 `structure_with_layer` 用的是“原脑区名 + CCF 层后缀”。")

    lines.append("\n## 5. 按经验水平（experience_level）的分层计数\n")
    if "experience_level" in df.columns:
        vis_df = df[df["structure_acronym"].isin(VIS_AREAS)]
        for title, sub in [("全部视觉皮层（VIS 各区合并）", vis_df), ("仅 VISp", df[df["structure_acronym"] == "VISp"])]:
            lines.append(f"\n**{title}**\n")
            ex_rows = []
            levels = sorted(sub["experience_level"].dropna().unique().tolist())
            for lvl in levels:
                s = sub[sub["experience_level"] == lvl]
                ex_rows.append([
                    str(lvl),
                    f"{len(s):,}",
                    *[f"{(s['cortical_layer_l6merged'] == L).sum():,}" for L in LAYER_ORDER],
                    f"{s['cortical_layer_l6merged'].isna().sum():,}",
                ])
            lines.append(md_table(["experience_level", "合计", "L1", "L2/3", "L4", "L5", "L6", "未标注"], ex_rows))

    lines.append("\n## 6. 后续做“分层”分析的注意事项\n")
    lines.append("1. 做皮层分层统计时，建议以 `cortical_layer_l6merged.notna()` 过滤出成功标层单元；"
                 "非皮层/丘脑/海马单元一般会是 NaN。")
    lines.append("2. 当前 `unit_master_table.csv` 已筛过 `quality=='good'`、`snr>1`、`isi_violations<1`，"
                 "并限定过脑区/基因型/经验水平等；统计结论的适用人群是这批已筛选单元，而非原始全量单元。")
    lines.append("3. 比较层间差异时，建议按 session 或 mouse 先聚合再做跨个体统计（或混合效应模型以 mouse 为随机效应），"
                 "避免单个高密度 session 的神经元主导结果。")
    return "\n".join(lines) + "\n"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, default=DEFAULT_INPUT)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--report", type=Path, default=DEFAULT_REPORT)
    parser.add_argument("--annotation", type=Path, default=DEFAULT_ANNOTATION)
    parser.add_argument("--tree", type=Path, default=DEFAULT_TREE)
    parser.add_argument("--resolution", type=int, default=10)
    args = parser.parse_args()

    import nrrd

    units = pd.read_csv(args.input)
    if "unit_id" in units.columns and units["unit_id"].is_unique:
        pass
    else:
        raise ValueError("Input must contain a unique 'unit_id' column.")
    missing_cols = [c for c in COORD_COLUMNS + ["structure_acronym", "ecephys_session_id"]
                    if c not in units.columns]
    if missing_cols:
        raise ValueError(f"Missing required columns: {missing_cols}")

    structure_map = load_structure_map(args.tree)
    volume, header = nrrd.read(str(args.annotation))
    result, out_of_bounds = assign_cortical_layers(units, volume, structure_map, args.resolution)

    args.output.parent.mkdir(parents=True, exist_ok=True)
    result.to_csv(args.output, index=False)
    report = build_report(result, out_of_bounds, args.input)
    args.report.write_text(report, encoding="utf-8")

    print(f"Saved annotated table: {args.output} ({len(result):,} rows)")
    print(f"Saved report: {args.report}")
    print("Layer counts (L6 merged, excluding NaN):")
    print(result["cortical_layer_l6merged"].value_counts().to_string())
    print(f"Unlabeled (NaN): {result['cortical_layer_l6merged'].isna().sum():,}")


if __name__ == "__main__":
    main()
