"""smoke_test.py —— VBN 提取流水线冒烟测试（验收标准 B）

只做三件轻量的事，不跑真正的提取：
  1. import vbn_extraction（触发 PART 0 路径校验 + 输出目录创建）
  2. 连接 LocalVBNCache，读取三张元数据 csv 的规模
  3. 确认目标 session 的元信息行存在、其 nwb 文件在磁盘上存在

成功标准：全部打印 PASS，脚本退出码 0。
副作用：仅创建空的 /data2/lishuhua/vbn_output/session_cache/ 目录。
"""

from pathlib import Path

import vbn_extraction as vbn

TARGET_SESSION = 1044385384


def main():
    ok = True

    def check(label, cond, extra=""):
        nonlocal ok
        status = "PASS" if cond else "FAIL"
        if not cond:
            ok = False
        print(f"[{status}] {label} {extra}")

    # ---- 1. PART 0 路径与输出目录 ----
    print(f"CACHE_DIR     = {vbn.CACHE_DIR}")
    print(f"METADATA_DIR  = {vbn.METADATA_DIR}")
    print(f"SESSIONS_DIR  = {vbn.RAW_SESSIONS_DIR}")
    print(f"OUTPUT_DIR    = {vbn.OUTPUT_DIR}")
    write_ok = False
    if vbn.OUTPUT_DIR.is_dir():
        try:
            probe = Path(vbn.OUTPUT_DIR, ".smoke_write_test")
            probe.touch()
            probe.unlink()
            write_ok = True
        except OSError:
            write_ok = False
    check("输出目录已创建且可写", write_ok)
    print(f"手动模式 session 列表 = {vbn.CONFIG['manual_session_ids']}")

    # ---- 2. 连接 cache，读元数据表 ----
    cache = vbn.get_cache()
    sess_tbl = cache.get_ecephys_session_table()
    chan_tbl = cache.get_channel_table()
    unit_tbl = cache.get_unit_table()
    check("ecephys_sessions 表非空", len(sess_tbl) > 0, f"({len(sess_tbl)} 行)")
    check("channels 表非空", len(chan_tbl) > 0, f"({len(chan_tbl)} 行)")
    check("units 表非空", len(unit_tbl) > 0, f"({len(unit_tbl)} 行)")

    # ---- 3. 目标 session 元信息 + nwb 存在性 ----
    check(f"session {TARGET_SESSION} 在元数据表中",
          TARGET_SESSION in sess_tbl.index)
    if TARGET_SESSION in sess_tbl.index:
        row = sess_tbl.loc[TARGET_SESSION]
        print(f"       genotype={row['genotype']}, "
              f"experience_level={row['experience_level']}, "
              f"unit_count={row['unit_count']}")

    nwb_path = (vbn.RAW_SESSIONS_DIR / str(TARGET_SESSION)
                / f"ecephys_session_{TARGET_SESSION}.nwb")
    check("nwb 文件存在", nwb_path.is_file(), f"({nwb_path})")
    if nwb_path.is_file():
        gb = nwb_path.stat().st_size / 1024**3
        print(f"       大小 {gb:.2f} GB")
    check("代码自带 _has_local_nwb() 判定为 True",
          vbn._has_local_nwb(TARGET_SESSION))

    print()
    print("冒烟测试全部通过 ✓" if ok else "存在失败项 ✗")
    raise SystemExit(0 if ok else 1)


if __name__ == "__main__":
    main()
