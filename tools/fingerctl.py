#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
fingerctl — finger-control 工作流工具（远程编译 / 拉取产物 / 本地烧录 / 串口监视）

默认工程为 firmware/microros_esp32s3，可通过 --project 指定其他 PlatformIO 工程。
"""

from __future__ import annotations

import argparse
import hashlib
import os
import re
import shlex
import subprocess
import sys
import tempfile
import time
from pathlib import Path

# ---------------------------------------------------------------- 常量与路径

SCRIPT = Path(__file__).resolve()
ROOT = SCRIPT.parent.parent          # 工程根目录（tools/ 的上一级）
ARTIFACTS_ROOT = ROOT / "artifacts"
PROJECT_DEFAULT = Path("firmware/microros_esp32s3")
# 只在用户本机存在、绝不提交的私有网络覆盖头文件（位于工程的 include/ 下）。
NETWORK_CONFIG_REL = Path("include") / "network_config.local.h"

HOME = Path.home()
PIO_DEFAULT = HOME / ".platformio" / "penv" / "bin" / "pio"
ESPTOOL_DEFAULT = HOME / ".platformio" / "penv" / "bin" / "esptool"
PENV_PY_DEFAULT = HOME / ".platformio" / "penv" / "bin" / "python"
PENV_SITE_GLOB = HOME / ".platformio" / "penv" / "lib" / "python3.*" / "site-packages"

ENV_ESP32 = "esp32s3_n16r8"

REMOTE_HOST_DEFAULT = os.environ.get("FINGERCTL_HOST", "wyyyz@10.126.126.10")
REMOTE_DIR_DEFAULT = os.environ.get(
    "FINGERCTL_REMOTE_DIR", "/home/wyyyz/WS/stm32-platformio/finger-control"
)
# 显式 PIOCORE：共享父工程已下载的平台包，保证 boot_app0.bin 路径一致；
# 远程 pio 命令使用独立项目目录，并通过 PLATFORMIO_CORE_DIR 选择缓存。
REMOTE_CORE_DEFAULT = os.environ.get(
    "FINGERCTL_REMOTE_CORE", "/home/wyyyz/WS/stm32-platformio/.platformio"
)
REMOTE_PIO_DEFAULT = os.environ.get(
    "FINGERCTL_REMOTE_PIO", "/home/wyyyz/WS/stm32-platformio/.venv/bin/pio"
)

BAUD_DEFAULT = 115200
FLASH_SIZE = "16MB"
# 固定烧录布局（ESP32-S3, Arduino 框架, 16MB flash）
FLASH_LAYOUT = [
    ("0x0", "bootloader.bin"),
    ("0x8000", "partitions.bin"),
    ("0xe000", "boot_app0.bin"),
    ("0x10000", "firmware.bin"),
]
MANIFEST_NAME = ".finger_manifest.sha256"
STAMP_NAME = ".finger_build_ok"
FRAMEWORK_PKG = "framework-arduinoespressif32"
BOOT_APP0_REL = f"packages/{FRAMEWORK_PKG}/tools/partitions/boot_app0.bin"

SSH_OPTS = ["-o", "BatchMode=yes", "-o", "ConnectTimeout=8"]
RSYNC_EXCLUDES = [
    "--exclude=.git/",
    "--exclude=.pio/",
    "--exclude=.venv/",
    "--exclude=artifacts/",      # 本地产物目录，绝不回传
    "--exclude=simulation/",     # 2.6GB 的 Python/网格资产，固件构建不需要
    "--exclude=__pycache__/",
    "--exclude=*.pyc",
    "--exclude=.vscode/",
]
# 注意：刻意不使用 rsync --delete / --prune-empty-dirs 等任何删除性选项，
# 远程已有文件只会被同名覆盖，绝不会被清理。

# ---------------------------------------------------------------- 小工具


def die(msg: str, code: int = 1) -> "None":
    print(f"[fingerctl] 错误: {msg}", file=sys.stderr)
    sys.exit(code)


def q(s) -> str:
    return shlex.quote(str(s))


def show(cmd) -> None:
    print("+ " + " ".join(q(c) for c in cmd), flush=True)


def run_stream(cmd, **kw) -> int:
    """打印并执行命令，输出直通终端。返回退出码。"""
    show(cmd)
    return subprocess.call(cmd, **kw)


def run_capture(cmd, timeout=None) -> subprocess.CompletedProcess:
    show(cmd)
    return subprocess.run(
        cmd, capture_output=True, text=True, timeout=timeout, check=False
    )


def ssh_cmd(host: str, remote_script: str) -> list:
    return ["ssh", *SSH_OPTS, host, remote_script]


def ssh_run(host: str, remote_script: str) -> int:
    return run_stream(ssh_cmd(host, remote_script))


def ssh_out(host: str, remote_script: str, timeout=120) -> str:
    r = run_capture(ssh_cmd(host, remote_script), timeout=timeout)
    if r.returncode != 0:
        die(
            "远程命令失败:\n  " + remote_script
            + ("\nstdout: " + r.stdout.strip() if r.stdout.strip() else "")
            + ("\nstderr: " + r.stderr.strip() if r.stderr.strip() else "")
        )
    return r.stdout


def sha256_file(p: Path) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


# ---------------------------------------------------------------- 同步与远程构建


def resolve_remote_pio(args) -> str:
    if args.remote_pio:
        return args.remote_pio
    script = (
        f'if [ -x {q(REMOTE_PIO_DEFAULT)} ]; then echo {q(REMOTE_PIO_DEFAULT)}; '
        f'elif command -v pio >/dev/null 2>&1; then command -v pio; '
        f'else echo MISSING; fi'
    )
    out = ssh_out(args.host, script).strip().splitlines()[-1].strip()
    if out == "MISSING":
        die(
            "远程未找到 pio：既无 "
            + REMOTE_PIO_DEFAULT
            + "，也不在 PATH。请用 --remote-pio 指定（例如 .venv 安装好后重试）。"
        )
    return out


def sync_source(args) -> None:
    ssh_run(args.host, "mkdir -p " + q(args.remote_dir))
    cmd = ["rsync", "-a", *RSYNC_EXCLUDES,
           "--rsh=ssh " + " ".join(SSH_OPTS),
           str(args.project) + "/", f"{args.host}:{args.remote_dir}/"]
    if run_stream(cmd) != 0:
        die("rsync 源码同步失败（检查免密 ssh / rsync 是否可用）。")
    local_net = args.project / NETWORK_CONFIG_REL
    if local_net.is_file():
        remote_net = f"{args.remote_dir.rstrip('/')}/{NETWORK_CONFIG_REL.as_posix()}"
        if ssh_run(args.host, f"chmod 600 {q(remote_net)}") != 0:
            die(f"私有网络配置已同步但无法收紧远程权限: {remote_net}")
        print(
            "[fingerctl] 已私有同步 "
            + NETWORK_CONFIG_REL.as_posix()
            + "（内容不回显，远程权限 600）"
        )


def remote_build_dir(args) -> str:
    return f"{args.remote_dir.rstrip('/')}/.pio/build/{args.env}"


def write_marker_and_manifest(args, pio: str) -> None:
    """构建成功后：定位 boot_app0，写 sha256 manifest 与成功标记。任何失败都不写标记。"""
    bdir = remote_build_dir(args)
    app0 = f"{args.remote_core_dir.rstrip('/')}/{BOOT_APP0_REL}"

    images = {
        "bootloader.bin": f"{bdir}/bootloader.bin",
        "partitions.bin": f"{bdir}/partitions.bin",
        "firmware.bin": f"{bdir}/firmware.bin",
        "boot_app0.bin": app0,
    }
    # 1) 四个产物必须都存在
    check = " && ".join(f"test -f {q(p)}" for p in images.values())
    if ssh_run(args.host, check) != 0:
        die(
            "构建产物不完整（缺 bootloader/partitions/firmware/boot_app0 之一）。\n"
            f"boot_app0 期望路径: {app0}\n"
            "若 core_dir 不对，请用 --remote-core-dir 显式指定后重试。"
        )
    # 2) 远程计算 sha256，规范为 "hash  文件名" 两列
    lines = []
    for name, rpath in images.items():
        out = ssh_out(args.host, f"sha256sum {q(rpath)}").strip()
        m = re.match(r"^([0-9a-f]{64})\s+", out)
        if not m:
            die(f"无法解析远程 sha256sum 输出: {out!r}")
        lines.append(f"{m.group(1)}  {name}")
    manifest = "\n".join(lines) + "\n"
    # 3) 通过 stdin 写入远程 manifest，最后 touch 成功标记
    show(["ssh", *SSH_OPTS, args.host, "(远程写入 manifest + build_ok 标记)"])
    remote_script = (
        f"umask 022 && cat > {q(bdir + '/' + MANIFEST_NAME)} && "
        f"printf '%s\\n' {q(time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime()))}"
        f" {q(args.env)} > {q(bdir + '/' + STAMP_NAME)}"
    )
    r = subprocess.run(
        ssh_cmd(args.host, remote_script),
        input=manifest, text=True, capture_output=True,
    )
    if r.returncode != 0:
        die("远程写入 manifest 失败: " + r.stderr.strip())
    print(f"[fingerctl] 构建成功标记与 sha256 清单已写入远程 {bdir}")


def cmd_remote_build(args) -> None:
    if not args.no_sync:
        sync_source(args)
    pio = resolve_remote_pio(args)
    marker = remote_build_dir(args) + "/" + STAMP_NAME
    invalidate = f"from pathlib import Path; Path({marker!r}).unlink(missing_ok=True)"
    rc = ssh_run(
        args.host,
        f"cd {q(args.remote_dir)} && python3 -c {q(invalidate)} && "
        f"env PLATFORMIO_CORE_DIR={q(args.remote_core_dir)} {q(pio)} run "
        f"-d {q(args.remote_dir)} -e {q(args.env)}",
    )
    if rc != 0:
        die(
            f"远程构建失败（env={args.env}）。未写入成功标记，"
            "此时 fetch/flash 会拒绝旧产物，请修复后重新构建。"
        )
    write_marker_and_manifest(args, pio)
    print(f"[fingerctl] 远程构建完成: env={args.env}, 目录={remote_build_dir(args)}")
    print("[fingerctl] 下一步: python3 tools/fingerctl.py fetch")


# ---------------------------------------------------------------- fetch


def resolve_remote_boot_app0(args, pio: str) -> str:
    """优先显式 core_dir 下的规范包路径；否则从 pio 构建环境 envdump 中定位，不猜全盘。"""
    candidate = f"{args.remote_core_dir.rstrip('/')}/{BOOT_APP0_REL}"
    if ssh_run(args.host, f"test -f {q(candidate)}") == 0:
        return candidate
    print(f"[fingerctl] 规范路径不存在: {candidate}，改用 pio envdump 定位 …")
    # 远端只做空白分词 grep（模式不含引号/括号，避免 shell 转义问题），本地再做清洗
    script = (
        f"cd {q(args.remote_dir)} && env PLATFORMIO_CORE_DIR={q(args.remote_core_dir)} "
        f"{q(pio)} run -d {q(args.remote_dir)} -e {q(args.env)} -t envdump 2>/dev/null | "
        "grep -o '[^ ][^ ]*boot_app0[.]bin'"
    )
    out = ssh_out(args.host, script, timeout=600)
    found = None
    for token in out.split():
        cleaned = token.strip("'\"(),[]{}")
        if cleaned.endswith("boot_app0.bin") and "/" in cleaned:
            found = cleaned
            break
    if not found:
        die(
            "无法从 pio envdump 定位远程 boot_app0.bin。请确认远程平台包已安装，"
            "并用 --remote-core-dir 显式指定 CORE_DIR 后重试。"
        )
    return found


def cmd_fetch(args) -> None:
    bdir = remote_build_dir(args)
    stamp = f"{bdir}/{STAMP_NAME}"
    if ssh_run(args.host, f"test -f {q(stamp)}") != 0:
        die(
            f"远程没有构建成功标记 {STAMP_NAME}。请先执行:\n"
            "  python3 tools/fingerctl.py remote-build\n"
            "（拒绝下载可能来自失败构建的陈旧产物。）"
        )
    pio = resolve_remote_pio(args)
    app0 = resolve_remote_boot_app0(args, pio)

    outdir: Path = args.artifacts_dir
    outdir.mkdir(parents=True, exist_ok=True)
    rsh = "--rsh=ssh " + " ".join(SSH_OPTS)
    remote_bases = [
        f"{bdir}/bootloader.bin",
        f"{bdir}/partitions.bin",
        f"{bdir}/firmware.bin",
        f"{bdir}/{MANIFEST_NAME}",
        f"{bdir}/{STAMP_NAME}",
    ]
    for remote_path in remote_bases + [app0]:
        cmd = ["rsync", "-a", rsh, f"{args.host}:{q(remote_path)}", str(outdir) + "/"]
        if run_stream(cmd) != 0:
            die(f"rsync 下载失败: {remote_path}")
        # rsync 远端含通配/引号问题，逐个文件拉取并用 -a 保留 mtime 以便陈旧性检查

    # 校验: manifest 中每一项的 sha256 必须与本地文件一致
    manifest_path = outdir / MANIFEST_NAME
    if not manifest_path.is_file():
        die(f"本地缺少 {MANIFEST_NAME}，下载不完整。")
    expect = {}
    for line in manifest_path.read_text().splitlines():
        line = line.strip()
        if not line:
            continue
        h, name = line.split(None, 1)
        expect[name.strip()] = h
    missing = [n for _, n in FLASH_LAYOUT if n not in expect]
    if missing:
        die(f"manifest 缺少条目: {missing}")
    for _, name in FLASH_LAYOUT:
        p = outdir / name
        if not p.is_file() or p.stat().st_size == 0:
            die(f"产物缺失或为空: {p}")
        actual = sha256_file(p)
        if actual != expect[name]:
            die(
                f"sha256 不匹配: {name}\n  期望 {expect[name]}\n  实际 {actual}\n"
                "可能为半下载/损坏产物，已拒绝。请重新 fetch。"
            )
    # 陈旧性: 成功标记必须不早于任何镜像（失败重建会留下 比标记新的 镜像）
    stamp_m = (outdir / STAMP_NAME).stat().st_mtime
    for _, name in FLASH_LAYOUT:
        if (outdir / name).stat().st_mtime > stamp_m + 1:
            die(
                f"{name} 比成功标记更晚被改写，疑似失败构建残留，已拒绝。"
                "请重新 remote-build。"
            )
    ts = (outdir / STAMP_NAME).read_text().splitlines()[0]
    print("[fingerctl] 产物校验通过（sha256 + 时间戳）:")
    for _, name in FLASH_LAYOUT:
        p = outdir / name
        print(f"  {name:<15} {p.stat().st_size:>9} B  sha256={expect[name][:16]}…")
    print(f"  构建时间(UTC): {ts}")
    print("[fingerctl] 下一步: python3 tools/fingerctl.py flash --port <端口> --motor-power-off")


# ---------------------------------------------------------------- flash（本地烧录）


def newest_source_mtime(project: Path) -> float:
    newest = 0.0
    for rel in ("platformio.ini", "src", "include", "lib"):
        p = project / rel
        if not p.exists():
            continue
        if p.is_file():
            newest = max(newest, p.stat().st_mtime)
        else:
            for f in p.rglob("*"):
                if f.is_file():
                    newest = max(newest, f.stat().st_mtime)
    return newest


def esptool_style(tool: str) -> str:
    """探测 esptool 大版本: >=5 用 write-flash（kebab），否则 write_flash（snake）。"""
    try:
        r = run_capture([tool, "version"], timeout=30)
        blob = (r.stdout or "") + (r.stderr or "")
    except Exception as e:  # noqa: BLE001
        die(f"无法执行 esptool（{tool}）: {e}")
    m = (re.search(r"esptool(?:\.py)?\s+v?(\d+)\.\d", blob, re.IGNORECASE)
         or re.search(r"^v?(\d+)\.\d", blob, re.MULTILINE))
    if not m:
        die(
            f"无法识别 esptool 版本（输出: {blob.strip()[:120]!r}）。\n"
            "请用 --cmd-style kebab（esptool v5+）或 snake（v4）显式指定。"
        )
    return "kebab" if int(m.group(1)) >= 5 else "snake"


def cmd_flash(args) -> None:
    outdir: Path = args.artifacts_dir
    if not args.port:
        die("必须显式指定 --port（例如 /dev/serial/by-id/usb-… 或 /dev/ttyACM0）。")
    if not args.motor_power_off:
        die(
            "安全要求：烧录前必须确认电机电源（VM 5V）已断开、仅 USB 供电。\n"
            "确认后请加 --motor-power-off 重试。固件上电为 DISARMED，不会自动动作。"
        )
    manifest_path = outdir / MANIFEST_NAME
    stamp_path = outdir / STAMP_NAME
    if not manifest_path.is_file() or not stamp_path.is_file():
        die(
            f"{outdir} 缺少 manifest/成功标记。请先 fetch（禁止烧录来源不明的产物）。"
        )
    expect = {}
    for line in manifest_path.read_text().splitlines():
        if line.strip():
            h, name = line.split(None, 1)
            expect[name.strip()] = h
    for _, name in FLASH_LAYOUT:
        p = outdir / name
        if not p.is_file() or p.stat().st_size == 0:
            die(f"产物缺失或为空: {p}，请先 fetch。")
        if sha256_file(p) != expect.get(name):
            die(f"sha256 校验失败: {p}，请先 fetch。")
    stamp_m = stamp_path.stat().st_mtime
    src_m = newest_source_mtime(args.project)
    if src_m > stamp_m + 1 and not args.allow_stale:
        die(
            "源码比已下载产物新（源码可能在产物之后又被修改），疑似陈旧产物。\n"
            "请重新 remote-build + fetch；若确要烧录旧产物，加 --allow-stale。"
        )
    tool = str(args.esptool)
    style = args.cmd_style or esptool_style(tool)
    write_cmd = "write-flash" if style == "kebab" else "write_flash"
    size_option = "--flash-size" if style == "kebab" else "--flash_size"
    cmd = [tool, "--chip", "esp32s3", "--port", args.port, "--baud", str(args.baud),
           write_cmd, size_option, FLASH_SIZE]
    for off, name in FLASH_LAYOUT:
        cmd += [off, str(outdir / name)]
    print("[fingerctl] 即将烧录（偏移-文件）:")
    for off, name in FLASH_LAYOUT:
        print(f"  {off:<8} {name}")
    rc = run_stream(cmd)
    if rc != 0:
        die(f"esptool 烧录失败（退出码 {rc}）。")
    print("[fingerctl] 烧录完成。固件上电为 DISARMED，不会自动动作、无自检动作。")
    print("[fingerctl] 可用 monitor 查看启动日志；连接状态与话题由 ROS 侧确认。")


# ---------------------------------------------------------------- 串口（monitor）


def ensure_pyserial():
    try:
        import serial  # noqa: F401
        return serial
    except ImportError:
        pass
    import glob as _glob
    for sp in sorted(_glob.glob(str(PENV_SITE_GLOB))):
        if sp not in sys.path:
            sys.path.append(sp)
    try:
        import serial  # noqa: F401
        return serial
    except ImportError:
        pass
    if PENV_PY_DEFAULT.is_file() and not os.environ.get("_FINGERCTL_REEXEC"):
        env = dict(os.environ, _FINGERCTL_REEXEC="1")
        os.execv(str(PENV_PY_DEFAULT), [str(PENV_PY_DEFAULT), str(SCRIPT), *sys.argv[1:]])
    die("pyserial 不可用且未找到 ~/.platformio/penv/bin/python。请检查本地 PlatformIO 安装。")


def open_serial_quietly(serial, port: str, baud: int):
    """不触发 DTR/RTS 自动复位：先建未打开对象、设定电平，再 open。独占占用端口。"""
    ser = serial.Serial()
    ser.port, ser.baudrate = port, baud
    ser.timeout, ser.write_timeout = 0.1, 2
    ser.dtr, ser.rts = False, False        # 关键: 打开前固定为无效电平
    ser.exclusive = True                   # POSIX: 独占，避免与 monitor 抢端口
    ser.open()
    ser.dtr, ser.rts = False, False
    return ser


def cmd_monitor(args) -> None:
    if args.engine == "pio":
        pio = Path(args.pio).expanduser()
        if not pio.is_file():
            die(f"未找到本地 pio: {pio}（可用 --pio 覆盖）")
        # A project-aware monitor loads the ESP32 platform even without a
        # build. Use an empty config context so local compiler packages are
        # neither required nor downloaded.
        with tempfile.TemporaryDirectory(prefix="finger-monitor-") as context:
            cmd = [str(pio), "device", "monitor", "-d", context,
                   "--port", args.port, "--baud", str(args.baud),
                   "--rts", "0", "--dtr", "0"]
            rc = run_stream(cmd, cwd=context)
        sys.exit(rc)
    # pyserial 引擎：最小双向透传（Ctrl-C 退出）
    serial = ensure_pyserial()
    ser = open_serial_quietly(serial, args.port, args.baud)
    print(f"[fingerctl] monitor({args.port} @ {args.baud})，Ctrl-C 退出；DTR/RTS 未动。")

    import threading

    stop = threading.Event()

    def reader():
        while not stop.is_set():
            data = ser.read(256)
            if data:
                sys.stdout.write(data.decode("utf-8", errors="replace"))
                sys.stdout.flush()

    t = threading.Thread(target=reader, daemon=True)
    t.start()
    try:
        while True:
            line = sys.stdin.buffer.readline()
            if not line:
                break
            ser.write(line)
    except KeyboardInterrupt:
        pass
    finally:
        stop.set()
        ser.dtr, ser.rts = False, False
        ser.close()
        print("\n[fingerctl] monitor 已退出，串口已关闭")


# ---------------------------------------------------------------- info


def cmd_info(_args) -> None:
    def chk(p: Path) -> str:
        return "OK " if p.exists() else "缺失"

    project = ROOT / PROJECT_DEFAULT
    default_artifacts = ARTIFACTS_ROOT / PROJECT_DEFAULT.name
    default_remote = REMOTE_DIR_DEFAULT.rstrip("/") + "/" + PROJECT_DEFAULT.as_posix()
    rows = [
        ("工程根 ROOT", str(ROOT), "OK "),
        ("默认 PlatformIO 工程", str(project), chk(project)),
        ("本地产物目录(默认)", str(default_artifacts), chk(default_artifacts)),
        ("私有网络配置(可选)", str(project / NETWORK_CONFIG_REL),
         chk(project / NETWORK_CONFIG_REL)),
        ("本机 pio", str(PIO_DEFAULT), chk(PIO_DEFAULT)),
        ("本机 esptool", str(ESPTOOL_DEFAULT), chk(ESPTOOL_DEFAULT)),
        ("penv python(含pyserial)", str(PENV_PY_DEFAULT), chk(PENV_PY_DEFAULT)),
        ("远程 host", REMOTE_HOST_DEFAULT, "-"),
        ("远程工程目录(默认)", default_remote, "-"),
        ("远程 PIOCORE(显式)", REMOTE_CORE_DEFAULT, "-"),
        ("远程 pio 默认", REMOTE_PIO_DEFAULT, "-"),
        ("构建环境", ENV_ESP32, "-"),
        ("烧录布局", " ".join(f"{o}:{n}" for o, n in FLASH_LAYOUT) + f", flash {FLASH_SIZE}", "-"),
    ]
    w = max(len(r[0]) for r in rows)
    for k, v, s in rows:
        print(f"  {k:<{w}}  {s}  {v}")
    print(
        "\n以上为默认/环境变量解析结果，均可在各子命令用参数覆盖；"
        "本工具不运行构建/串口，除非显式调用对应子命令。"
    )


# ---------------------------------------------------------------- argparse


def add_project_opt(sp):
    sp.add_argument("--project", type=Path, default=PROJECT_DEFAULT,
                    help="相对仓库根目录的 PlatformIO 工程"
                         f"（默认 {PROJECT_DEFAULT.as_posix()}）")


def add_remote_opts(sp):
    add_project_opt(sp)
    sp.add_argument("--host", default=REMOTE_HOST_DEFAULT,
                    help=f"远程 ssh 目标（默认 {REMOTE_HOST_DEFAULT}，env FINGERCTL_HOST）")
    sp.add_argument("--remote-dir",
                    help="远程工程目录（默认远程仓库目录 + --project）")
    sp.add_argument("--remote-core-dir", default=REMOTE_CORE_DEFAULT,
                    help="显式远程 PIOCORE（默认共享父工程 .platformio）")
    sp.add_argument("--remote-pio", default=None,
                    help="远程 pio 可执行文件路径（默认自动探测 stm32 .venv → PATH）")


def add_sync_opt(sp):
    sp.add_argument("--no-sync", action="store_true", help="跳过 rsync 源码同步，直接用远程现有源码")


def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(
        prog="fingerctl",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        description="finger-control: 远程编译、拉取产物、本地烧录、串口监视。\n"
                    "默认工程 firmware/microros_esp32s3；本工具不发送运动指令，"
                    "烧录必须 --motor-power-off。",
    )
    sub = ap.add_subparsers(dest="cmd", required=True)

    p = sub.add_parser(
        "remote-build",
        help="rsync 同步源码到远程并构建固件（默认 firmware/microros_esp32s3）",
    )
    add_remote_opts(p)
    add_sync_opt(p)
    p.add_argument("--env", default=ENV_ESP32, help=f"构建环境（默认 {ENV_ESP32}）")
    p.set_defaults(fn=cmd_remote_build)

    p = sub.add_parser("fetch", help="下载 4 个镜像+清单，校验 sha256/时间戳（拒绝失败构建产物）")
    add_remote_opts(p)
    p.add_argument("--env", default=ENV_ESP32, help=f"固件环境（默认 {ENV_ESP32}）")
    p.add_argument("--artifacts-dir", type=Path, default=None,
                   help="本地产物目录（默认 artifacts/<工程名>）")
    p.set_defaults(fn=cmd_fetch)

    p = sub.add_parser("flash", help="本机 esptool 烧录（必须 --port 与 --motor-power-off）")
    add_project_opt(p)
    p.add_argument("--port", required=True, help="串口设备，如 /dev/serial/by-id/… 或 /dev/ttyACM0")
    p.add_argument("--motor-power-off", action="store_true",
                   help="确认电机电源 VM 5V 已断开、仅 USB 供电（必选，安全开关）")
    p.add_argument("--baud", type=int, default=921600, help="烧录波特率（默认 921600）")
    p.add_argument("--esptool", default=str(ESPTOOL_DEFAULT),
                   help=f"esptool 路径（默认 {ESPTOOL_DEFAULT}，env FINGERCTL_ESPTOOL）")
    p.add_argument("--cmd-style", choices=("kebab", "snake"), default=None,
                   help="esptool 子命令风格：v5+=kebab(write-flash)，v4=snake(write_flash)；默认自动探测")
    p.add_argument("--artifacts-dir", type=Path, default=None,
                   help="本地产物目录（默认 artifacts/<工程名>）")
    p.add_argument("--allow-stale", action="store_true",
                   help="允许烧录早于源码最后修改的产物（默认拒绝）")
    p.set_defaults(fn=cmd_flash)

    p = sub.add_parser("monitor", help="串口监视（默认 pio device monitor，打开不复位）")
    p.add_argument("--port", required=True, help="串口设备（必须显式指定）")
    p.add_argument("--baud", type=int, default=BAUD_DEFAULT)
    p.add_argument("--engine", choices=("pio", "pyserial"), default="pio")
    p.add_argument("--pio", default=str(PIO_DEFAULT), help="本机 pio 路径")
    p.set_defaults(fn=cmd_monitor)

    p = sub.add_parser("info", help="打印解析后的路径/主机/布局配置")
    p.set_defaults(fn=cmd_info)

    return ap


def main() -> None:
    # 环境变量覆盖 esptool 默认路径
    esptool_env = os.environ.get("FINGERCTL_ESPTOOL")
    ap = build_parser()
    args = ap.parse_args()
    if hasattr(args, "project"):
        args.project = (ROOT / args.project).resolve()
        try:
            relative = args.project.relative_to(ROOT)
        except ValueError:
            ap.error("--project 必须在仓库内")
        if not (args.project / "platformio.ini").is_file():
            ap.error(f"不是 PlatformIO 工程: {args.project}")
        if hasattr(args, "remote_dir") and args.remote_dir is None:
            args.remote_dir = REMOTE_DIR_DEFAULT if relative == Path(".") else (
                REMOTE_DIR_DEFAULT.rstrip("/") + "/" + relative.as_posix())
        if hasattr(args, "artifacts_dir"):
            if args.artifacts_dir is None:
                args.artifacts_dir = ARTIFACTS_ROOT / args.project.name
            elif not args.artifacts_dir.is_absolute():
                args.artifacts_dir = (ROOT / args.artifacts_dir).resolve()
            try:
                args.artifacts_dir.relative_to(args.project)
            except ValueError:
                pass
            else:
                ap.error("--artifacts-dir 不能位于 PlatformIO 工程内（产物只放仓库 artifacts/，不入库）")
    if esptool_env and getattr(args, "esptool", None) == str(ESPTOOL_DEFAULT):
        args.esptool = esptool_env
    args.fn(args)


if __name__ == "__main__":
    main()
