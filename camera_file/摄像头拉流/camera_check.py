# -*- coding: utf-8 -*-
"""
摄像头发现与端口检查工具

用法:
    python camera_check.py --discover
    python camera_check.py --scan 192.168.2.30 192.168.2.68
    python camera_check.py --scan 192.168.2.68 --ports 80,554,8000

原理:
    --discover  向海康 SADP 组播地址 239.255.255.250:37020 发送探测包，
                设备会回复型号、序列号、IP、端口、固件等信息。
    --scan      对指定 IP 做 TCP 端口连通性检查。
"""
import argparse
import socket
import sys
import time
import xml.etree.ElementTree as ET

SADP_GROUP = "239.255.255.250"
SADP_PORT = 37020
PROBE = (
    '<?xml version="1.0" encoding="utf-8"?>'
    "<Probe><Uuid>9e1c2b3a-4f5d-6e7f-8a9b-0c1d2e3f4a5b</Uuid>"
    "<Types>inquiry</Types></Probe>"
).encode("utf-8")

FIELDS = [
    ("DeviceDescription", "型号"),
    ("DeviceSN", "序列号"),
    ("IPv4Address", "IPv4 地址"),
    ("IPv4SubnetMask", "子网掩码"),
    ("IPv4Gateway", "网关"),
    ("CommandPort", "命令端口"),
    ("HttpPort", "HTTP 端口"),
    ("SoftwareVersion", "固件版本"),
    ("Activated", "已激活"),
    ("DHCP", "DHCP"),
    ("MAC", "MAC"),
    ("EZVIZCode", "EZVIZ"),
]


def local_ipv4_candidates():
    """列出本机可用于发送组播的 IPv4 地址（排除回环）。"""
    ips = []

    def add(ip):
        if ip and not ip.startswith("127.") and ip not in ips:
            ips.append(ip)

    # 1) 主机名解析出的地址
    try:
        for info in socket.getaddrinfo(
            socket.gethostname(), None, socket.AF_INET, socket.SOCK_DGRAM
        ):
            add(info[4][0])
    except OSError:
        pass

    # 2) 默认路由出口地址（connect 只查路由，不发包）
    try:
        probe = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        probe.connect(("8.8.8.8", 80))
        add(probe.getsockname()[0])
        probe.close()
    except OSError:
        pass

    return ips


def discover(timeout=4.0, rounds=3, iface=None):
    """发送 SADP 组播探测，返回发现的设备列表。

    Windows 上 224.0.0.0/4 可能同时有物理网卡和 Loopback 两条同优先级路由，
    默认会把组播从回环发出，导致设备收不到探测包，所以必须显式设置
    IP_MULTICAST_IF 指定发送网卡。
    """
    ifaces = [iface] if iface else local_ipv4_candidates()
    if not ifaces:
        ifaces = [None]  # 探测不到本机地址时退回系统默认行为

    sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM, socket.IPPROTO_UDP)
    sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
    sock.setsockopt(socket.IPPROTO_IP, socket.IP_MULTICAST_TTL, 2)
    try:
        sock.bind(("", SADP_PORT))
    except OSError:
        sock.bind(("", 0))  # 端口被占用时退回随机端口

    sock.settimeout(0.5)
    for ip in ifaces:
        if ip:
            try:
                sock.setsockopt(
                    socket.IPPROTO_IP, socket.IP_MULTICAST_IF, socket.inet_aton(ip)
                )
            except OSError as exc:
                print(f"网卡 {ip} 不可用，已跳过: {exc}")
                continue
            print(f"  使用网卡 {ip} 发送组播探测 ...")
        for _ in range(rounds):
            try:
                sock.sendto(PROBE, (SADP_GROUP, SADP_PORT))
            except OSError as exc:
                print("发送探测包失败:", exc)
                sock.close()
                return []
            time.sleep(0.1)
        time.sleep(0.1)

    devices = {}
    deadline = time.time() + timeout
    while time.time() < deadline:
        try:
            data, addr = sock.recvfrom(65535)
        except socket.timeout:
            continue
        try:
            root = ET.fromstring(data)
        except ET.ParseError:
            continue
        info = {}
        for tag, label in FIELDS:
            node = root.find(tag)
            if node is not None and node.text:
                info[label] = node.text.strip()
        ip = info.get("IPv4 地址", addr[0])
        devices[ip] = info
    sock.close()
    return [(ip, devices[ip]) for ip in sorted(devices)]


def print_devices(devices):
    if not devices:
        print("没有发现设备。")
        print("请检查：1) 电脑和摄像头是否同一网段；2) 摄像头是否通电并连上 WiFi；")
        print("        3) 路由器是否开启了 AP 隔离。")
        return
    for ip, info in devices:
        print(f"\n=== 发现设备 {ip} ===")
        for _, label in FIELDS:
            if label in info:
                print(f"  {label:<8}: {info[label]}")


def scan(ips, ports, timeout=1.0):
    for ip in ips:
        print(f"\n=== 扫描 {ip} ===")
        opened = []
        for port in ports:
            sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
            sock.settimeout(timeout)
            result = sock.connect_ex((ip, port))
            sock.close()
            if result == 0:
                opened.append(port)
                print(f"  {port:<5} 开放")
        if not opened:
            print("  没有开放端口（设备可能不在线或被防火墙拦截）")
        elif 554 not in opened:
            print("  提示：554 未开放，说明 RTSP 开关没开，需要到萤石 App 打开。")
        elif 8000 in opened:
            print("  提示：554 已开放，可以尝试 RTSP 拉流。")


def main():
    parser = argparse.ArgumentParser(description="摄像头发现与端口检查")
    parser.add_argument("--discover", action="store_true", help="SADP 组播发现设备")
    parser.add_argument(
        "--iface", metavar="本机IP", help="指定发送组播的本机网卡 IP（默认自动探测）"
    )
    parser.add_argument("--scan", nargs="+", metavar="IP", help="扫描指定 IP 的端口")
    parser.add_argument(
        "--ports",
        default="80,443,554,8554,8000,8001",
        help="要扫描的端口，逗号分隔（默认 80,443,554,8554,8000,8001）",
    )
    args = parser.parse_args()

    if args.scan:
        try:
            ports = [int(p.strip()) for p in args.ports.split(",") if p.strip()]
        except ValueError:
            print("端口格式错误，示例: --ports 80,554,8000")
            return 2
        scan(args.scan, ports)
        return 0

    # 默认执行发现
    print("正在通过 SADP 组播搜索设备 ...")
    print_devices(discover(iface=args.iface))
    return 0


if __name__ == "__main__":
    sys.exit(main())
