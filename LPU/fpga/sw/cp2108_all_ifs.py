#!/usr/bin/env python3
"""Sniff all 4 CP2108 interfaces to find which one has the PL UART."""
import sys
import time
for p in ("/tmp/py-uart", "/usr/local/lib/python3/dist-packages"):
    if p not in sys.path:
        sys.path.insert(0, p)
try:
    import usb.core
    import usb.util
except ImportError:
    sys.stderr.write(
        "pyusb not found. Install with: "
        "pip3 install --target=/tmp/py-uart pyusb pyserial\n")
    sys.exit(1)

dev = usb.core.find(idVendor=0x10C4, idProduct=0xEA71)
print(f"CP2108 bus={dev.bus} addr={dev.address}")

# Configure all 4 interfaces
for ifc in range(4):
    if dev.is_kernel_driver_active(ifc):
        try:
            dev.detach_kernel_driver(ifc)
        except usb.core.USBError as e:
            print(f"IF{ifc}: detach failed: {e}")
            continue
    usb.util.claim_interface(dev, ifc)
    # Enable, set baud 115200, 8N1
    dev.ctrl_transfer(0x41, 0x00, 1, ifc, [])
    dev.ctrl_transfer(0x41, 0x12, 0x0F, ifc, [])  # purge
    dev.ctrl_transfer(0x41, 0x1E, 0, ifc,
                       (115200).to_bytes(4, "little"))
    dev.ctrl_transfer(0x41, 0x03, 0x0800, ifc, [])
    dev.ctrl_transfer(0x41, 0x07, 0x0303, ifc, [])
    print(f"IF{ifc} configured @115200/8N1")

ep_for = {0: 0x81, 1: 0x82, 2: 0x83, 3: 0x84}

print(f"\nSniffing all 4 IFs for 8 seconds...")
print("=" * 60)
totals = {0: 0, 1: 0, 2: 0, 3: 0}
samples = {0: b"", 1: b"", 2: b"", 3: b""}

start = time.time()
while time.time() - start < 8.0:
    for ifc in range(4):
        try:
            data = dev.read(ep_for[ifc], 64, timeout=50)
            if data:
                raw = bytes(data)
                totals[ifc] += len(raw)
                if len(samples[ifc]) < 200:
                    samples[ifc] += raw
        except usb.core.USBError as e:
            if e.errno not in (110, 60):  # timeout
                pass

print("\n=== Results ===")
for ifc in range(4):
    suffix = "  ★ ACTIVE!" if totals[ifc] > 0 else ""
    print(f"IF{ifc} (ttyUSB{ifc}): {totals[ifc]} bytes{suffix}")
    if totals[ifc] > 0:
        try:
            print(f"  Sample: {samples[ifc][:100].decode('utf-8', errors='replace')!r}")
        except Exception:
            print(f"  Sample (hex): {samples[ifc][:60].hex()}")

# Cleanup
for ifc in range(4):
    try:
        usb.util.release_interface(dev, ifc)
        dev.attach_kernel_driver(ifc)
    except Exception:
        pass
