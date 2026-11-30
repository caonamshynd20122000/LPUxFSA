#!/usr/bin/env python3
"""CP2108 IF2 UART reader via libusb (bypasses kernel /dev/ttyUSBx permissions).

ZCU102 PL UART (F13/E13) → CP2108 IF2 → bulk IN EP 0x83.
"""
import sys
import time

# Try common locations for pyusb (system or local install)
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

CP2108_VID = 0x10C4
CP2108_PID = 0xEA71
IFC_PL_UART = 2  # IF2 = ttyUSB2 = PL UART per ZCU102
EP_BULK_IN = 0x83  # IN endpoint for IF2

# CP210x control codes (per Silicon Labs AN571)
CP210X_IFC_ENABLE = 0x00       # wValue: 1=enable, 0=disable
CP210X_SET_BAUDRATE = 0x1E     # 4 bytes LE in data
CP210X_SET_LINE_CTL = 0x03     # wValue: bits 8-11=data, 4-7=parity, 0-3=stop
CP210X_PURGE = 0x12            # wValue: 0xF = purge all
CP210X_SET_MHS = 0x07          # modem handshake (RTS/DTR)

# wIndex = (port_number << 8) | 0 for control transfers


def main():
    dev = usb.core.find(idVendor=CP2108_VID, idProduct=CP2108_PID)
    if dev is None:
        print("[ERROR] CP2108 not found", file=sys.stderr)
        return 1

    print(f"[INFO] Found CP2108 bus={dev.bus} addr={dev.address}")

    # Detach kernel driver for IF2 so we can claim it via libusb
    if dev.is_kernel_driver_active(IFC_PL_UART):
        try:
            dev.detach_kernel_driver(IFC_PL_UART)
            print(f"[INFO] Detached cp210x kernel driver from IF{IFC_PL_UART}")
        except usb.core.USBError as e:
            print(f"[ERROR] detach_kernel_driver failed: {e}", file=sys.stderr)
            return 2

    # Claim the interface
    usb.util.claim_interface(dev, IFC_PL_UART)
    print(f"[INFO] Claimed IF{IFC_PL_UART}")

    # CP210x port index in control transfers: 0 for IF0..3 per AN571
    # wIndex = port_number (LSB) | 0x00 (MSB) for single-port chip,
    # but CP2108 uses wIndex = port_number (1-indexed?). Let's try wIndex=IF_NUM.
    # AN571: for CP2108, wIndex bits 15..8 = port_letter (0..3), bits 7..0 = ifc_num
    # Some impls use wIndex = (interface_number << 8) | 0
    # Linux cp210x driver uses: port_priv->bInterfaceNumber as the wIndex LSB
    # Simplest: just use IF number
    bm_request_type_send = 0x41  # Vendor, Host-to-Device, Interface
    bm_request_type_recv = 0xC1

    # wIndex for CP2108: per cp210x.c, wIndex = bInterfaceNumber
    w_index = IFC_PL_UART

    # 1. Enable interface
    print("[INFO] Enabling IF2 (IFC_ENABLE)")
    dev.ctrl_transfer(bm_request_type_send, CP210X_IFC_ENABLE, 1, w_index, [])

    # 2. Purge buffers
    dev.ctrl_transfer(bm_request_type_send, CP210X_PURGE, 0x0F, w_index, [])

    # 3. Set baud rate 115200 (4 bytes little-endian)
    print("[INFO] Setting baud rate 115200")
    baud_bytes = (115200).to_bytes(4, "little")
    dev.ctrl_transfer(bm_request_type_send, CP210X_SET_BAUDRATE, 0, w_index,
                      baud_bytes)

    # 4. 8N1 line config: data=8 (bits 8-11=0x08), parity=0, stop=0
    # wValue = (8 << 8) | (0 << 4) | 0 = 0x0800
    print("[INFO] Setting 8N1 line control")
    dev.ctrl_transfer(bm_request_type_send, CP210X_SET_LINE_CTL, 0x0800,
                      w_index, [])

    # 5. Enable RTS/DTR (some setups require this for the UART to be active)
    # wValue = 0x0303: SET both DTR and RTS to 1
    dev.ctrl_transfer(bm_request_type_send, CP210X_SET_MHS, 0x0303, w_index, [])

    print(f"[INFO] Reading UART from EP 0x{EP_BULK_IN:02X}. Logging to stdout."
          " Ctrl+C to stop.", file=sys.stderr)

    out_path = sys.argv[1] if len(sys.argv) > 1 else None
    out_file = open(out_path, "wb") if out_path else None

    bytes_read = 0
    start = time.time()
    try:
        while True:
            try:
                data = dev.read(EP_BULK_IN, 64, timeout=500)
                if data:
                    raw = bytes(data)
                    sys.stdout.write(raw.decode("utf-8", errors="replace"))
                    sys.stdout.flush()
                    if out_file:
                        out_file.write(raw)
                        out_file.flush()
                    bytes_read += len(raw)
            except usb.core.USBError as e:
                if "timed out" in str(e).lower() or e.errno == 110:
                    continue
                raise
    except KeyboardInterrupt:
        elapsed = time.time() - start
        print(f"\n[INFO] Read {bytes_read} bytes in {elapsed:.1f}s",
              file=sys.stderr)
    finally:
        if out_file:
            out_file.close()
        usb.util.release_interface(dev, IFC_PL_UART)
        try:
            dev.attach_kernel_driver(IFC_PL_UART)
        except Exception:
            pass


if __name__ == "__main__":
    sys.exit(main() or 0)
