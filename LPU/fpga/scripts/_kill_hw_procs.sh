#!/bin/bash
# Helper: kill stale hw_server / vivado / UART reader procs.
# Lives in its own script so the command line of a calling shell does NOT
# contain the pattern strings — otherwise pgrep -f would self-match.
P1=hw_server
P2=vivado
P3=cp2108_uart_reader.py
pkill -9 -x "$P1" 2>/dev/null || true
pkill    -x "$P2" 2>/dev/null || true
# UART reader runs as python3; match via cmdline contents inside /proc.
for pid in $(ls /proc/ 2>/dev/null | grep '^[0-9]*$'); do
    if [ -r "/proc/$pid/cmdline" ] && \
       tr '\0' ' ' < /proc/$pid/cmdline | grep -q -- "$P3"; then
        # Skip self and parent (in case grep above pulled a string with P3)
        if [ "$pid" != "$$" ] && [ "$pid" != "$PPID" ]; then
            kill -9 "$pid" 2>/dev/null || true
        fi
    fi
done
sleep 2
echo "cleanup ok"
