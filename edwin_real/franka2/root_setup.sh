#!/bin/bash
# The one part of the robots' set-up on franka2 that needs the password. Read it, then:
#
#     sudo ~/edwin-coord/root_setup.sh            does it (a second time changes nothing)
#     sudo ~/edwin-coord/root_setup.sh --undo     takes it all away again (unplug the arms first)
#
# It writes three files and changes none:
#
#   /etc/udev/rules.d/71-edwin-robots.rules
#       - A Kinova arm's USB cable is a network plug. It gets a name of its own, "arm" and a number.
#       - The SO-101's USB boards (CH343, CH340) and a RealSense camera can be used without root, by the group plugdev.
#         The program for modems leaves these boards alone.
#         Each board also gets a fixed name: /dev/so101/<its serial number>.
#   /etc/udev/rules.d/86-edwin-not-braille.rules
#       - The program for braille displays leaves the CH340 boards alone (it takes each one for a display).
#   /etc/NetworkManager/system-connections/edwin-arms.nmconnection
#       - Plugs called "arm..." get the fixed address 192.168.1.11 (the one in Kinova's guide), and never the internet:
#         no DHCP, no default route, no DNS. An arm hands out addresses by itself; without this, the PC could send its
#         whole internet to the arm.
#
# It doesn't touch the Franka's cable (eno1), the Wi-Fi, Tailscale, "Client-Server", or anything already there.

set -eu
RULES=/etc/udev/rules.d/71-edwin-robots.rules
BRAILLE=/etc/udev/rules.d/86-edwin-not-braille.rules
NET=/etc/NetworkManager/system-connections/edwin-arms.nmconnection
say() { echo "  $*"; }

[ "$(id -u)" = 0 ] || { echo "This needs the password: sudo $0 $*"; exit 1; }
[ $# = 0 ] || [ "$*" = --undo ] || { echo "Only: sudo $0, or sudo $0 --undo"; exit 1; }

reread() {
    udevadm control --reload || say "udev didn't re-read its rules: it will at the next restart"
    nmcli connection reload || say "NetworkManager didn't re-read its profiles: it will at the next restart"
}

arms_in() { ls /sys/class/net | grep -E '^arm[0-9]+$' || true; }

if [ "${1:-}" = --undo ]; then
    if [ -n "$(arms_in)" ]; then
        echo "NOT undone: an arm is still plugged in, and without these settings it could take over the internet."
        echo "Unplug the arms' USB cables, then run this again."
        exit 1
    fi
    rm -fv "$RULES" "$BRAILLE" "$NET"
    reread
    echo "Undone. The PC is as it was before."
    exit 0
fi

put() {     # put <file> <mode>: writes what comes in, only if it's different
    local new
    new=$(mktemp)
    cat > "$new"
    if cmp -s "$new" "$1"; then say "already there: $1"; else
        install -o root -g root -m "$2" "$new" "$1"
        say "written: $1"
    fi
    rm -f "$new"
}

echo "Setting up the robots' USB:"

put "$RULES" 644 <<'RULES_END'
# Edwin's robot arms: 4 Kinova Gen3 lite and 4 SO-101 by USB. Added for Mathias, December 2026.
# Undo: sudo ~/edwin-coord/root_setup.sh --undo
ACTION=="remove", GOTO="edwin_end"

# --- A Kinova arm: a network plug run by rndis_host. An Android phone sharing its internet looks the same: known phone
#     makers are left out. The name must be set before 80-net-setup-link.rules sets another.
#     usb_id gives the plug's own driver and maker. ATTRS would also look at the hub it's plugged into.
SUBSYSTEM!="net", GOTO="edwin_not_net"
ACTION!="add", GOTO="edwin_end"
SUBSYSTEMS=="usb", IMPORT{builtin}="usb_id"
DRIVERS=="rndis_host", GOTO="edwin_plug"
ENV{ID_USB_DRIVER}=="cdc_ether|cdc_ncm|cdc_eem", ENV{ID_VENDOR_ID}=="0525|1d6b", GOTO="edwin_plug"
GOTO="edwin_end"
LABEL="edwin_plug"
ENV{ID_VENDOR_ID}=="04e8|0bb4|0fce|1004|12d1|18d1|22b8|22d9|2717|2a70", GOTO="edwin_end"
NAME="arm$attr{ifindex}"
GOTO="edwin_end"
LABEL="edwin_not_net"

# --- The SO-101's boards: CH343 (1a86:55d3), CH340 (1a86:7523).
SUBSYSTEM=="usb|tty", ATTRS{idVendor}=="1a86", ATTRS{idProduct}=="55d3|7523", ENV{ID_MM_DEVICE_IGNORE}="1", ENV{ID_MM_PORT_IGNORE}="1"
SUBSYSTEM=="tty", ATTRS{idVendor}=="1a86", ATTRS{idProduct}=="55d3|7523", GROUP="plugdev", MODE="0660"
SUBSYSTEM=="tty", ATTRS{idVendor}=="1a86", ATTRS{idProduct}=="55d3|7523", ATTRS{serial}=="?*", SYMLINK+="so101/$attr{serial}"

# --- Intel RealSense D400 cameras (D435i 8086:0b3a, D435 0b07, D405 0b5b, D415 0ad3).
SUBSYSTEM=="usb|video4linux|hidraw", ATTRS{idVendor}=="8086", ATTRS{idProduct}=="0b3a|0b07|0b5b|0ad3", GROUP="plugdev", MODE="0660"

LABEL="edwin_end"
RULES_END

put "$BRAILLE" 644 <<'BRAILLE_END'
# brltty (85-brltty.rules) takes every CH340 (1a86:7523) for a braille display. Here it's an SO-101's board.
# Undo: sudo ~/edwin-coord/root_setup.sh --undo
ACTION!="remove", SUBSYSTEM=="usb", ENV{DEVTYPE}=="usb_device", ENV{PRODUCT}=="1a86/7523/*", ENV{SYSTEMD_WANTS}=""
BRAILLE_END

put "$NET" 600 <<'NET_END'
# Edwin's Kinova arms by USB. Undo: sudo ~/edwin-coord/root_setup.sh --undo
[connection]
id=edwin-arms
uuid=5b7f0c1e-93d4-4c57-8a0e-ed1700a7a125
type=ethernet
autoconnect=true
autoconnect-priority=900
autoconnect-retries=0
multi-connect=3

[match]
interface-name=arm*;

[ipv4]
method=manual
address1=192.168.1.11/24
never-default=true
ignore-auto-dns=true
ignore-auto-routes=true
route-metric=20000
may-fail=false

[ipv6]
method=disabled
NET_END

reread
echo "Done. An arm that was already plugged in: take its USB cable out and put it back."
