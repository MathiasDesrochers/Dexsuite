#!/bin/bash
# The udev rules of root_setup.sh, read by this PC's own udev without installing them and without root. No robot is
# plugged in, so the mouse, the keyboard and the Franka's plug stand for them: the rules are the same but for the names.
HERE=$(cd "$(dirname "$0")" && pwd)
if [ "${1:-}" != inside ]; then exec unshare -Urm bash "$HERE/try_rules.sh" inside; fi
bad=0
ok() { if eval "$2"; then echo "OK  $1"; else echo "NO  $1"; bad=1; fi; }
T=$(mktemp -d); mount -t tmpfs none "$T"; cp -r /etc/udev/rules.d "$T/rules"
part() { sed -n "/^put \"[$]$1\"/,/^$2/p" "$HERE/root_setup.sh" | sed '1d;$d'; }
part RULES RULES_END > "$T/rules/71-edwin-robots.rules"; part BRAILLE BRAILLE_END > "$T/rules/86-edwin-not-braille.rules"
mount --bind "$T/rules" /etc/udev/rules.d
look() { udevadm test --action=add "$1" 2>&1; }
D=$(basename "$(readlink -f /sys/class/net/eno1/device/driver)")
USB=$(for d in /sys/bus/usb/devices/*; do [ -f "$d/idVendor" ] && [ "$(cat "$d/bDeviceClass")" != 09 ] && echo "$d" && break; done)
V=$(cat "$USB/idVendor") P=$(cat "$USB/idProduct")
look /sys/class/net/eno1 > "$T/a"; look "$USB" > "$T/b"
ok "no mistake in the rules" '! grep -E "edwin.*(Invalid|Unknown|unknown|error|ignoring|missing)" "$T/a"'
ok "eno1 keeps its name" '! grep -qE "NAME .*arm" "$T/a"'
ok "$(cat "$USB/product" 2>/dev/null) is left alone" '! grep -q "ID_MM_DEVICE_IGNORE" "$T/b"'
sed -i "s/rndis_host/$D/" "$T/rules/71-edwin-robots.rules"
sed -i "s/1a86/$V/g;s/55d3|7523/$P/g" "$T/rules/71-edwin-robots.rules"
sed -i "s#1a86/7523#$(printf '%x/%x' 0x$V 0x$P)#;" "$T/rules/86-edwin-not-braille.rules"
cat > "$T/rules/85-as-brltty.rules" <<X
SUBSYSTEM=="usb", ENV{DEVTYPE}=="usb_device", TAG+="systemd", ENV{SYSTEMD_WANTS}+="brltty-udev.service"
X
look /sys/class/net/eno1 > "$T/a"; look "$USB" > "$T/b"
ok "a plug of an arm's kind is named arm<number>" "grep -qE \"NAME 'arm[0-9]+'\" $T/a"
ok "an SO-101's board: the modem program leaves it alone" 'grep -q "ID_MM_DEVICE_IGNORE=1" "$T/b"'
ok "an SO-101's board: the braille program isn't started" '! grep -q "SYSTEMD_WANTS=.*brltty" "$T/b"'

# An arm behind a hub. The webcam stands for the arm, and the socket it's in (1d6b) for a hub of another maker. Only a
# network plug can be renamed, so here the rules leave a mark instead.
CAM=$(readlink -f /sys/class/video4linux/video0)
if [ -e "$CAM/device" ]; then
    C=$(cat "$CAM/device/../idVendor") CD=$(basename "$(readlink -f "$CAM/device/driver")")
    behind() {     # behind <rndis_host's stand-in> <cdc_ether's> <the makers let in> <the phone makers>
        part RULES RULES_END | sed "s/SUBSYSTEM!=\"net\"/SUBSYSTEM!=\"video4linux\"/; s/NAME=\"arm.*\"/ENV{EDWIN_ARM}=\"yes\"/
            s/rndis_host/$1/; s/cdc_ether|/$2|/; s/0525|1d6b/$3/; s/04e8|/$4|/" > "$T/rules/71-edwin-robots.rules"
        look "$CAM" > "$T/c"; grep -q "EDWIN_ARM=yes" "$T/c"
    }
    ok "behind a hub, the usual driver: taken" 'behind "$CD" none 0525 04e8'
    ok "behind a hub, another driver: taken" 'behind none "$CD" "$C" 04e8'
    ok "behind a hub, another driver, a maker we don't know: left alone" '! behind none "$CD" 0525 04e8'
    ok "a hub made by a phone maker: the arm is still taken" 'behind "$CD" none 0525 1d6b && behind none "$CD" "$C" 1d6b'
    ok "a phone: left alone" '! behind "$CD" none 0525 "$C" && ! behind none "$CD" "$C" "$C"'
else echo "--  no webcam here: the hub's cases weren't tried"; fi
[ $bad = 0 ] || { grep -E "edwin|NAME|arm" "$T/a" | head; grep -E "edwin|MM_|WANTS|PRODUCT" "$T/b" | head -20; }
exit $bad
