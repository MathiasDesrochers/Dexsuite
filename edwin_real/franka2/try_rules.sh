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
[ $bad = 0 ] || { grep -E "edwin|NAME|arm" "$T/a" | head; grep -E "edwin|MM_|WANTS|PRODUCT" "$T/b" | head -20; }
exit $bad
