#!/bin/bash
# root_setup.sh tried for real, without root and without touching the PC: in a private copy of the network, of /etc's
# two folders and of /run (a user namespace). A pretend arm there hands out an address and "the way to the internet",
# as Kinova's do.
#
#     bash try_root.sh            says OK or NO for each check
#
# Needs: unshare, dbus-daemon, NetworkManager, python3 (all on franka2).

HERE=$(cd "$(dirname "$0")" && pwd)
if [ "${1:-}" != inside ]; then exec unshare -Urnmpf --mount-proc bash "$HERE/try_root.sh" inside; fi
set -u
bad=0
ok() { if eval "$2"; then echo "OK  $1"; else echo "NO  $1"; bad=1; fi; }

T=$(mktemp -d); mount -t tmpfs none "$T"
cp -r /etc/udev/rules.d "$T/rules"; mkdir -p "$T/nm" "$T/sc" "$T/lib"
mount -t tmpfs none /run; mkdir -p /run/dbus /run/NetworkManager/conf.d /run/udev
: > /run/NetworkManager/conf.d/10-globally-managed-devices.conf          # as here: Ubuntu's way to say "manage every plug"
mount -t sysfs -o ro none /sys
cp /etc/NetworkManager/NetworkManager.conf "$T/nm/"; cp -r /etc/NetworkManager/conf.d "$T/nm/"
mkdir "$T/nm/system-connections"
mount --bind "$T/rules" /etc/udev/rules.d
mount --bind "$T/nm" /etc/NetworkManager
mount --bind "$T/lib" /var/lib/NetworkManager
# the PC's own profiles, as nmcli shows them: the Franka's has no cable of its own named, so a new plug could take it
profile() { printf '[connection]\nid=%s\nuuid=%s\ntype=ethernet\n%s\n[ipv4]\nmethod=manual\naddress1=%s\n' "$1" "$2" "$3" "$4" \
    > "/etc/NetworkManager/system-connections/$1.nmconnection"; chmod 600 "/etc/NetworkManager/system-connections/$1.nmconnection"; }
profile "Franka Connection" 6b31721f-b785-4228-afae-b808ac092216 "" 172.16.0.10/24
profile "Client-Server" 1a855c8b-1c69-374a-aea8-9ece10868ae1 $'interface-name=enx00e04c06012c\nautoconnect-priority=-999' 192.168.1.2/24
state() { find /etc/udev/rules.d /etc/NetworkManager -type f -exec stat -c '%n %a %u %g %Y' {} + -exec md5sum {} + | sort; }
state > "$T/before"

cat > "$T/bus.conf" <<X
<busconfig><type>system</type><listen>unix:path=/run/dbus/system_bus_socket</listen><auth>EXTERNAL</auth>
<policy context="default"><allow user="*"/><allow own="*"/><allow send_destination="*" eavesdrop="true"/>
<allow eavesdrop="true"/></policy></busconfig>
X
dbus-daemon --config-file="$T/bus.conf" --fork --nopidfile </dev/null >/dev/null 2>&1
ip link set lo up
nm() { NetworkManager --debug --log-level=INFO > "$T/nm.log" 2>&1 & NM=$!; for _ in $(seq 40); do nmcli -t g >/dev/null 2>&1 && break; sleep .25; done; }

arm() {     # arm <name>: a new cable with a pretend arm at its other end, at 192.168.1.10, handing out addresses
    unshare -n sleep 600 </dev/null >/dev/null 2>&1 & local p=$!; sleep .3
    ip link add "$1" type veth peer name eth0 netns "$p"
    nsenter -t "$p" -n bash -c "ip link set lo up; ip addr add 192.168.1.10/24 dev eth0; ip link set eth0 up
        ip route add 255.255.255.255 dev eth0; python3 -I $HERE/hands_out.py eth0 </dev/null >$T/$1.log 2>&1 &"
}
way() { ip route get 8.8.8.8 2>/dev/null | grep -o 'dev [^ ]*'; }

echo "== the network, as it is now"
unshare -n sleep 600 </dev/null >/dev/null 2>&1 & W=$!; sleep .3
ip link add wlan type veth peer name w0 netns $W; ip link add eno1 type veth peer name e0 netns $W
nsenter -t $W -n bash -c "ip addr add 10.122.0.1/16 dev w0; ip link set w0 up; ip link set e0 up"
nm
nmcli dev set wlan managed no >/dev/null; ip addr flush dev wlan; ip addr add 10.122.73.171/16 dev wlan; ip link set wlan up; ip route add default via 10.122.0.1 dev wlan metric 600
nmcli c up "Franka Connection" ifname eno1 >/dev/null
ok "the internet goes out by the Wi-Fi" '[ "$(way)" = "dev wlan" ]'
ok "eno1 has the Franka's address" 'ip -4 addr show eno1 | grep -q 172.16.0.10/24'

echo "== WITHOUT the root script: an arm is plugged in"
# NetworkManager makes this profile by itself for a new real plug, not for a virtual one: made here by hand
nmcli c add type ethernet con-name "Wired connection 1" ifname enxold1 autoconnect yes connection.autoconnect-priority -999 >/dev/null
arm enxold1; for _ in $(seq 24); do ip route | grep -q "default.*enxold1" && break; sleep .5; done
ok "(the trap is real: the PC takes the arm as a way to the internet)" 'ip route | grep -q "default via 192.168.1.10 dev enxold1"'
ip route show default | sed 's/^/      /'; echo "      right now it goes out by: $(way)"
nsenter -t $W -n ip link set w0 down; sleep 1; ip link set wlan down; sleep 1
echo "      if the Wi-Fi drops for a moment: $(way)"
nsenter -t $W -n ip link set w0 up; ip link set wlan up; ip addr add 10.122.73.171/16 dev wlan 2>/dev/null; ip route add default via 10.122.0.1 dev wlan metric 600
ip link del enxold1; sleep 1; nmcli c del "Wired connection 1" >/dev/null
ok "arm unplugged: the internet is back" '[ "$(way)" = "dev wlan" ]'

echo "== the root script"
bash "$HERE/root_setup.sh" > "$T/first" 2>&1; ok "it runs" "[ $? = 0 ]"; sed 's/^/      /' "$T/first"
state > "$T/after1"
bash "$HERE/root_setup.sh" > "$T/second" 2>&1; state > "$T/after2"
ok "run twice: nothing more is written" 'cmp -s "$T/after1" "$T/after2" && [ $(grep -c "already there" "$T/second") = 3 ]'
ok "what was there before is unchanged" '[ -z "$(comm -23 "$T/before" "$T/after1")" ]'
echo "    it wrote:"; comm -13 "$T/before" "$T/after1" | grep '^/' | cut -d' ' -f1,2 | sed 's/^/      /'

echo "== WITH it: four arms plugged in"
R0=$(ip route show default); E0=$(ip -4 addr show eno1 | grep inet)
for i in 11 12 13 14; do arm arm$i; done
for _ in $(seq 40); do [ "$(ip -4 -o addr | grep -c 192.168.1.11/24)" = 4 ] && break; sleep .5; done; sleep 4
ok "each of the four has 192.168.1.11" '[ "$(ip -4 -o addr | grep -c 192.168.1.11/24)" = 4 ]'
ok "no address handed out by an arm was taken" '! ip -4 addr | grep -qE "192.168.1.(5[0-9]|60)/" && [ ! -s "$T/arm11.log" ]'
ok "the internet still goes out by the Wi-Fi, the only default route" '[ "$(ip route show default)" = "$R0" ] && [ "$(way)" = "dev wlan" ]'
ok "eno1 hasn't changed" '[ "$(ip -4 addr show eno1 | grep inet)" = "$E0" ]'
for i in 11 12 13 14; do ok "arm$i answers through its own cable" "ping -c1 -W2 -I arm$i 192.168.1.10 >/dev/null"; done
echo "== somebody's Client-Server adapter, beside them"
ip link add enx00e04c06012c type veth peer name c0 netns $W; nsenter -t $W -n ip link set c0 up
ip link set enx00e04c06012c up; for _ in $(seq 20); do ip -4 addr show enx00e04c06012c | grep -q 192.168.1.2/24 && break; sleep .5; done
ok "it gets its own address, and its network goes first" 'ip -4 addr show enx00e04c06012c | grep -q 192.168.1.2/24 && ip route get 192.168.1.30 | grep -q enx00e04c06012c'
ok "the arms still answer" 'ping -c1 -W2 -I arm13 192.168.1.10 >/dev/null'

if [ -n "${KEEP:-}" ]; then "$KEEP"; fi

echo "== undo"
bash "$HERE/root_setup.sh" --undo > "$T/u1" 2>&1; ok "refused while an arm is plugged in" "[ $? = 1 ]"
for i in 11 12 13 14; do ip link del arm$i; done
bash "$HERE/root_setup.sh" --undo > "$T/u2" 2>&1
state > "$T/after3"; ok "undone: exactly as before" 'cmp -s "$T/before" "$T/after3"'
[ $bad = 0 ] || { echo "--- the pretend arm said:"; cat "$T/enxold1.log"; echo "--- NetworkManager said:"; grep enxold1 "$T/nm.log" | head -20; grep -vE "audit|dhcp4.*option" "$T/nm.log" | tail -40; }
kill $NM; exit $bad
