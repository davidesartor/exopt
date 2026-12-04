#!/usr/bin/env bash
# One-time Pi setup of the networks the dashboard's connections reach it on (add each in the dashboard). Reboot after.
#   wifi      hostname exopi on the lab wifi, joined first when in range
#   hotspot   its own wifi "exo-pi" (Pi at 10.42.0.1), up on boot when the lab wifi is not in range
#   ethernet  a cable straight from a laptop (Pi at 10.43.0.1), the laptop gets an address from the Pi
# Usage: pi-setup.sh <hotspot password, 8+ chars>
set -euo pipefail
password=${1:?usage: pi-setup.sh <hotspot password>}

sudo raspi-config nonint do_hostname exopi

# below the lab wifi's default priority 0, so it is the fallback
sudo nmcli con delete exo-hotspot 2>/dev/null || true
sudo nmcli con add type wifi ifname wlan0 con-name exo-hotspot ssid exo-pi \
  802-11-wireless.mode ap 802-11-wireless.band bg 802-11-wireless.channel 6 \
  wifi-sec.key-mgmt wpa-psk wifi-sec.proto rsn wifi-sec.pairwise ccmp wifi-sec.group ccmp wifi-sec.psk "$password" \
  ipv4.method shared ipv4.addresses 10.42.0.1/24 ipv6.method disabled \
  connection.autoconnect yes connection.autoconnect-priority -10

# the Pi hands the laptop an address on the cable, but no route or DNS: the laptop keeps its wifi for the internet
sudo nmcli con delete exo-ethernet 2>/dev/null || true
sudo nmcli con add type ethernet ifname eth0 con-name exo-ethernet \
  ipv4.method shared ipv4.addresses 10.43.0.1/24 ipv6.method disabled connection.autoconnect yes
printf 'dhcp-option=option:router\ndhcp-option=option:dns-server\n' |
  sudo tee /etc/NetworkManager/dnsmasq-shared.d/no-route.conf >/dev/null

echo "done: sudo reboot. Wifi by hand: sudo nmcli con up exo-hotspot / sudo nmcli con down exo-hotspot (back to the lab wifi)"
