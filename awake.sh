#!/bin/bash
# ONE COMMAND to keep the laptop working with the lid closed / screen off:  ./awake.sh   (Ctrl+C to stop)
# Blocks sleep (also on lid close) so labelling, the YouTube download and Kaggle uploads keep going,
# switches to the power-saver profile and turns the screen off to save battery.
cd "$(dirname "$0")"
P=org.cinnamon.settings-daemon.plugins.power
old=$(powerprofilesctl get)
old_bat=$(gsettings get $P lid-close-battery-action)
old_ac=$(gsettings get $P lid-close-ac-action)
# Cinnamon suspends on lid close by itself, whatever systemd-inhibit says (2026-11-01: slept 15:35-21:57)
gsettings set $P lid-close-battery-action nothing
gsettings set $P lid-close-ac-action nothing
powerprofilesctl set power-saver
trap 'powerprofilesctl set "$old"; gsettings set '$P' lid-close-battery-action "$old_bat"; gsettings set '$P' lid-close-ac-action "$old_ac"; echo; echo "Sleep allowed again (lid closes -> $old_bat), power profile back to $old."' EXIT
echo "Laptop stays awake (lid can be closed). Power saver on. Ctrl+C to stop."
sleep 2; xset dpms force off 2>/dev/null
systemd-inhibit --what=sleep:idle:handle-lid-switch --who="awake.sh" --why="labelling / download / upload" sleep infinity
