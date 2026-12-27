#!/bin/bash
# ONE COMMAND for the live transcription app:  ./app.sh        (./app.sh stop  to close it)
# Starts the speech server and the website in the background, then opens the app in the browser.
cd "$(dirname "$0")"
[ -s "$HOME/.nvm/nvm.sh" ] && . "$HOME/.nvm/nvm.sh"   # makes npm available
mkdir -p logs

if [ "$1" = "stop" ]; then
    pkill -f "[m]edquill.app.server"; pkill -f "[n]ext dev"; pkill -f "[n]ext-server"; pkill -f "[l]lama-server"
    echo "App stopped."; exit
fi

if ! pgrep -f "[m]edquill.app.server" > /dev/null; then
    echo "Starting the speech server (our model + the local AI)..."
    setsid nohup .venv-linux/bin/python -m medquill.app.server --llm >> logs/asr_server.log 2>&1 < /dev/null &
fi
if ! pgrep -f "[n]ext dev" > /dev/null; then
    echo "Starting the website..."
    (cd web && setsid nohup npm run dev >> ../logs/web.log 2>&1 < /dev/null &)
fi

echo "Waiting until both are ready (up to 3 minutes the first time)..."
for i in $(seq 1 90); do
    if curl -s -o /dev/null http://127.0.0.1:8765/health && curl -s -o /dev/null http://localhost:3000; then
        echo "Ready: http://localhost:3000"
        [ -z "$NO_BROWSER" ] && (firefox http://localhost:3000 > /dev/null 2>&1 &)
        exit
    fi
    sleep 2
done
echo "Not ready after 3 minutes. Look at logs/asr_server.log and logs/web.log, or run ./app.sh stop and try again."
