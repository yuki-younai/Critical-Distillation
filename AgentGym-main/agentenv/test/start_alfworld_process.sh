#!/bin/bash

# Ensure we are in the project root
export PYTHONPATH=$PYTHONPATH:$(pwd)

# Configuration
export ALFWORLD_START_PORT=36003
export ALFWORLD_NUM_WORKERS=1

# Usage: ./start_alfworld_process.sh [start_index] [end_index]
START_IDX=${1:-1500}
END_IDX=${2:-1600}

export START_IDX
export END_IDX

PORT=$ALFWORLD_START_PORT
SERVER_PID=""

# Start AlfWorld Server
if lsof -Pi :$PORT -sTCP:LISTEN -t >/dev/null ; then
    echo "Warning: Port $PORT is already in use. Using existing server."
else
    echo "Starting AlfWorld server on port $PORT..."
    nohup alfworld --host 0.0.0.0 --port $PORT > "alfworld_server_$PORT.log" 2>&1 &
    SERVER_PID=$!
    echo "Server started with PID: $SERVER_PID"
    echo "Waiting 15 seconds for initialization..."
    sleep 15
fi

# Run Process
echo "Running alfworld_process.py for items $START_IDX to $END_IDX..."
python -u agentenv/alfworld_process.py >> alfworld_process_${START_IDX}_${END_IDX}.log 2>&1

# Cleanup
if [ -n "$SERVER_PID" ]; then
    echo "Stopping server..."
    kill $SERVER_PID
fi
echo "Done."
