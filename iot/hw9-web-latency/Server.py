import logging
from collections import deque

from flask import Flask, jsonify, request

in_queue = deque()   # Sender page -> IoTtalk (IDF Dummy_Sensor)
out_queue = deque()  # IoTtalk (ODF Dummy_Control) -> Receiver page

# Serves web/ as well, so the pages and the API share one origin
app = Flask(__name__, static_folder='web', static_url_path='')
logging.getLogger('werkzeug').setLevel(logging.WARNING)  # hide per-request lines; the receiver polls every 10 ms


@app.route('/post_ts', methods=['POST'])
def post_ts():
    ts = float(request.get_json())
    in_queue.append(ts)
    return jsonify(len(in_queue))


@app.route('/get_ts', methods=['GET'])
def get_ts():
    try:
        ts = out_queue.popleft()
    except IndexError:
        ts = None  # nothing has come back from IoTtalk yet
    return jsonify(ts)
