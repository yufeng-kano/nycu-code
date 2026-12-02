import Server

ServerURL = 'https://class.iottalk.tw'
MQTT_broker = 'class.iottalk.tw'
MQTT_port = 1883
MQTT_encryption = False
MQTT_User = 'iottalk'
MQTT_PW = 'iottalk2023'

device_model = 'Dummy_Device'
IDF_list = ['Dummy_Sensor']
ODF_list = ['Dummy_Control']
device_id = '315834011_HW9'
device_name = None
exec_interval = 0.01  # IDF polling interval; keep far below the sender period

WEB_PORT = 5050  # 5000 is taken by macOS AirPlay Receiver

sent = set()  # timestamps this process pushed; filters stale data from earlier runs


def Dummy_Sensor():
    try:
        ts = Server.in_queue.popleft()
    except IndexError:
        return None  # DAI skips the push when the IDF returns None
    sent.add(ts)
    return ts


def Dummy_Control(data: list):
    ts = data[0]
    if ts not in sent:
        print('skip stale sample', data)
        return
    sent.discard(ts)
    Server.out_queue.append(ts)


def on_register(r):
    # DAI calls this in a daemon thread, so Flask shares the queues with the IDF/ODF functions.
    print(f'Device name: {r["d_name"]}, web server: http://127.0.0.1:{WEB_PORT}/')
    Server.app.run(host='127.0.0.1', port=WEB_PORT, threaded=True, use_reloader=False)
