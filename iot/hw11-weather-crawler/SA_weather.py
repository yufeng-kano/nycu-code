import time
from datetime import datetime

import crawler

ServerURL = 'https://class.iottalk.tw'
MQTT_broker = 'class.iottalk.tw'
MQTT_port = 1883
MQTT_encryption = False
MQTT_User = 'iottalk'
MQTT_PW = 'iottalk2023'

device_model = 'Module2'
IDF_list = ['Temperature1', 'Humidity1', 'WindSpeed', 'RainMeter']
ODF_list = []
device_id = '315834011_HW11'
device_name = None
exec_interval = 60  # push the cached observation once a minute

CRAWL_INTERVAL = 600  # CWA updates this station hourly; re-crawl every 10 minutes

latest = {}
last_crawl = 0.0


def observation():
    # DAI calls the four IDFs back to back, so only the first call of a round re-crawls
    global latest, last_crawl
    if time.monotonic() - last_crawl >= CRAWL_INTERVAL:
        last_crawl = time.monotonic()
        try:
            data = crawler.fetch_latest()
        except Exception as err:  # keep pushing the previous values if CWA is unreachable
            print(f'[{datetime.now():%H:%M:%S}] crawl failed: {err!r}')
        else:
            if data != latest:
                print(f'[{datetime.now():%H:%M:%S}] {data}')
            latest = data
    return latest


# Returning None makes DAI skip the push (missing value or no data yet)
def Temperature1():
    return observation().get('temperature')


def Humidity1():
    return observation().get('humidity')


def WindSpeed():
    return observation().get('wind_speed')


def RainMeter():
    return observation().get('rain')


def on_register(r):
    print(f'Device name: {r["d_name"]}')
