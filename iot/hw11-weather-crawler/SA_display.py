"""Stand-in for the Dashboard: a DataServer device that prints what it receives.

Uses the same DataServer ODFs the IoTtalk Dashboard registers, so the GUI wiring
is identical; binding the block to the real Dashboard device needs no other change.
"""
from datetime import datetime

ServerURL = 'https://class.iottalk.tw'
MQTT_broker = 'class.iottalk.tw'
MQTT_port = 1883
MQTT_encryption = False
MQTT_User = 'iottalk'
MQTT_PW = 'iottalk2023'

device_model = 'DataServer'
IDF_list = []
ODF_list = ['Temperature1-O', 'Humidity1-O', 'WindSpeed-O', 'RainMeter-O']
device_id = '315834011_HW11_Display'
device_name = None
exec_interval = 1

UNITS = {'Temperature1-O': '°C', 'Humidity1-O': '%', 'WindSpeed-O': 'm/s', 'RainMeter-O': 'mm'}


def show(odf, data):
    print(f'[{datetime.now():%H:%M:%S}] {odf:<15} {data[0]} {UNITS[odf]}')


# DAI maps '-' in DF names to '_' when looking up these functions
def Temperature1_O(data):
    show('Temperature1-O', data)


def Humidity1_O(data):
    show('Humidity1-O', data)


def WindSpeed_O(data):
    show('WindSpeed-O', data)


def RainMeter_O(data):
    show('RainMeter-O', data)


def on_register(r):
    print(f'Device name: {r["d_name"]}')
