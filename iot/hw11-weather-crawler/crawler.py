"""Crawl the latest observation of a CWA weather station (default: Rende, C0X16).

OBS_Station.html?ID=C0X16 is an empty shell; its JavaScript loads the 24-hour
table from /V8/C/W/Observe/MOD/24hr/<ID>.html. That fragment is plain HTML, so
requests + BeautifulSoup is enough and no browser / chromedriver is needed.
"""
import time

import requests
from bs4 import BeautifulSoup

STATION_ID = 'C0X16'  # 仁德 Rende, Tainan
TABLE_URL = 'https://www.cwa.gov.tw/V8/C/W/Observe/MOD/24hr/{}.html'


def to_float(text):
    # CWA uses '-' for missing values and '無觀測' for items the station does not measure
    try:
        return float(text)
    except ValueError:
        return None


def fetch_latest(station_id=STATION_ID):
    """Return the newest row of the station table as a dict."""
    resp = requests.get(
        TABLE_URL.format(station_id),
        params={'T': int(time.time())},  # cache buster, same as the CWA page
        headers={'User-Agent': 'Mozilla/5.0'},
        timeout=10,
    )
    resp.raise_for_status()
    resp.encoding = 'utf-8'
    row = BeautifulSoup(resp.text, 'html.parser').find('tr')  # rows are newest first

    # Temperature and wind speed cells hold two spans (°C/°F, m/s/Beaufort);
    # take only the active unit, otherwise .text concatenates both.
    return {
        'station': row['data-cstname'],
        'time': ' '.join(row.th.get_text(' ').split()),
        'temperature': to_float(row.find('td', headers='temp').find('span', class_='tem-C').text),
        'humidity': to_float(row.find('td', headers='hum').text),
        'wind_speed': to_float(row.find('td', headers='w-2').find('span', class_='wind_2').text),
        'rain': to_float(row.find('td', headers='rain').text),  # accumulated rainfall today (mm)
    }


if __name__ == '__main__':
    print(fetch_latest())
