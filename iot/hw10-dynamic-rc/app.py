import re

from flask import Flask, abort, render_template

import csmapi

csmapi.ENDPOINT = 'https://class.iottalk.tw'

# IDF types this remote control supports; the Remote_control model has 1-9 of each
DF_TYPES = ['Keypad', 'Button', 'Color-I']

app = Flask(__name__)


@app.route('/<device_id>')
def remote_control(device_id):
    # Reject requests such as /favicon.ico so they do not register a device
    if not re.fullmatch(r'[A-Za-z0-9_-]+', device_id):
        abort(404)

    try:
        profile = csmapi.pull(device_id, 'profile')
    except csmapi.CSMError as e:
        if 'mac_addr not found' not in str(e):
            print('Remote control error:', e)
            abort(502)
        csmapi.register(device_id, {
            'd_name': device_id,
            'dm_name': 'Remote_control',
            'u_name': '315834011',
            'is_sim': False,
            'df_list': [f'{t}{i}' for t in DF_TYPES for i in range(1, 10)],
        })
        print(f'Remote control: registered {device_id}')
        return (f'Remote control "{device_id}" registered.<br>'
                'Bind it in the IoTtalk GUI, then reload this page.')

    # Samples are newest first. Take the newest SET_DF_STATUS rather than
    # samples[0], in case the channel carries other control commands.
    # Sample shape: [timestamp, ['SET_DF_STATUS', {'cmd_params': ['1010...']}]]
    ctl_o = csmapi.pull(device_id, '__Ctl_O__')
    flags = next((s[1][1]['cmd_params'][0] for s in ctl_o
                  if s[1][0] == 'SET_DF_STATUS'), None)
    if flags is None:
        return f'Please bind this remote control "{device_id}" in the IoTtalk GUI.'

    # One flag per DF, in the order of the server-side profile df_list
    df_list = profile['df_list']
    if len(flags) != len(df_list):
        print(f'Remote control: {len(flags)} flags for {len(df_list)} DFs')
        abort(502)

    selected = {t: [] for t in DF_TYPES}
    for df_name, flag in zip(df_list, flags):
        if flag == '1':
            selected[re.sub(r'\d+$', '', df_name)].append(df_name)
    print(f'Remote control: {device_id} selected {selected}')

    return render_template('remotecontrol.html', device_id=device_id, selected=selected)


if __name__ == '__main__':
    app.run('127.0.0.1', port=32767, threaded=True, use_reloader=False)
