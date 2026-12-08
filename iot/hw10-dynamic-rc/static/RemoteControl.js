let device_id = null;
// Devices registered by csmapi.register() without a password accept an empty password-key
const password = '';

function set_device_id(d_id) {
    device_id = d_id;
    csmapi.set_endpoint('https://class.iottalk.tw');
}

function show_result(df_name, data, ok) {
    $('#push-toast').removeClass('text-bg-success text-bg-danger').addClass(ok ? 'text-bg-success' : 'text-bg-danger');
    $('#push-toast-body').text(ok ? `${df_name} ← [${data.join(', ')}]` : `Failed to push ${df_name}`);
    bootstrap.Toast.getOrCreateInstance($('#push-toast')[0], {delay: 1500}).show();
}

function push(df_name, data) {
    csmapi.push(device_id, password, df_name, data, ok => show_result(df_name, data, ok));
}

function push_picker(df_name) {
    const hex = $(`#${df_name}-picker`).val();
    push(df_name, [1, 3, 5].map(i => parseInt(hex.slice(i, i + 2), 16)));
}

function dereg() {
    if (!confirm(`Deregister ${device_id}?`)) return;
    csmapi.deregister(device_id, ok => {
        document.body.innerHTML = `<p class="m-4">${ok ? 'Deregistered' : 'Failed to deregister'} ${device_id}.</p>`;
    });
}

// Every Keypad key, Button and colour swatch carries its DF name and value
$(document).on('click', '[data-df]', function () {
    push($(this).data('df'), $(this).data('value'));
});
