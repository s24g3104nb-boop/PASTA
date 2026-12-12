"""Browser-local appearance and native photo capture with the Streamlit file picker as fallback."""
import base64
import binascii
from io import BytesIO
from pathlib import Path

import streamlit as st
from streamlit.components.v1 import declare_component

from meal_photos import MAX_UPLOAD_BYTES

_control = declare_component(
    'pasta_browser_control', path=str(Path(__file__).parent / 'components' / 'browser_control'))


def restore_appearance(options):
    pending = st.session_state.get('appearance_to_store')
    result = _control(mode='appearance', write=pending, key='browser_appearance')
    if not isinstance(result, dict):
        return
    if pending is not None:
        if result.get('written') == pending:
            st.session_state.pop('appearance_to_store', None)
            st.session_state['browser_appearance_loaded'] = True
    elif not st.session_state.get('browser_appearance_loaded'):
        preference = result.get('appearance')
        if preference in options:
            st.session_state['theme_preference'] = preference
            st.session_state['appearance'] = preference
        st.session_state['browser_appearance_loaded'] = True


def receive_camera_photo(key, colors):
    result = _control(mode='camera', colors=colors, key=key)
    if not isinstance(result, dict):
        return None
    event = result.get('event')
    if not isinstance(event, str) or len(event) > 64:
        return None
    seen = st.session_state.setdefault('camera_latest_event', {})
    if seen.get(key) == event:
        return None
    seen[key] = event
    try:
        photo = BytesIO(decode_photo_payload(result.get('content')))
    except ValueError:
        st.error('写真を読み込めませんでした。撮り直すか、JPEG・PNG・WebPの写真を選び直してください。')
        return None
    name = result.get('name')
    photo.name = Path(name).name[:128] if isinstance(name, str) else 'camera-photo'
    return photo


def decode_photo_payload(payload):
    if not isinstance(payload, str) or not payload or len(payload) > 4 * ((MAX_UPLOAD_BYTES + 2) // 3):
        raise ValueError('Invalid photo payload')
    try:
        photo = base64.b64decode(payload, validate=True)
    except (ValueError, binascii.Error) as exc:
        raise ValueError('Invalid photo encoding') from exc
    if not photo or len(photo) > MAX_UPLOAD_BYTES:
        raise ValueError('Invalid photo size')
    return photo
