"""管理用の接続元・保存先・パスワードを確認する。"""
import hmac
import os
from pathlib import Path
from time import monotonic

import streamlit as st


# 管理プロセスが環境変数を切り替える前に、一般画面の保存先を控えておく。
PUBLIC_ROOTS = (
    os.environ.get('PASTA_DATA_DIR', str(Path(__file__).resolve().parent/'data')),
    os.environ.get('PASTA_RESEARCH_DATA_DIR'),
    str(Path(__file__).resolve().parent.parent/'user_data'),
)


def configure_admin():
    """一般画面のデータを開く前に、管理画面の起動条件を確認する。"""
    if st.get_option('server.address') not in ('127.0.0.1', '::1'):
        st.error('管理用アプリはこのPCからのみ使えます。起動時に --server.address=127.0.0.1 を指定してください。')
        st.stop()
    password = os.environ.get('PASTA_ADMIN_PASSWORD', '')
    admin_setting = os.environ.get('PASTA_ADMIN_DATA_DIR')
    if len(password) < 12 or not admin_setting:
        st.error('起動前に PASTA_ADMIN_PASSWORD に12文字以上のパスワードを、PASTA_ADMIN_DATA_DIR に管理用の保存先を設定してください。')
        st.stop()

    try:
        public = [Path(value).resolve() for value in PUBLIC_ROOTS if value]
        root = Path(admin_setting).resolve()
        research = Path(os.environ.get('PASTA_ADMIN_RESEARCH_DIR', str(root/'research_collection'))).resolve()
    except (OSError, ValueError):
        st.error('管理用フォルダーの場所を確認できませんでした。保存先のパスを確認してから起動し直してください。')
        st.stop()
    if any(a.is_relative_to(p) or p.is_relative_to(a) for a in (root, research) for p in public):
        st.error('管理用の保存先が、一般画面の保存先と重なっています。親子関係のない別のフォルダーを指定して、起動し直してください。')
        st.stop()

    if st.session_state.get('_admin_authenticated') is not True:
        st.title('管理者ログイン')
        with st.form('admin_login', clear_on_submit=True):
            attempt = st.text_input('管理用パスワード', type='password', max_chars=256)
            submit = st.form_submit_button('ログイン')
        if submit:
            now = monotonic()
            if now < st.session_state.get('_admin_next_attempt', 0):
                st.error('少し待ってから、もう一度ログインしてください。')
            elif hmac.compare_digest(attempt.encode('utf-8'), password.encode('utf-8')):
                st.session_state['_admin_authenticated'] = True
                st.rerun()
            else:
                st.session_state['_admin_next_attempt'] = now + 2
                st.error('管理用パスワードを確認してください。')
        st.stop()
    # 管理専用プロセス内で切り替えることで、一般画面の保存先を分離する。
    os.environ['PASTA_DATA_DIR'] = str(root)
    os.environ['PASTA_RESEARCH_DATA_DIR'] = str(research)
