import sqlite3
import streamlit as st
from storage import list_products, save_product
from ui_shell import resume_capture
from operation_logs import RECORDS, WEIGHT, log_error, log_info
from nutrition_state import STANDARD_DRY_PASTA


def select_measurement_product(products, label, key, *, using_demo=False):
    if not products:
        return None
    options = list(products)
    last_key = 'last_demo_product_id' if using_demo else 'last_product_id'
    preferred = st.session_state.get(last_key)
    if preferred not in products:
        preferred = options[0]
        real_ids = [ident for ident, row in products.items() if not row['name'].startswith('デモ用')]
        if real_ids and not using_demo:
            preferred = real_ids[0] if len(real_ids) == 1 else None
    if st.session_state.get(key) not in products:
        st.session_state.pop(key, None)
    ident = st.selectbox(label, options, index=options.index(preferred) if preferred is not None else None,
                         placeholder='使った製品を選ぶ', key=key,
                         format_func=lambda value: products[value]['name'])
    if ident is not None:
        st.session_state[last_key] = ident
    return products.get(ident)


def select_optional_product(products, label, key, preferred):
    if not products:
        return STANDARD_DRY_PASTA
    options = {None: STANDARD_DRY_PASTA, **products}
    if key in st.session_state and st.session_state[key] not in options:
        st.session_state.pop(key)
    ident = st.selectbox(label, list(options), key=key,
                         index=list(options).index(preferred) if preferred in options else 0,
                         format_func=lambda value: options[value]['name'])
    st.session_state['last_product_id'] = ident
    return options[ident]


def open_calibration(product=None):
    """測定中の製品を開く。デモ製品は上書きできないため、新規登録画面に進む。"""
    if not st.session_state.get('_app_admin'):
        return
    ident = product['id'] if product else None
    editor_id = ident if product and not product['name'].startswith('デモ用') else 0
    st.session_state.update(
        main_nav='設定', settings_section='製品・校正', next_product_editor_id=editor_id,
        calibration_origin=(st.session_state.get('capture_generation'), ident),
    )


def _resume_after_calibration():
    st.session_state.pop('calibration_origin', None)
    resume_capture()


def render_products():
    if not st.session_state.get('_app_admin'):
        return
    notice = st.session_state.pop('product_saved_notice', None)
    if notice:
        st.success(f'製品データを保存しました。{notice}' if isinstance(notice, str) else '製品データを保存しました。')
    if st.session_state.get('result_request') or st.session_state.get('capture_photo') is not None:
        st.button('測定画面に戻る', key='calibration_return', on_click=_resume_after_calibration)
    st.subheader('乾麺の製品情報')
    st.caption('本数から重さを計算するには、その製品の乾麺1本あたりの重さを登録します。')
    try:
        products_for_edit = list_products()
    except (OSError, sqlite3.Error):
        log_error(WEIGHT, '製品の校正情報の読み込み 失敗')
        st.error('製品情報を開けませんでした。少し待ってから読み直してください。')
        if st.button('製品情報を読み直す', key='editor_products_retry'):
            st.rerun()
        return
    mapping = {p['id']: p for p in products_for_edit}
    next_editor = st.session_state.pop('next_product_editor_id', None)
    if next_editor is not None:
        st.session_state['product_edit_mode'] = next_editor if next_editor in mapping else 0
    if st.session_state.get('product_edit_mode') not in {0, *mapping}:
        st.session_state['product_edit_mode'] = 0
    selected = st.selectbox('編集する製品', options=[0] + list(mapping),
                            format_func=lambda p: '新しい製品を登録' if p == 0
                            else mapping[p]['name'], key='product_edit_mode')
    current = mapping.get(selected, {})
    if current.get('name', '').startswith('デモ用'):
        st.info('この製品にはサンプル用の値が入っています。実際に使う乾麺は「新しい製品を登録」から追加してください。')
        return
    previous = st.session_state.get('product_editor_displayed')
    st.session_state['product_editor_displayed'] = current
    calibrate = st.checkbox('数本まとめて量り、1本あたりの重さを計算する',
                            key=f'calibrate_from_units_{selected}')
    with st.form(f'product_editor_{selected}'):
        name = st.text_input('製品名', value=current.get('name', ''),
                             placeholder='例：スパゲッティ 1.6 mm')
        if calibrate:
            st.caption('使う分の乾麺の本数を数え、その分をまとめてはかりに載せてください。')
            calib_n = st.number_input('乾麺の本数', min_value=1, value=50, step=1)
            calib_w = st.number_input('まとめて量った重さ（g）', min_value=0.0, value=0.0, step=0.1)
            g_per_strand = calib_w / calib_n
            st.caption(f'1本あたり {g_per_strand:.4f} g')
        else:
            g_per_strand = st.number_input('1本あたりの重量（g）', min_value=0.0,
                                           max_value=20.0, value=float(current.get('g_per_strand', 0.0)),
                                           step=0.001, format='%.4f')
        st.write('パッケージにある乾麺100 gあたりの栄養成分を入力してください。')
        kc = st.number_input('エネルギー（kcal）', min_value=0.0,
                             value=float(current.get('kcal_100', 0.0)), step=1.0)
        pr = st.number_input('たんぱく質（g）', min_value=0.0,
                             value=float(current.get('protein_100', 0.0)), step=0.1)
        fa = st.number_input('脂質（g）', min_value=0.0,
                             value=float(current.get('fat_100', 0.0)), step=0.1)
        ca = st.number_input('炭水化物（g）', min_value=0.0,
                             value=float(current.get('carb_100', 0.0)), step=0.1)
        submitted = st.form_submit_button('製品データを保存', type='primary')
    if submitted:
        try:
            if calibrate and calib_w <= 0:
                raise ValueError('まとめて量った重さを入力してください（0 gより大きい値）。')
            saved = save_product(name, g_per_strand, kc, pr, fa, ca,
                                 product_id=selected or None, expected_product=previous)
            log_info(RECORDS, '製品・校正情報の保存 完了')
            st.session_state['last_product_id'] = saved['id']
            st.session_state['next_product_editor_id'] = saved['id']
            notice = f'次の測定には「{saved["name"]}」を使います。'
            request = st.session_state.get('result_request')
            origin = st.session_state.pop('calibration_origin', None)
            if request and 'saved_product' not in request:
                original_id = request['product']['id']
                if selected == original_id or origin == (st.session_state.get('capture_generation'), original_id):
                    # 校正後も写真と検出済みの領域を引き継ぎ、製品情報だけを差し替える。
                    request['product'] = saved
                    st.session_state.pop('which_product', None)
                    request.pop('_logged_estimate_outcome', None)
                    notice = f'測定画面に戻ると「{saved["name"]}」の値で重さを計算し直します。'
            st.session_state['product_saved_notice'] = notice
            st.rerun()
        except ValueError as err:
            st.error(str(err))
        except sqlite3.IntegrityError:
            st.error('その製品名は登録済みです。「編集する製品」から選ぶか、別の名前を入力してください。')
        except (OSError,sqlite3.Error):
            log_error(RECORDS, '製品・校正情報の保存 失敗')
            st.error('製品情報を保存できませんでした。入力内容を残しているので、少し待ってもう一度保存してください。')


def render_guide():
    if st.session_state.get('_app_admin'):
        from capture_guide_ui import render_sheet_guide
        with st.expander('A4撮影補助シートの使い方'):
            render_sheet_guide()
    st.write('乾麺を広げて撮るときは、暗い無地の背景に置きます。両端が写真に入るように、真上から撮ってください。'
             '重さがわかっているときは、はかりの値を入力できます。')
    st.write('料理の栄養を調べるには、「記録」で「料理の栄養計算」を選びます。'
             '保存した乾麺の記録に材料と分量を加えると、食べた分のカロリーや栄養素がわかります。')
