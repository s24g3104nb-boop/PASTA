"""測定方式に依存しない結果表示と履歴保存。"""
import sqlite3
import hashlib
import json
import math
from uuid import uuid4
import streamlit as st
from pasta_vision import nutrition_for_weight
from storage import DEFAULT_DB, save_measurement
from measurement_diagnostics import trace
from nutrition_state import (STANDARD_NUTRITION_NOTE, has_nutrition, snapshot_for_nutrition,
                             standard_nutrition_used)
from sheetless_area import ESTIMATOR as AREA_ESTIMATOR
from weight_bias import WEIGHT_BIAS_CORRECTION_G, photo_weight_correction
from ui_shell import approximate_weight_label


def _submission_token(rgb, product, mode, weight, detected_count, estimator):
    """同じ結果を再表示しても二重保存しないよう、入力が変わるまで同じ保存用トークンを使う。"""
    signature = hashlib.sha256(rgb.tobytes() + json.dumps(
        [product, mode, weight, detected_count, estimator],
        sort_keys=True, ensure_ascii=False).encode()).hexdigest()
    if st.session_state.get('measurement_result_fingerprint') != signature:
        st.session_state['measurement_result_fingerprint'] = signature
        st.session_state['measurement_submission_token'] = uuid4().hex
        st.session_state.pop('actual_known', None)
        st.session_state.pop('actual_weight', None)
        st.session_state.pop('estimated_weight', None)
    return st.session_state.setdefault('measurement_submission_token', uuid4().hex)


def _remember_weights(token):
    st.session_state.setdefault('measurement_actual_drafts', {})[token] = {
        'known': st.session_state.get('actual_known', False),
        'weight': st.session_state.get('actual_weight'),
        'estimated_weight': st.session_state.get('estimated_weight'),
    }


def render_weight_result(*, weight, product, rgb, mode, using_demo, detected_count,
                         estimator, explanation, db_path=DEFAULT_DB, diagnostics=None, extrapolated=False):
    admin = st.session_state.get('_app_admin', False)
    correction = (photo_weight_correction(weight)
                  if not using_demo and estimator in {AREA_ESTIMATOR, 'opencv'} else None)
    corrected = correction is not None and not admin
    if corrected:
        diagnostics = dict(diagnostics or {}, **correction.diagnostics())
        weight = correction.corrected_g
    editable_estimate = estimator == AREA_ESTIMATOR or corrected
    token = _submission_token(rgb, product, mode, weight, detected_count, estimator)
    receipt = st.session_state.setdefault('measurement_saved_results', {}).get(token)
    draft = st.session_state.get('measurement_actual_drafts', {}).get(token, {})
    st.subheader('測定結果')
    with st.container(key='weight_hero'):
        label = '本数から計算した重さ' if estimator == 'manual_count' else '乾麺の重さ（推定）'
        value = approximate_weight_label(weight) if estimator == AREA_ESTIMATOR else f'{weight:.1f} g'
        st.metric(label, value, help=f'補正前の推定は{correction.raw_g:.2f} gです。' if corrected else None)
        if corrected:
            st.caption(f'暫定補正として{WEIGHT_BIAS_CORRECTION_G:g} gを加えた値です。')
        elif admin and correction is not None:
            st.caption(f'補正前は{correction.raw_g:.2f} gです。一般画面では'
                       f'{WEIGHT_BIAS_CORRECTION_G:g} gを加え、{correction.corrected_g:.2f} gと表示します。')
        if using_demo:
            st.caption('CG画像を使った測定例です。')
        else:
            st.caption('精度は未検証です。正確に量るには、はかりを使ってください。'
                       + ('写真に写る麺の面積が、重さの換算に使った範囲を外れています。' if extrapolated else ''))
    estimated = weight
    if editable_estimate:
        saved_estimate = draft.get('estimated_weight')
        estimated = st.number_input('栄養計算に使う重さ（g）', min_value=0.,
                                    value=weight if saved_estimate is None else saved_estimate,
                                    step=0.1, format='%.2f', key='estimated_weight', disabled=bool(receipt),
                                    on_change=_remember_weights, args=(token,))
    valid_estimate = not editable_estimate or (
        estimated is not None and math.isfinite(estimated) and estimated > 0)
    has_actual = st.checkbox('はかりで測った重さも記録する',
                             value=draft.get('known', False), disabled=bool(receipt),
                             key='actual_known', on_change=_remember_weights, args=(token,))
    actual = None
    if has_actual:
        actual = st.number_input('はかりで測った重さ（g）', min_value=0.1,
                                 value=draft.get('weight'), step=0.1,
                                 key='actual_weight', disabled=bool(receipt),
                                 on_change=_remember_weights, args=(token,))
        if actual is not None:
            st.caption(f'推定値との差は{abs(weight - actual):.1f} gです。')
    nutrition_weight = actual if actual is not None else estimated if valid_estimate else None
    nutrit = nutrition_for_weight(nutrition_weight, product['kcal_100'], product['protein_100'],
                                  product['fat_100'], product['carb_100']) if (
                                      nutrition_weight is not None and has_nutrition(product, allow_demo=using_demo)) else None
    if nutrit is not None:
        st.metric('乾麺分のカロリー', f'{nutrit["kcal"]:.1f} kcal')
        with st.container(key='nutrition_cards'):
            c1,c2,c3=st.columns(3)
            c1.metric('たんぱく質', f'{nutrit["protein_g"]:.1f} g')
            c2.metric('脂質', f'{nutrit["fat_g"]:.1f} g')
            c3.metric('炭水化物', f'{nutrit["carb_g"]:.1f} g')
    elif valid_estimate:
        st.info('この製品には栄養情報がありません。重さだけ保存できます。')
    if not valid_estimate:
        st.caption('栄養計算に使う重さは0 gより大きい値を入力してください。')
    if nutrit is not None:
        source = '実測' if actual is not None else '入力値' if estimated != weight else '推定'
        grams = f'{nutrition_weight:.2f}'.rstrip('0').rstrip('.')
        st.caption(f'乾麺{grams} g（{source}）で計算しました。')
    if nutrit is not None and standard_nutrition_used(product):
        st.caption(STANDARD_NUTRITION_NOTE)
    else:
        st.caption(f'使用製品：{product["name"]}')
    if st.session_state.get('_app_admin') and st.session_state.get('dev_tools_enabled'):
        with st.expander('推定方式と計算の詳細'):
            st.caption(f'使用方式: {estimator}')
            st.caption(explanation)
    if st.button('測定結果を保存する', type='primary', width='stretch',
                 key='measurement_save', disabled=bool(receipt) or not valid_estimate or (has_actual and actual is None)):
        try:
            if editable_estimate:
                diagnostics = dict(diagnostics or {}, image_estimated_g=weight)
            saved_id = save_measurement(product_name=product['name'], mode=mode,
                             detected_count=detected_count, estimated_g=estimated,
                             actual_g=actual, nutrition=nutrit, image_rgb=rgb,
                             source_kind='synthetic' if using_demo else 'real',
                             estimator=estimator,
                             product_snapshot=snapshot_for_nutrition(product, allow_demo=using_demo), db_path=db_path,diagnostics=diagnostics,
                             submission_token=token)
            st.session_state['measurement_saved_results'][token] = {'id': saved_id}
            request = st.session_state.get('result_request')
            if request and request['product']['id'] == product['id']:
                # 保存後に製品の設定が変わっても、結果画面には保存時の校正値を使う。
                request['saved_product'] = dict(product)
            _remember_weights(token)
            st.rerun()
        except (OSError, ValueError, sqlite3.Error):
            st.error('保存できませんでした。入力内容は残っています。少し待って、もう一度保存してください。')
    if receipt:
        from diary_ui import start_diary
        st.success('乾麺の測定履歴に保存しました。')
        st.button('この乾麺で食事を記録する', type='primary', width='stretch',
                  on_click=start_diary, kwargs={'measurement_id': receipt['id']},
                  key='measurement_to_diary')
    if 'capture_source' in st.session_state:
        from ui_shell import start_capture
        st.button('別の写真で測る', on_click=start_capture, args=('スマホで撮影' if using_demo else st.session_state.get('capture_resume_source', '写真をアップロード'),),
                  key='result_retake', width='stretch')


def render_regression_measurement(active, *, rgb, product, mode, using_demo, db_path=DEFAULT_DB, show_image=True):
    from pasta_ml.model import predict
    if using_demo or active['artifact']['source'] != 'real':
        st.warning('実写モデルの測定には実物の写真を使用してください。CGは精度評価に使えません。')
        return
    modes = {'広げた状態': 'spread', '束の断面': 'bundle_end',
             '束の側面・上面（回帰用）': 'bundle_side',
             'spread': 'spread', 'bundle_end': 'bundle_end', 'bundle_side': 'bundle_side'}
    canonical_mode = modes.get(mode)
    if canonical_mode is None:
        st.warning('撮影状態を確認してください。未知の状態を断面として扱いません。')
        return
    if active['artifact'].get('input_contract')=='reviewed_foreground':
        st.warning('このモデルは検品済み前景専用です。未処理の撮影画像には適用できません。AI学習管理で前処理を確認してください。')
        return
    prediction = predict(active['artifact'], rgb, canonical_mode, str(product['id']))
    if show_image:
        st.image(rgb, caption='回帰モデルへの入力画像', width='stretch')
    if not prediction['success']:
        st.warning(prediction['reason'] + ' 再撮影するか、対応する製品・モードの学習データを増やしてください。')
        return
    render_weight_result(weight=prediction['predicted_g'], product=product, rgb=rgb, mode=mode,
                         using_demo=False, detected_count=0, estimator=f"ridge:{active['id']}",
                         explanation=f"モデルID {active['id']} による連続重量の推定です。本数は計数していません。",
                         db_path=db_path,diagnostics=trace(rgb,estimator=f"ridge:{active['id']}",product=product,mode=mode,model=active))

    return True
