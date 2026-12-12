"""保存した乾麺と追加の材料から、一皿分の栄養を計算する画面。"""
from __future__ import annotations

from json import JSONDecodeError
import sqlite3

import pandas as pd
import streamlit as st

from cooking import Ingredient, calculate_meal, dry_snapshot, template_ingredients
from cooking_storage import (delete_recipe_template, list_cooking_sessions, list_recipe_templates,
                             save_cooking_session, save_recipe_template)
from dish_classifier import DISH_NAMES, INGREDIENT_HINTS
from standard_recipes import recipe_choices
from storage import DEFAULT_DB, list_measurements
from ingredient_ui import render_ingredients
from operation_logs import RECORDS, log_error
from ui_shell import dry_weight_label, start_capture


def _diary_link(session, key):
    from diary_ui import start_diary
    st.button('この料理を日記に記録する', key=key,
              on_click=start_diary,
              kwargs={'measurement_id': session['measurement_id'],
                      'cooking_session_id': session['id'], 'confirmed_dish': session.get('selected_dish'),
                      'from_cooking': True}, width='stretch')


def _restore_controls():
    # 画面を移動するとウィジェットの値が消えるので、入力中の分量は下書きにも残す。
    for key, value in st.session_state.get('cooking_control_draft', {}).items():
        if key not in st.session_state:
            st.session_state[key] = value
    incoming = st.session_state.pop('cooking_source_measurement_id', None)
    if incoming is not None:
        st.session_state['cooking_measurement'] = incoming
    dish = st.session_state.pop('cooking_incoming_dish', None)
    if dish in DISH_NAMES:
        st.session_state['cooking_dish'] = dish


def _remember_controls():
    prefixes = ('cooking_batch_', 'cooking_template_', 'cooking_servings_',
                'cooking_complete_', 'cooking_division_', 'cooking_fraction_',
                'cooking_recipe_name_', 'cooking_recipe_source_',
                'cooking_reference_g_', 'cooking_reference_servings_')
    singles = {'cooking_measurement', 'cooking_dish', 'ingredient_input_style'}
    st.session_state['cooking_control_draft'] = {
        key: value for key, value in st.session_state.items()
        if key in singles or key.startswith(prefixes)
    }


def _number_input(label, *, key, initial, **options):
    st.session_state.setdefault(key, initial)
    return st.number_input(label, key=key, **options)


def render_cooking_tab(db_path=DEFAULT_DB):
    _restore_controls()
    st.subheader('料理に使った乾麺')
    measurements = [row for row in list_measurements(db_path)
                    if st.session_state.get('_app_admin') or row['source_kind'] != 'synthetic']
    if not measurements:
        st.caption('先に乾麺の重さを保存してください。その記録に具材やソースを足して計算します。')
        st.button('パスタの重さを測る', type='primary', width='stretch', key='cooking_capture',
                  on_click=start_capture, args=('写真をアップロード',))
        return
    mapping = {item['id']: item for item in measurements}
    if st.session_state.get('cooking_measurement') not in mapping:
        st.session_state.pop('cooking_measurement', None)
    measurement_id = st.selectbox(
        '保存した乾麺の記録', [None] + list(mapping), placeholder='乾麺の記録を選ぶ',
        format_func=lambda key: '記録を選んでください' if key is None else
        f"{mapping[key]['product_name']} · {dry_weight_label(mapping[key])} · {mapping[key]['created_at']}（#{key}）",
        key='cooking_measurement')
    if measurement_id is None:
        _remember_controls()
        return
    record = mapping[measurement_id]
    try:
        snapshot = dry_snapshot(record)
    except ValueError as exc:
        st.error(str(exc))
        _diary_link({'measurement_id': measurement_id, 'id': None}, 'cooking_unknown_to_diary')
        return
    kind = snapshot['source_kind']
    if kind == 'synthetic' or record['product_name'].startswith('デモ用'):
        st.warning('デモ用の乾麺を選んでいます。ここで計算する栄養もデモ用です。')
    elif kind == 'unknown':
        st.warning('この記録は実際の写真かどうか確認できません。使った製品を確かめてください。')
    st.caption(snapshot['nutrition_source'])
    sessions = [r for r in list_cooking_sessions(db_path) if st.session_state.get('_app_admin') or r['dry_snapshot'].get('source_kind') != 'synthetic']
    used_sessions = [item for item in sessions if item['measurement_id'] == measurement_id]
    if used_sessions:
        dishes = '、'.join(item['selected_dish'] for item in used_sessions)
        st.warning(f'この乾麺は「{dishes}」に記録済みです。別の料理を保存するときは、乾麺の記録を選び直してください。')
        _diary_link(used_sessions[0], 'cooking_used_to_diary')
    same_batch = st.checkbox('この記録の乾麺を今回の料理に使いました',
                             key=f'cooking_batch_{measurement_id}')
    selected_dish = st.selectbox('料理名', DISH_NAMES, key='cooking_dish')
    hints = INGREDIENT_HINTS.get(selected_dish, ())
    if hints:
        st.caption('よく使う材料は' + '、'.join(hints) + 'などです。')
    templates = {item['id']: item for item in list_recipe_templates(db_path)
                 if item['selected_dish'] == selected_dish}
    all_templates = {**templates, **recipe_choices(selected_dish)}
    template_id = st.selectbox('材料の入力に使うレシピ（任意）', [None] + list(all_templates),
                               placeholder='自分で材料を入力する',
                               format_func=lambda key: '自分で材料を入力する' if key is None
                               else all_templates[key]['name'], key=f'cooking_template_{selected_dish}')
    template = all_templates.get(template_id)
    if template:
        st.info('乾麺の重さに合わせて、レシピの材料と分量を入れました。実際に使った量に直してください。')
        st.caption(f"元のレシピは乾麺 {template['reference_dry_g']:g} gで{template['default_servings']}人分です。{template['source']}")
        initial_rows = [vars(item) for item in template_ingredients(template, snapshot['dry_weight_g'])]
        editor_key = f'cooking_ingredients_{measurement_id}_template_{template_id}'
    else:
        initial_rows = []
        editor_key = f'cooking_ingredients_{measurement_id}'
    initial_frame = pd.DataFrame(initial_rows) if initial_rows else pd.DataFrame({
        'name': pd.Series(dtype='str'), **{key: pd.Series(dtype='float64')
        for key in ('amount_g', 'kcal_100', 'protein_100', 'fat_100', 'carb_100')}})
    st.subheader('材料と取り分け')
    input_style=st.selectbox('食材の入力方法',['食材ごとに入力','表でまとめて入力'],key='ingredient_input_style')
    if input_style=='食材ごとに入力':
        frame=render_ingredients(initial_rows,editor_key)
    with st.container():
        if input_style=='表でまとめて入力':
            frame = st.data_editor(
                initial_frame, num_rows='dynamic', hide_index=True, key=editor_key,
                column_config={
                    'name': st.column_config.TextColumn('材料名', required=True),
                    'amount_g': st.column_config.NumberColumn('使った量（g）', min_value=0.0, required=True),
                    'kcal_100': st.column_config.NumberColumn('カロリー（kcal/100 g）', min_value=0.0, required=True),
                    'protein_100': st.column_config.NumberColumn('たんぱく質（g/100 g）', min_value=0.0, required=True),
                    'fat_100': st.column_config.NumberColumn('脂質（g/100 g）', min_value=0.0, required=True),
                    'carb_100': st.column_config.NumberColumn('炭水化物（g/100 g）', min_value=0.0, required=True),
                })
        complete = st.checkbox('ソース・油・調味料を含め、使った材料をすべて入力しました',
                               key=f'cooking_complete_{measurement_id}')
        template_confirmed = True
        if template:
            template_confirmed = st.checkbox('レシピの分量を確認しました',
                                              key=f'cooking_template_confirm_{measurement_id}_{template_id}')
        division = st.radio('取り分け方', ['等分人数', '自分が食べる割合'], horizontal=True,
                            format_func=lambda value: '人数で等分する' if value == '等分人数' else '食べる割合で決める',
                            key=f'cooking_division_{measurement_id}')
        servings_input = _number_input('何人で分けますか', min_value=1, step=1,
                                       initial=template['default_servings'] if template else 1,
                                       key=f'cooking_servings_{measurement_id}_{template_id}')
        fraction_input = _number_input('食べる割合（全部で1、半分で0.5）',
                                       min_value=0.001, max_value=1.0, initial=1.0, step=0.05,
                                       key=f'cooking_fraction_{measurement_id}')
        preview_click = st.button('栄養を計算する', key=f'cooking_preview_{measurement_id}')
        save = st.button('料理の計算結果を保存する', disabled=bool(used_sessions),
                         key=f'cooking_save_{measurement_id}')
        with st.expander('この材料をレシピに残す'):
            template_name = st.text_input('レシピ名', key=f'cooking_recipe_name_{measurement_id}')
            template_source = st.text_input('分量と栄養値の出典（商品ラベルなど）', key=f'cooking_recipe_source_{measurement_id}')
            reference_dry_g = _number_input('このレシピで使う乾麺（g）', min_value=0.1, step=0.1,
                                            initial=float(snapshot['dry_weight_g']),
                                            key=f'cooking_reference_g_{measurement_id}')
            reference_servings = _number_input('何人分のレシピですか', min_value=1, step=1,
                                               initial=template['default_servings'] if template else 1,
                                               key=f'cooking_reference_servings_{measurement_id}')
            register_template = st.button('レシピを保存する',
                                          key=f'cooking_register_template_{measurement_id}')
    if register_template:
        try:
            save_recipe_template(name=template_name, selected_dish=selected_dish,
                                 ingredients=[Ingredient(**row) for row in frame.to_dict('records')],
                                 reference_dry_g=float(reference_dry_g),
                                 default_servings=int(reference_servings), source=template_source, db_path=db_path)
            st.success('レシピを保存しました。次回からこの料理のレシピ一覧で選べます。')
        except ValueError as exc:
            st.error(str(exc))
        except (TypeError, OverflowError):
            st.error('材料の量と栄養表示の数値を確認して、もう一度保存してください。')
        except (OSError, sqlite3.Error):
            st.error('レシピを保存できませんでした。少し待ってから、もう一度保存してください。')
    if preview_click or save:
        try:
            if save and not same_batch:
                raise ValueError('今回使った乾麺の記録を選び、確認欄にチェックを入れてください。')
            if not complete:
                raise ValueError('材料をすべて入力し、確認欄にチェックを入れてください。')
            if save and not template_confirmed:
                raise ValueError('レシピの分量を確認し、確認欄にチェックを入れてください。')
            ingredients = [Ingredient(**row) for row in frame.to_dict('records')]
            servings = int(servings_input) if division == '等分人数' else None
            fraction = float(fraction_input) if division != '等分人数' else None
            result = calculate_meal(snapshot, ingredients, servings=servings,
                                    consumed_fraction=fraction,
                                    nutrition_basis='template_estimate' if template else 'confirmed_amounts')
            if template:
                result['recipe_template'] = template
            if preview_click:
                _show_result(result)
            else:
                session_id = save_cooking_session(
                    measurement_id=int(measurement_id), selected_dish=selected_dish,
                    confirmed_same_batch=same_batch, ingredients=ingredients,
                    servings=servings, consumed_fraction=fraction, recipe_template_id=template_id,
                    classifier_status='user_confirmed_vision' if selected_dish == st.session_state.get('cooking_classified_dish')
                    else 'untrained/manual', db_path=db_path)
                st.success(f'「{selected_dish}」の栄養を保存しました。')
                _show_result(result)
                _diary_link({'id': session_id, 'measurement_id': measurement_id, 'selected_dish': selected_dish},
                            'cooking_saved_to_diary')
        except JSONDecodeError:
            st.error('選んだ記録を読み込めませんでした。別の乾麺の記録やレシピを選んでください。')
        except ValueError as exc:
            st.error(str(exc))
        except (TypeError, OverflowError):
            st.error('材料の量と栄養表示の数値を確認して、もう一度計算してください。')
        except sqlite3.Error:
            st.error('料理を保存できませんでした。入力内容は残っています。もう一度保存してください。')
    if templates:
        with st.expander('登録したレシピを削除する'):
            delete_id = st.selectbox('削除するレシピ', list(templates),
                                     format_func=lambda key: templates[key]['name'], key='cooking_delete_template')
            confirm_delete = st.checkbox('このレシピを削除する（保存した料理の計算結果は残ります）')
            if st.button('レシピを削除する', disabled=not confirm_delete):
                try:
                    delete_recipe_template(delete_id, db_path=db_path)
                    st.rerun()
                except (OSError, sqlite3.Error):
                    log_error(RECORDS, 'レシピの削除 失敗')
                    st.error('レシピを削除できませんでした。少し待ってから、もう一度削除してください。')
    _remember_controls()


def _show_result(result):
    with st.container(border=True):
        st.metric('食べる分のカロリー', f"{result['portion']['kcal']:.0f} kcal")
        columns=st.columns(3)
        for column,label,key in zip(columns,['たんぱく質','脂質','炭水化物'],['protein_g','fat_g','carb_g']):
            column.metric(label,f"{result['portion'][key]:.1f} g")
    if result.get('nutrition_basis') == 'template_estimate':
        st.warning('参考レシピに基づく概算です。')
        template = result.get('recipe_template', {})
        if template:
            st.caption(f"{template['name']}（乾麺 {template['reference_dry_g']:g} g、{template['default_servings']}人分）"
                       f"　{template['source']}")
    else:
        st.caption('乾麺の重さ、入力した材料と分量から計算しました。')
    labels = {'dry': '乾麺分', 'additional': 'ソース・具材など',
              'total': '料理全体', 'portion': '食べる分'}
    st.dataframe(pd.DataFrame([
        {'内訳': label, 'kcal': round(result[key]['kcal'], 1),
         'たんぱく質（g）': round(result[key]['protein_g'], 1), '脂質（g）': round(result[key]['fat_g'], 1),
         '炭水化物（g）': round(result[key]['carb_g'], 1)} for key, label in labels.items()
    ]), hide_index=True)
    percent = result['consumed_fraction'] * 100
    st.caption(f'食べる分は料理全体の{percent:.4g}%です。')


def render_cooking_page(db_path=DEFAULT_DB):
    section=st.selectbox('料理メニュー', ['料理を作る', '保存した料理・レシピ'], key='cooking_section',
                         format_func=lambda value: '栄養を計算する' if value == '料理を作る' else value)
    try:
        if section == '料理を作る':
            with st.container(key='cooking_create'):
                render_cooking_tab(db_path)
        else:
            with st.container(key='cooking_saved'):
                _render_saved_cooking(db_path)
    except (sqlite3.Error, OSError, JSONDecodeError):
        log_error(RECORDS, '料理・レシピの表示 失敗')
        st.error('料理やレシピの記録を開けませんでした。少し待ってから読み込み直してください。')
        if st.button('もう一度読み込む', key='cooking_retry'):
            st.rerun()


def _render_saved_cooking(db_path):
    from ui_shell import empty_state
    sessions = [r for r in list_cooking_sessions(db_path) if st.session_state.get('_app_admin') or r['dry_snapshot'].get('source_kind') != 'synthetic']
    templates=list_recipe_templates(db_path)
    if not sessions and not templates:
        empty_state('保存した料理やレシピはまだありません', '「栄養を計算する」で乾麺の記録を選び、材料を入力してください。')
    for session in sessions:
        with st.container(border=True):
            st.subheader(session['selected_dish'])
            st.caption(session['created_at'])
            snapshot = session['dry_snapshot']
            if snapshot.get('source_kind') == 'synthetic' or snapshot['product_name'].startswith('デモ用'):
                st.warning('デモ用の乾麺で計算した結果です。')
            elif snapshot.get('source_kind') != 'real':
                st.caption('元の記録が実際の写真かどうかは未確認です。')
            if session['duplicate_measurement_count'] > 1:
                st.warning('同じ乾麺の記録を使った料理が複数あります。')
            source = '実測重量' if snapshot['weight_source'] == 'actual' else '推定重量'
            st.caption(f"乾麺 {snapshot['dry_weight_g']:g} g · {source} · {snapshot['nutrition_source']}")
            with st.expander('栄養と計算の内訳'):_show_result(session['calculation'])
            _diary_link(session, f"cooking_card_to_diary_{session['id']}")
    for template in templates:
        with st.container(border=True):
            st.subheader(template['name'])
            st.caption(f"{template['selected_dish']} · 基準乾麺 {template['reference_dry_g']:g} g")
            st.caption(template['source'])
            with st.expander('材料を確認'):
                for item in template['ingredients']:st.write(f"{item['name']} · {item['amount_g']:g} g")
