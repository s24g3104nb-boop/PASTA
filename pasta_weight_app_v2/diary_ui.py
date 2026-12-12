"""日記の下書きは画面を移動しても同じ接続中に再開できる。"""
from __future__ import annotations

import calendar
from copy import deepcopy
from datetime import date, datetime, time, timedelta, timezone
from io import BytesIO
from json import JSONDecodeError
import sqlite3
import uuid

import streamlit as st

from appearance import camera_colors
from browser_controls import receive_camera_photo
from photo_preview import render_preview_tools
from cooking_storage import list_cooking_sessions
from meal_diary import delete, entries, get, photo_path, save
from meal_photos import MealPhotoInputError, prepare_photo
from nutrition_state import PRODUCT_NUTRIENTS, standard_nutrition_used
from finished_recipe import standard_rows
from finished_recipe_ui import begin_recipe, render_finished_recipe, show_nutrients
from pasta_vision import image_to_rgb
from storage import DEFAULT_DB, list_measurements
from ui_shell import COOKING_RECORD, approximate_weight_label, dry_weight_label
from sheetless_area import ESTIMATOR as AREA_ESTIMATOR

from operation_logs import RECORDS, log_error
JST = timezone(timedelta(hours=9))
MEAL_TYPES = ['', '朝食', '昼食', '夕食', '間食', 'その他']
NUTRITION_LABELS = {
    'unknown': '未計算',
    'dry_only': '乾麺分のみ',
    'confirmed_amounts': '入力した材料と分量から計算',
    'template_estimate': 'レシピから計算した目安',
    'validated_image_ai': '検証済み写真AIによる推定',
}


def _drafts():
    if 'diary_drafts' not in st.session_state:
        st.session_state.diary_drafts = {}
    return st.session_state.diary_drafts


def _new_draft(*, day=None, measurement_id=None, cooking_session_id=None):
    now = datetime.now(JST)
    ident = uuid.uuid4().hex
    return {
        'id': ident, 'edit': False, 'dish_name': '', 'eaten_date': day or now.date(),
        'eaten_time': now.time().replace(second=0, microsecond=0, tzinfo=None),
        'time_known': True, 'meal_type': '', 'memo': '', 'photo_bytes': None,
        'photo_name': None, 'photo': None, 'remove_photo': False, 'photo_mode': 'アップロード',
        'measurement_id': measurement_id, 'cooking_session_id': cooking_session_id,
        'expected_updated_at': None, 'saved': False,
    }


def _activate(draft):
    _drafts()[draft['id']] = draft
    st.session_state.diary_active_draft = draft['id']
    st.session_state.diary_screen = 'editor'


def _route_diary():
    st.session_state.main_nav = '記録'
    st.session_state.record_kind = '食事日記'


def start_diary(measurement_id=None, cooking_session_id=None, day=None, confirmed_dish=None,
                *, from_cooking=False):
    """Navigation callback: resume an unsaved draft, or start a contextual meal."""
    drafts = _drafts()
    active = drafts.get(st.session_state.get('diary_active_draft'))
    return_id = st.session_state.pop('cooking_return_draft_id', None)
    returning = drafts.get(return_id) if from_cooking else None
    if returning and not returning['saved']:
        returning['measurement_id'] = measurement_id
        returning['cooking_session_id'] = cooking_session_id
        if cooking_session_id is not None:
            returning.pop('finished_recipe', None)
        # 前に選んだ料理の値で、戻ってきた下書きが上書きされるのを防ぐ。
        for field in ('measurement_id', 'cooking_session_id'):
            st.session_state.pop('meal_' + field + '_' + returning['id'], None)
        _activate(returning)
    elif measurement_id is not None or cooking_session_id is not None or day is not None:
        matching = next((d for d in drafts.values() if not d['saved'] and not d['edit']
                         and d['measurement_id'] == measurement_id
                         and d['cooking_session_id'] == cooking_session_id
                         and (day is None or d['eaten_date'] == day)), None)
        _activate(matching or _new_draft(day=day, measurement_id=measurement_id,
                                       cooking_session_id=cooking_session_id))
    elif active and not active['saved']:
        _activate(active)
    else:
        _activate(_new_draft())
    if confirmed_dish:
        from dish_classifier import DISH_NAMES
        draft = _drafts()[st.session_state.diary_active_draft]
        if not draft['dish_name'] or draft['dish_name'] in DISH_NAMES:
            draft['dish_name'] = confirmed_dish
            st.session_state.pop('meal_dish_name_'+draft['id'], None)
    _route_diary()


def _edit_entry(row):
    drafts = _drafts()
    current = drafts.get(row['id'])
    if current and current['edit'] and not current['saved']:
        _activate(current)
        return
    draft = _new_draft(day=date.fromisoformat(row['eaten_date']))
    draft.update({
        'id': row['id'], 'edit': True, 'dish_name': row['dish_name'],
        'eaten_time': time.fromisoformat(row['eaten_time']) if row['eaten_time'] else draft['eaten_time'],
        'time_known': bool(row['eaten_time']), 'meal_type': row.get('meal_type') or '',
        'memo': row['memo'], 'photo': row['photo'],
        'measurement_id': row.get('measurement_id'),
        'cooking_session_id': row.get('cooking_session_id'),
        'expected_updated_at': row['updated_at'],
    })
    calculation = (row['nutrition_snapshot'] or {}).get('calculation', {})
    recipe = deepcopy(calculation.get('recipe_input'))
    if recipe is not None:
        draft['finished_recipe'] = recipe
        draft['original_recipe'] = deepcopy(recipe)
        draft['original_measurement_id'] = draft['measurement_id']
        draft['original_measurement_snapshot'] = row['measurement_snapshot']
        draft['recipe_weight'] = calculation['dry_weight_g']
        draft['recipe_confirmed_basis'] = (draft['measurement_id'], draft['recipe_weight'],
                                          deepcopy(recipe['ingredients']))
    _activate(draft)


def open_diary_entry(ident):
    st.session_state.diary_detail_id = ident
    st.session_state.diary_screen = 'detail'
    _route_diary()


def _show_list():
    st.session_state.diary_screen = 'list'


def open_diary_list(view='写真付き一覧'):
    _show_list()
    _route_diary()
    st.session_state.diary_list_view = view
    st.session_state.diary_view = view


def _remember_diary_view():
    st.session_state.diary_list_view = st.session_state.diary_view


def _remember_field(draft_id, field, widget_key):
    draft = _drafts()[draft_id]
    draft[field] = st.session_state[widget_key]
    if field == 'dish_name' and draft[field] != getattr(draft.get('photo_suggestion'), 'name', None):
        draft['photo_name_confirmed'] = False


def _field(widget, label, draft, field, **kwargs):
    key = 'meal_' + field + '_' + draft['id']
    if key not in st.session_state:
        st.session_state[key] = draft[field]
    return widget(label, key=key, on_change=_remember_field,
                  args=(draft['id'], field, key), **kwargs)


def _apply_finished_recipe(draft, dish, measurements, *, keep_custom_name=False):
    previous_dish = draft.get('finished_recipe', {}).get('dish')
    try:
        begin_recipe(draft, dish, measurements)
    except ValueError as exc:
        draft['recipe_apply_error'] = str(exc)
        return
    if not keep_custom_name or not draft['dish_name'] or draft['dish_name'] == previous_dish:
        draft['dish_name'] = dish
        st.session_state['meal_dish_name_'+draft['id']] = dish
    draft['photo_name_confirmed'] = (
        (not keep_custom_name or 'manual_dish_choice' in draft)
        and draft['dish_name'] == dish == getattr(draft.get('photo_suggestion'), 'name', None))


def _reset_photo_analysis(draft):
    for field in ('photo_suggestion', 'photo_analyzed', 'photo_analysis_failed', 'photo_rgb'):
        draft.pop(field, None)
    draft['photo_name_confirmed'] = False
    st.session_state.pop('meal_dish_candidate_'+draft['id'], None)


def _upload_changed(draft_id, key):
    _set_uploaded_photo(_drafts()[draft_id], key, st.session_state.get(key))


def _set_uploaded_photo(draft, key, uploaded):
    if uploaded is None and draft.get('photo_input_key') != key:
        return
    if uploaded is not None:
        content = uploaded.getvalue()
        if content != draft['photo_bytes']:
            _reset_photo_analysis(draft)
        draft['photo_input_key'] = key
        draft['photo_bytes'] = content
        draft['photo_name'] = uploaded.name
        draft['remove_photo'] = False
    else:
        _reset_photo_analysis(draft)
        draft.pop('photo_input_key', None)
        draft['photo_bytes'] = draft['photo_name'] = None


def _clear_photo(draft_id):
    draft = _drafts()[draft_id]
    _reset_photo_analysis(draft)
    draft['photo_bytes'] = None
    draft['photo_name'] = None
    draft.pop('photo_input_key', None)
    draft['remove_photo'] = True
    draft['upload_generation'] = draft.get('upload_generation', 0) + 1


def _photo(row, db_path, *, preview=False):
    if row.get('photo'):
        try:
            path = photo_path(row['photo'], db_path)
            if path.is_file():
                st.image(str(path), width='stretch')
                return
        except (ValueError, OSError):
            log_error(RECORDS, '保存済み食事写真の読み込み 失敗')
        st.caption('写真を開けませんでした。写真を選び直して保存してください。' if preview
                   else '写真を開けませんでした。この食事の編集画面で写真を選び直せます。')
        return
    if not preview:
        st.markdown('<div class="pl-meal-placeholder" role="img" aria-label="料理写真なし">'
                    '<small>写真なし</small></div>', unsafe_allow_html=True)


def _show_measurement(snapshot):
    if not snapshot:
        return
    st.caption('使用した乾麺 · ' + str(snapshot.get('product_name') or '製品名なし'))
    estimated = snapshot.get('estimated_g')
    actual = snapshot.get('actual_g')
    if estimated is not None:
        if snapshot.get('estimator') == AREA_ESTIMATOR:
            st.write(f'記録した乾麺の重さ {approximate_weight_label(estimated)}（概算）')
        else:
            st.write(f'推定重量 {estimated:g} g')
    if actual is not None:
        st.write(f'実測重量 {actual:g} g')
    else:
        st.caption('はかりで測った重さは未登録です。')
    if snapshot.get('source_kind') == 'synthetic' or 'デモ' in str(snapshot.get('product_name', '')):
        st.warning('デモ用の乾麺の記録です。')


def _nutrition(row, *, detailed=False):
    status = row.get('nutrition_status', 'unknown')
    snapshot = row.get('nutrition_snapshot')
    label = NUTRITION_LABELS.get(status, '未計算')
    if not snapshot or status == 'unknown':
        st.caption('栄養：未計算')
        return
    kcal = snapshot.get('kcal')
    if kcal is None:
        st.caption('栄養：未計算')
        return
    if status == 'dry_only':
        st.write(f'乾麺分のみ　{kcal:.1f} kcal')
    else:
        st.write(f'食べた分　{kcal:.1f} kcal · {label}')
    if detailed:
        values = [(name, snapshot.get(key)) for name, key in
                  [('たんぱく質', 'protein_g'), ('脂質', 'fat_g'), ('炭水化物', 'carb_g')]]
        st.caption(' / '.join(f'{name} {value:.1f} g' for name, value in values if value is not None))
        if status == 'dry_only':
            if standard_nutrition_used(row.get('measurement_snapshot') or {}):
                st.caption('一般的な乾麺の成分値で計算した目安です。ソースや具材は含みません。')
            else:
                st.caption('ソースや具材は含みません。')
        calculation = snapshot.get('calculation', {})
        recipe = calculation.get('recipe_input')
        if recipe:
            if calculation['dry_weight_source'] == 'reference':
                st.caption(f"乾麺の参考重量 {calculation['dry_weight_g']:g} g")
            st.caption('材料と分量を確認済み' if recipe['ingredients_confirmed'] else '材料と分量は未確認')
            with st.expander('料理全体の栄養と材料'):
                show_nutrients('料理全体', calculation['total'])
                st.caption(calculation['dry_nutrition_source'])
                st.caption(calculation['recipe_source'])
                for item, origin in zip(calculation['ingredients'], calculation['ingredient_origins']):
                    basis = '標準レシピの参考値' if origin == 'standard_recipe' else '手入力'
                    st.write(f"{item['name']} · {item['amount_g']:g} g · {basis}")
        elif row.get('nutrition_source'):
            with st.expander('計算に使った記録'):
                st.caption(row['nutrition_source'])


def _go_cooking(draft):
    _activate(draft)
    st.session_state.cooking_return_draft_id = draft['id']
    st.session_state.cooking_source_measurement_id = draft.get('measurement_id')
    from dish_classifier import DISH_NAMES
    st.session_state['cooking_incoming_dish'] = draft['dish_name'] if draft['dish_name'] in DISH_NAMES else None
    st.session_state['cooking_classified_dish'] = draft['dish_name'] if draft.get('photo_name_confirmed') else None
    st.session_state.main_nav = '記録'
    st.session_state.record_kind = COOKING_RECORD
    st.session_state.cooking_section = '料理を作る'


def render_return_to_meal():
    draft = _drafts().get(st.session_state.get('cooking_return_draft_id'))
    if draft and not draft['saved']:
        def back():
            st.session_state.pop('cooking_return_draft_id', None)
            _activate(draft)
            _route_diary()
        st.button('日記の下書きに戻る', on_click=back, key='back_to_meal_draft')


def _link_options(draft, db_path):
    """Reuse saved source records, leaving all calculation and source rows unchanged."""
    admin = st.session_state.get('_app_admin')
    measurements = [r for r in list_measurements(db_path) if admin or r['source_kind'] != 'synthetic']
    sessions = [r for r in list_cooking_sessions(db_path) if admin or r['dry_snapshot'].get('source_kind') != 'synthetic']
    measurement_map = {r['id']: r for r in measurements}
    session_map = {r['id']: r for r in sessions}
    with st.expander('保存した乾麺や料理の記録を使う', expanded=bool(draft.get('measurement_id') or draft.get('cooking_session_id'))):
        options = [None] + list(measurement_map)
        if draft['measurement_id'] not in options:
            options.append(draft['measurement_id'])
        _field(st.selectbox, '乾麺の記録', draft, 'measurement_id', options=options, placeholder='乾麺の記録を選ぶ（任意）',
               format_func=lambda ident: '選ばない' if ident is None else
               (f"{measurement_map[ident]['product_name']} · {dry_weight_label(measurement_map[ident])} · #{ident}"
                if ident in measurement_map else f'保存済みの乾麺 #{ident}'))
        chosen = measurement_map.get(draft['measurement_id'])
        if chosen:
            _show_measurement(chosen)
        compatible = {ident: row for ident, row in session_map.items()
                      if draft['measurement_id'] is None or row['measurement_id'] == draft['measurement_id']}
        options = [None] + list(compatible)
        if draft['cooking_session_id'] not in options:
            # Keep the user's choice visible until they explicitly resolve a mismatched link.
            options.append(draft['cooking_session_id'])
        _field(st.selectbox, '保存した料理の栄養計算', draft, 'cooking_session_id', options=options, placeholder='料理の計算結果を選ぶ（任意）',
               format_func=lambda ident: '選ばない' if ident is None else
               (f"{session_map[ident]['selected_dish']} · 料理 #{ident}" if ident in session_map
                else f'保存済みの料理 #{ident}'))
        cooking = session_map.get(draft['cooking_session_id'])
        if cooking:
            if draft['measurement_id'] is not None and cooking['measurement_id'] != draft['measurement_id']:
                st.warning('乾麺の記録と料理の計算が一致していません。どちらかを選び直してください。')
            calculation = cooking['calculation']
            st.caption(f"料理全体の乾麺分 {calculation['dry']['kcal']:.1f} kcal + ソース・具材 {calculation['additional']['kcal']:.1f} kcal")
            _nutrition({'nutrition_status': calculation.get('nutrition_basis', 'confirmed_amounts'),
                        'nutrition_snapshot': calculation['portion']}, detailed=True)
        elif chosen:
            st.caption('この食事には乾麺分の栄養だけを記録します。' if all(chosen.get(k) is not None for k in PRODUCT_NUTRIENTS)
                       else 'この乾麺の栄養は未登録です。重さだけを日記に残せます。')
        else:
            st.caption('栄養を計算せずに日記に保存できます。')
        st.button('材料を入力して栄養を計算する', key='meal_open_cooking',
                  on_click=_go_cooking, args=(draft,), width='stretch')


def _draft_selector(*, exclude=None):
    drafts = [d for d in _drafts().values() if not d['saved'] and d['id'] != exclude and
              (d['dish_name'].strip() or d['photo_bytes'] is not None or d['memo']
               or d.get('finished_recipe') or d.get('manual_dish_choice') or d['measurement_id'])]
    if not drafts:
        return
    with st.expander('入力途中の記録'):
        for draft in drafts:
            label = draft['dish_name'].strip() or '料理名未入力'
            day = draft['eaten_date']
            st.button(f"{day.isoformat() if day else '日付未入力'} · {label}",
                      key='resume_' + draft['id'], on_click=_activate, args=(draft,), width='stretch')


def _render_meal_photo(draft, db_path):
    upload_key = f"meal_photo_{draft['id']}_{draft.get('upload_generation', 0)}"
    st.caption('明るい場所で、料理全体とソースの色が写るように撮ります。')
    camera_photo = receive_camera_photo(upload_key + '_camera', camera_colors())
    if camera_photo is not None:
        _set_uploaded_photo(draft, upload_key + '_camera', camera_photo)
    with st.expander('カメラや写真の選択画面が開かないとき', expanded=st.session_state.get('_app_admin', False)):
        st.file_uploader('別の方法で写真を選ぶ', type=['jpg', 'jpeg', 'png', 'webp'], key=upload_key,
                         on_change=_upload_changed, args=(draft['id'], upload_key))
    valid_photo = True
    rgb = None
    if draft['photo_bytes'] is not None:
        try:
            if 'photo_rgb' not in draft:
                prepared = prepare_photo(draft['photo_bytes'])
                draft['photo_rgb'] = image_to_rgb(BytesIO(prepared.content))
            rgb = draft['photo_rgb']
            with st.container(key='meal_photo_preview'):
                st.image(rgb, width='stretch')
            render_preview_tools(rgb, upload_key + '_preview')
        except MealPhotoInputError as exc:
            valid_photo = False
            st.error(str(exc))
        except (ValueError, OSError):
            valid_photo = False
            st.error('写真を読み込めませんでした。JPEG・PNG・WebPの写真を選び直してください。')
    elif draft['photo'] and not draft['remove_photo']:
        with st.container(key='meal_photo_preview'):
            _photo(draft, db_path, preview=True)
    if draft['photo_bytes'] is not None or (draft['photo'] and not draft['remove_photo']):
        st.button('写真を外す', key='meal_remove_photo', on_click=_clear_photo, args=(draft['id'],))

    return rgb, valid_photo


def _render_meal_dish(rgb, draft, db_path):
    from dish_vision_ui import render_dish_choice

    recipe = draft.get('finished_recipe')
    # 編集済みの分量は、利用者が別のレシピを選ぶまで保持する。
    can_apply_photo = rgb is not None and not draft['edit'] and draft['cooking_session_id'] is None and (
        not recipe or (not recipe['ingredients_confirmed'] and recipe['consumed_percent'] == 100
                       and recipe['ingredients'] == standard_rows(recipe['dish'], draft['recipe_weight'])))
    selected_dish = render_dish_choice(rgb, draft, prefer_photo=can_apply_photo)
    if selected_dish is None and can_apply_photo and recipe and 'manual_dish_choice' in draft:
        draft.pop('finished_recipe')
        draft['photo_name_confirmed'] = False
        recipe = None
    measurements = {}
    valid = True
    if selected_dish or draft.get('finished_recipe'):
        try:
            measurements = {row['id']: row for row in list_measurements(db_path)
                            if st.session_state.get('_app_admin') or row['source_kind'] != 'synthetic'}
            original = draft.get('original_measurement_snapshot')
            if original is not None:
                measurements[original['id']] = original
            if selected_dish and selected_dish != (recipe or {}).get('dish'):
                if can_apply_photo:
                    _apply_finished_recipe(draft, selected_dish, measurements, keep_custom_name=True)
                else:
                    if recipe:
                        st.caption('レシピを変更すると、入力した材料と分量が置き換わります。')
                    st.button('このレシピを使う', key='meal_use_recipe', width='stretch',
                              on_click=_apply_finished_recipe, args=(draft, selected_dish, measurements))
            error = draft.pop('recipe_apply_error', None)
            if error:
                st.warning(error)
        except (sqlite3.Error, OSError, ValueError):
            valid = False
            st.warning('乾麺の記録を開けませんでした。日記の一覧に戻り、下書きを開き直してください。')
    _field(st.text_input, '料理名', draft, 'dish_name', placeholder='例：トマトのパスタ', max_chars=120)
    return measurements, valid


def _render_meal_nutrition(draft, db_path, measurements, valid_measurements):
    if draft.get('finished_recipe'):
        if not valid_measurements:
            return False
        try:
            return render_finished_recipe(draft, measurements)
        except ValueError as exc:
            st.warning(str(exc))
            return False
    st.caption('栄養を計算するには、標準レシピを選ぶか、保存した記録を使ってください。')
    try:
        _link_options(draft, db_path)
    except (sqlite3.Error, OSError, ValueError):
        st.warning('関連する記録を読み込めません。もう一度お試しください。')
    return True


def _meal_date_label(day, meal_time):
    if not day:
        return '日付を入力してください。'
    return day.isoformat() + (f' · {meal_time.strftime("%H:%M")}' if meal_time else '')


def _render_meal_save(draft, db_path, valid_photo, valid_recipe):
    _field(st.date_input, '食べた日', draft, 'eaten_date', min_value=date(1900, 1, 1),
           max_value=date(2100, 12, 31), format='YYYY/MM/DD')
    _field(st.checkbox, '食べた時刻も記録する', draft, 'time_known')
    if draft['time_known']:
        _field(st.time_input, '食べた時刻（日本時間）', draft, 'eaten_time')
    with st.expander('食事の区分とメモ（任意）'):
        _field(st.selectbox, '食事の区分', draft, 'meal_type', options=MEAL_TYPES,
               format_func=lambda value: value or '指定しない')
        _field(st.text_area, 'メモ', draft, 'memo', max_chars=2000)
    dish_name = draft['dish_name'].strip()
    meal_time = draft['eaten_time'] if draft['time_known'] else None
    has_photo = draft['photo_bytes'] is not None or (draft['photo'] and not draft['remove_photo'])
    with st.container(border=True, key='meal_save_review'):
        st.caption('保存する内容')
        st.text(dish_name or '料理名を入力してください。')
        photo_status = '写真あり' if has_photo else '写真なし'
        st.caption(f"{_meal_date_label(draft['eaten_date'], meal_time)} · {photo_status}")
    if st.button('日記に保存する', key='meal_save', type='primary', width='stretch',
                 disabled=not (dish_name and draft['eaten_date'] and valid_photo and valid_recipe)):
        try:
            recipe = draft.get('finished_recipe')
            if draft.get('original_recipe') == recipe and draft.get('original_measurement_id') == draft['measurement_id']:
                recipe = None
            with st.spinner('日記に保存しています…'):
                saved = save(draft['id'], draft['eaten_date'], meal_time,
                             dish_name, draft['memo'], draft['photo_bytes'], db_path,
                             meal_type=draft['meal_type'], measurement_id=draft['measurement_id'],
                             cooking_session_id=draft['cooking_session_id'], edit=draft['edit'],
                             expected_updated_at=draft['expected_updated_at'], remove_photo=draft['remove_photo'],
                             finished_recipe=recipe)
            draft['saved'] = True
            draft['expected_updated_at'] = saved['updated_at']
            st.session_state.diary_notice = '日記に保存しました。'
            st.session_state.diary_detail_id = saved['id']
            st.session_state.diary_screen = 'detail'
            st.rerun()
        except JSONDecodeError:
            st.error('選んだ記録を読み込めませんでした。使う乾麺や料理の記録を選び直してください。')
        except ValueError as exc:
            st.error(str(exc))
        except (sqlite3.Error, OSError):
            st.error('日記に保存できませんでした。下書きは残っています。もう一度「日記に保存する」を押してください。')


def _render_editor(db_path):
    draft = _drafts().get(st.session_state.get('diary_active_draft'))
    if not draft:
        _activate(_new_draft())
        draft = _drafts()[st.session_state.diary_active_draft]
    st.button('日記の一覧に戻る', key='meal_editor_back', on_click=_show_list)
    st.subheader('食事の記録を編集する' if draft['edit'] else '食事を記録する')
    _draft_selector(exclude=draft['id'])
    if draft['saved']:
        st.success('日記に保存しました。')
        st.button('保存した記録を見る', key='meal_view_saved', type='primary',
                  on_click=open_diary_entry, args=(draft['id'],), width='stretch')
        st.button('別の食事を記録する', key='meal_start_another', on_click=start_diary, width='stretch')
        return
    with st.container(border=True, key='meal_step_photo'):
        st.subheader('料理の写真（任意）')
        rgb, valid_photo = _render_meal_photo(draft, db_path)
    with st.container(border=True, key='meal_step_dish'):
        st.subheader('料理名とレシピ')
        measurements, valid_measurements = _render_meal_dish(rgb, draft, db_path)
    with st.container(border=True, key='meal_step_nutrition'):
        st.subheader('材料と栄養')
        valid_recipe = _render_meal_nutrition(draft, db_path, measurements, valid_measurements)
    with st.container(border=True, key='meal_step_save'):
        st.subheader('食べた日時')
        _render_meal_save(draft, db_path, valid_photo, valid_recipe)


def _render_detail(rows, db_path):
    row = next((r for r in rows if r['id'] == st.session_state.get('diary_detail_id')), None)
    st.button('日記の一覧に戻る', key='meal_detail_back', on_click=_show_list)
    if row is None:
        st.info('この記録が見つかりません。日記の一覧から選び直してください。')
        return
    notice = st.session_state.pop('diary_notice', None)
    if notice:
        st.success(notice)
    with st.container(border=True, key='diary_detail'):
        _photo(row, db_path)
        st.subheader(row['dish_name'])
        st.write(row['eaten_date'] + (' ' + row['eaten_time'][:5] + '（日本時間）' if row['eaten_time'] else ''))
        if row.get('meal_type'):
            st.caption(row['meal_type'])
        if row['memo']:
            st.write(row['memo'])
        _show_measurement(row.get('measurement_snapshot'))
        _nutrition(row, detailed=True)
        if row.get('source_kind') == 'synthetic' and not row.get('measurement_snapshot'):
            st.warning('デモ用の記録です。')
    st.button('記録を編集する', key='meal_edit', on_click=_edit_entry, args=(row,), width='stretch')
    recipe = (row.get('nutrition_snapshot') or {}).get('calculation', {}).get('recipe_input')
    st.button('栄養計算を追加・変更する', key='meal_detail_cooking', width='stretch',
              on_click=_edit_entry if recipe else _detail_to_cooking, args=(row,))
    st.button('別の食事を記録する', key='meal_detail_new', on_click=start_diary, width='stretch')
    with st.expander('この記録を削除する', expanded=bool(st.session_state.get('meal_delete_confirm_' + row['id'], False))):
        confirmed = st.checkbox('この食事記録を一覧から削除する', key='meal_delete_confirm_' + row['id'])
        st.caption('乾麺の測定履歴と料理の栄養計算は残ります。')
        if st.button('日記から削除する', key='meal_delete', disabled=not confirmed):
            try:
                delete(row['id'], db_path, expected_updated_at=row['updated_at'])
                _drafts().pop(row['id'], None)
                st.session_state.diary_notice = '日記から削除しました。'
                _show_list()
                st.rerun()
            except ValueError as exc:
                st.error(str(exc))
            except (sqlite3.Error, OSError):
                st.error('削除できませんでした。記録は残っています。もう一度お試しください。')


def _select_day(day):
    st.session_state.diary_day = day


def _shift_month(delta):
    month = st.session_state.get('diary_month_value', datetime.now(JST).date()).replace(day=1)
    absolute = month.year * 12 + month.month - 1 + delta
    st.session_state.diary_month_value = date(absolute // 12, absolute % 12 + 1, 1)
    st.session_state.diary_day = st.session_state.diary_month_value
    st.session_state.pop('diary_month', None)


def _month_changed():
    selected = st.session_state.diary_month
    st.session_state.diary_month_value = selected.replace(day=1)
    day = st.session_state.get('diary_day')
    if day is None or (day.year, day.month) != (selected.year, selected.month):
        st.session_state.diary_day = selected


def _calendar(rows):
    now = datetime.now(JST).date()
    month = st.session_state.setdefault('diary_month_value', now.replace(day=1))
    st.session_state.setdefault('diary_day', now)
    with st.container(key='diary_calendar'):
        left, right = st.columns(2)
        left.button('前の月', key='diary_previous_month', on_click=_shift_month, args=(-1,), width='stretch')
        right.button('次の月', key='diary_next_month', on_click=_shift_month, args=(1,), width='stretch')
        st.date_input('表示する月', value=month, key='diary_month', format='YYYY/MM/DD',
                      on_change=_month_changed, min_value=date(1900, 1, 1), max_value=date(2100, 12, 31))
        st.caption(f'{month.year}年{month.month}月　• は食事を記録した日です。')
        for column, weekday in zip(st.columns(7), ['月', '火', '水', '木', '金', '土', '日']):
            column.markdown(f'**{weekday}**')
        counts = {}
        for row in rows:
            counts[row['eaten_date']] = counts.get(row['eaten_date'], 0) + 1
        for week in calendar.Calendar().monthdatescalendar(month.year, month.month):
            for column, day in zip(st.columns(7), week):
                count = counts.get(day.isoformat(), 0)
                column.button(str(day.day) + (' •' if count else ''),
                              key='diary_day_' + day.isoformat(), help=f'{day.isoformat()} · {count}件',
                              on_click=_select_day, args=(day,), width='stretch',
                              type='primary' if day == st.session_state.diary_day else 'secondary',
                              disabled=day.month != month.month)
    selected = st.session_state.diary_day
    st.subheader(f'{selected.year}年{selected.month}月{selected.day}日')
    st.button('この日に食事を記録する', key='diary_add_selected_day', on_click=start_diary,
              kwargs={'day': selected}, width='stretch')
    return selected


def _filter_changed(key):
    st.session_state.setdefault('diary_filters', {})[key] = st.session_state['diary_filter_' + key]


def _render_list(rows, db_path):
    notice = st.session_state.pop('diary_notice', None)
    if notice:
        st.success(notice)
    st.button('食事を記録する', key='diary_add', type='primary', width='stretch', on_click=start_diary)
    _draft_selector()
    st.session_state.setdefault('diary_view', st.session_state.get('diary_list_view', '写真付き一覧'))
    view = st.radio('記録の表示', ['写真付き一覧', 'カレンダー'], key='diary_view', horizontal=True,
                    on_change=_remember_diary_view)
    selected = _calendar(rows) if view == 'カレンダー' else None
    now = datetime.now(JST).date()
    oldest = min((date.fromisoformat(r['eaten_date']) for r in rows), default=now)
    newest = max((date.fromisoformat(r['eaten_date']) for r in rows), default=now)
    filters = st.session_state.setdefault('diary_filters', {'query': '', 'start': min(oldest, now), 'end': max(newest, now)})
    st.text_input('料理名で検索', value=filters['query'], key='diary_filter_query',
                  on_change=_filter_changed, args=('query',))
    with st.expander('期間で絞り込む', expanded=bool(filters['start'] > oldest or filters['end'] < newest)):
        columns = st.columns(2)
        columns[0].date_input('開始日', value=filters['start'], key='diary_filter_start',
                              on_change=_filter_changed, args=('start',), min_value=date(1900, 1, 1), max_value=date(2100, 12, 31))
        columns[1].date_input('終了日', value=filters['end'], key='diary_filter_end',
                              on_change=_filter_changed, args=('end',), min_value=date(1900, 1, 1), max_value=date(2100, 12, 31))
        if st.button('絞り込みを解除する', key='diary_reset_filters'):
            st.session_state.diary_filters = {'query': '', 'start': min(oldest, now), 'end': max(newest, now)}
            for key in ('query', 'start', 'end'):
                st.session_state.pop('diary_filter_' + key, None)
            st.rerun()
    if filters['start'] > filters['end']:
        st.warning('終了日には、開始日と同じ日か、それより後の日を選んでください。')
        return
    shown = [r for r in rows if filters['start'].isoformat() <= r['eaten_date'] <= filters['end'].isoformat()
             and filters['query'].strip().casefold() in r['dish_name'].casefold()
             and (selected is None or r['eaten_date'] == selected.isoformat())]
    if shown:
        st.caption(f'食事の記録 {len(shown)}件')
    elif not rows:
        st.info('最初の食事を記録すると、ここに表示されます。')
    elif selected and not any(r['eaten_date'] == selected.isoformat() for r in rows):
        st.info('この日の記録はまだありません。')
    else:
        st.info('該当する記録は0件です。料理名や期間を変えてみてください。')
    # 写真を一度に読み込みすぎないよう、日付順に12件ずつ表示する。
    pages = max(1, (len(shown) + 11) // 12)
    page = st.selectbox('表示ページ', range(1, pages + 1), key='diary_list_page') if pages > 1 else 1
    with st.container(key='diary_list'):
        for row in shown[(page - 1) * 12:page * 12]:
            with st.container(border=True):
                _photo(row, db_path)
                st.subheader(row['dish_name'])
                st.caption(row['eaten_date'] + (' ' + row['eaten_time'][:5] if row['eaten_time'] else '')
                           + (' · ' + row['meal_type'] if row.get('meal_type') else ''))
                _nutrition(row)
                st.button('この食事を見る', key='meal_detail_' + row['id'],
                          on_click=open_diary_entry, args=(row['id'],), width='stretch')


def render_diary(db_path=DEFAULT_DB):
    st.title('パスタ日記')
    try:
        rows = [row for row in entries(db_path) if st.session_state.get('_app_admin') or row['source_kind'] != 'synthetic']
    except (sqlite3.Error, OSError, ValueError):
        st.error('日記を読み込めませんでした。下書きは残っています。「もう一度読み込む」を押してください。')
        if st.button('もう一度読み込む', key='diary_retry'):
            st.rerun()
        return
    screen = st.session_state.get('diary_screen', 'list')
    if screen == 'editor':
        _render_editor(db_path)
    elif screen == 'detail':
        _render_detail(rows, db_path)
    else:
        _render_list(rows, db_path)


def _detail_to_cooking(row):
    _edit_entry(row)
    _go_cooking(_drafts()[st.session_state.diary_active_draft])
