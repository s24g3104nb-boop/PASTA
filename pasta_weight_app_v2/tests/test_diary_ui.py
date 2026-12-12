"""End-to-end Streamlit state test with a separate process/database."""
import os
from pathlib import Path
import subprocess
import sys


def test_diary_capture_draft_failure_calendar_edit_delete(tmp_path):
    script=r'''
from streamlit.testing.v1 import AppTest
import sys,sqlite3
from datetime import date
sys.path.insert(0,'pasta_weight_app_v2')
from storage import DEFAULT_DB,list_measurements
from meal_diary import entries
at=AppTest.from_string("import sys; from pathlib import Path; sys.path.insert(0, str(Path.cwd()/'pasta_weight_app_v2')); from app_runtime import render_application; render_application(admin=True)", default_timeout=20).run()
assert not at.exception
at.button(key='home_demo').click().run()
at.button(key='analyze_photo').click().run()
at.checkbox(key='actual_known').check().run()
at.number_input(key='actual_weight').set_value(40.).run()
at.button(key='measurement_save').click().run()
assert len(list_measurements())==1 and at.button(key='measurement_save').disabled
at.button(key='measurement_to_diary').click().run()
assert not at.exception
name=next(w for w in at.text_input if w.label=='料理名');name.set_value('カルボナーラ').run()
day=next(w for w in at.date_input if w.label=='食べた日');day.set_value(date(2020,1,2)).run()
at.radio(key='main_nav').set_value('ホーム').run()
at.button(key='home_meal').click().run()
assert next(w for w in at.text_input if w.label=='料理名').value=='カルボナーラ'
assert next(w for w in at.date_input if w.label=='食べた日').value==date(2020,1,2)
with sqlite3.connect(DEFAULT_DB) as c:c.execute("CREATE TRIGGER reject_meal BEFORE INSERT ON meal_entries BEGIN SELECT RAISE(ABORT,'test failure'); END")
at.button(key='meal_save').click().run()
assert at.error and not entries()
assert next(w for w in at.text_input if w.label=='料理名').value=='カルボナーラ'
with sqlite3.connect(DEFAULT_DB) as c:c.execute('DROP TRIGGER reject_meal')
at.button(key='meal_save').click().run()
assert not at.exception and len(entries())==1
row=entries()[0]
assert row['measurement_snapshot']['actual_g']==40 and row['measurement_snapshot']['estimated_g']==12
assert row['nutrition_status']=='dry_only'
at.button(key='meal_edit').click().run()
next(w for w in at.text_input if w.label=='料理名').set_value('編集後').run()
at.button(key='meal_save').click().run()
assert entries()[0]['dish_name']=='編集後'
at.button(key='meal_detail_cooking').click().run()
assert not at.exception
mid=row['measurement_id']
at.checkbox(key=f'cooking_batch_{mid}').check().run()
at.checkbox(key=f'cooking_complete_{mid}').check().run()
at.button(key=f'cooking_save_{mid}').click().run()
assert not at.exception
at.button(key='cooking_saved_to_diary').click().run()
assert next(w for w in at.text_input if w.label=='料理名').value=='編集後'
at.button(key='meal_save').click().run()
assert entries()[0]['cooking_session_id'] is not None
assert entries()[0]['nutrition_status']=='confirmed_amounts'
at.button(key='meal_detail_back').click().run()
at.text_input(key='diary_filter_query').set_value('なし').run()
assert any('該当する記録は0件です' in x.value for x in at.info)
at.text_input(key='diary_filter_query').set_value('').run()
at.radio(key='diary_view').set_value('カレンダー').run()
assert at.button(key='diary_add_selected_day')
at.radio(key='diary_view').set_value('写真付き一覧').run()
at.button(key='meal_detail_'+row['id']).click().run()
at.checkbox(key='meal_delete_confirm_'+row['id']).check().run()
at.button(key='meal_delete').click().run()
assert not at.exception and not entries() and len(list_measurements())==1
at.button(key='diary_add').click().run()
next(w for w in at.text_input if w.label=='料理名').set_value('測定なし').run()
at.button(key='meal_save').click().run()
assert not at.exception and entries()[0]['nutrition_status']=='unknown'
'''
    result=subprocess.run([sys.executable,'-c',script],cwd=Path(__file__).resolve().parents[2],
       env=dict(os.environ,PASTA_DATA_DIR=str(tmp_path/'data')),capture_output=True,text=True,timeout=90)
    assert result.returncode==0,result.stdout+result.stderr


def test_finished_recipe_manual_edit_portion_and_calendar(tmp_path):
    script = r'''
from datetime import datetime
import sys
sys.path.insert(0,'pasta_weight_app_v2')
from streamlit.testing.v1 import AppTest
from meal_diary import entries
from diary_ui import JST
at=AppTest.from_string("from app_runtime import render_application; render_application(admin=False)", default_timeout=20).run()
at.button(key='home_meal').click().run()
select=lambda label: next(w for w in at.selectbox if w.label==label)
number=lambda label: next(w for w in at.number_input if w.label==label)
caption=lambda text: any(text in w.value for w in at.caption)
select('標準レシピ（任意）').set_value('カルボナーラ').run()
at.button(key='meal_use_recipe').click().run()
assert not at.exception and number('乾麺の参考重量（g）').value==80
assert next(w for w in at.text_input if w.label=='料理名').value=='カルボナーラ'
assert caption('80 gは標準レシピで使う乾麺の目安')
number('乾麺の参考重量（g）').set_value(100).run()
number('食べた割合（%）').set_value(50).run()
next(w for w in at.checkbox if w.label=='実際に使った材料と分量を確認しました').check().run()
assert any('料理全体' in w.value and '638.3 kcal' in w.value for w in at.markdown)
assert any('食べた分' in w.value and '319.' in w.value for w in at.markdown)
assert next(w for w in at.text_input if w.label=='料理名').value=='カルボナーラ'
at.button(key='meal_save').click().run()
assert not at.exception and len(entries())==1
row=entries()[0]
assert row['dish_name']=='カルボナーラ' and row['measurement_id'] is None
assert row['nutrition_snapshot']['calculation']['recipe_input']['ingredients_confirmed']
assert abs(row['nutrition_snapshot']['kcal']-319.15)<1e-6
at.button(key='meal_detail_cooking').click().run()
assert not at.exception and number('食べた割合（%）').value==50
assert next(w for w in at.checkbox if w.label=='実際に使った材料と分量を確認しました').value
number('食べた割合（%）').set_value(25).run()
at.button(key='meal_save').click().run()
assert not at.exception and len(entries())==1 and abs(entries()[0]['nutrition_snapshot']['kcal']-159.575)<1e-6
at.button(key='meal_detail_back').click().run()
at.radio(key='diary_view').set_value('カレンダー').run()
day=datetime.now(JST).date().isoformat()
assert '•' in at.button(key='diary_day_'+day).label
'''
    result = subprocess.run([sys.executable, '-c', script], cwd=Path(__file__).resolve().parents[2],
                           env=dict(os.environ, PASTA_DATA_DIR=str(tmp_path/'data')),
                           capture_output=True, text=True, timeout=90)
    assert result.returncode == 0, result.stdout + result.stderr


def test_photo_recipe_applies_top_candidate_and_reranks_replacement(tmp_path):
    script = r'''
from io import BytesIO
import sys

from PIL import Image, ImageDraw
from streamlit.testing.v1 import AppTest

sys.path.insert(0, 'pasta_weight_app_v2')
import dish_vision_ui

calls = []
suggest = dish_vision_ui.suggest_dish_from_color

def counted_suggestion(rgb):
    calls.append(tuple(rgb[rgb.shape[0] // 2, rgb.shape[1] // 2]))
    return suggest(rgb)

def field(elements, label):
    return next(item for item in elements if item.label == label)

def upload(color):
    buffer = BytesIO()
    image = Image.new('RGB', (72, 48), '#ececea')
    ImageDraw.Draw(image).ellipse((10, 6, 61, 41), fill=color)
    image.save(buffer, format='PNG')
    # Reusing a misleading name verifies that the image bytes drive selection.
    at.file_uploader[0].upload('カルボナーラ.png', buffer.getvalue(), 'image/png').run()

def check_recipe(name, title=None):
    assert not at.exception and not at.error
    assert field(at.selectbox, '標準レシピ（任意）').value == name
    assert field(at.text_input, '料理名').value == (title or name)
    assert any(f'{name}の標準レシピ' in notice.value for notice in at.caption)
    if title and title != name:
        assert any('料理名を変えても' in notice.value for notice in at.caption)
    assert any('料理全体' in notice.value for notice in at.markdown)

dish_vision_ui.suggest_dish_from_color = counted_suggestion
at = AppTest.from_file('pasta_weight_app_v2/app.py', default_timeout=20).run()
at.button(key='home_meal').click().run()
assert field(at.selectbox, '標準レシピ（任意）').value is None
assert not calls
upload('#c83a34')
check_recipe('トマトパスタ')
assert any(notice.value == '写真の色から見ると、トマトパスタに近そうです。' for notice in at.info)
assert len(calls) == 1
field(at.selectbox, '標準レシピ（任意）').set_value('カルボナーラ').run()
check_recipe('カルボナーラ')
at.run()
check_recipe('カルボナーラ')
assert len(calls) == 1
field(at.text_input, '料理名').set_value('夕食のパスタ').run()
assert len(calls) == 1
upload('#477a32')
assert any(notice.value == '写真の色から見ると、ジェノベーゼに近そうです。' for notice in at.info)
check_recipe('カルボナーラ', '夕食のパスタ')
assert len(calls) == 2 and calls[0] != calls[1]
upload('#a0a0a0')
check_recipe('カルボナーラ', '夕食のパスタ')
assert len(calls) == 3
field(at.selectbox, '標準レシピ（任意）').select_index(0).run()
at.run()
assert field(at.selectbox, '標準レシピ（任意）').value is None
assert field(at.text_input, '料理名').value == '夕食のパスタ'
assert not any('の標準レシピ' in notice.value for notice in at.caption)
'''
    env = dict(os.environ, PASTA_DATA_DIR=str(tmp_path/'data'))
    env.pop('PASTA_OPENCLIP_CHECKPOINT', None)
    result = subprocess.run([sys.executable, '-c', script], cwd=Path(__file__).resolve().parents[2],
                            env=env, capture_output=True, text=True, timeout=60)
    assert result.returncode == 0, result.stdout + result.stderr


def test_meal_steps_preserve_photo_and_manual_selection_until_save(tmp_path):
    script = r'''
from io import BytesIO
import sys
from PIL import Image
from streamlit.testing.v1 import AppTest

sys.path.insert(0, 'pasta_weight_app_v2')
from meal_diary import entries, photo_path

def photo(color):
    image = BytesIO()
    Image.new('RGB', (32, 24), color).save(image, format='PNG')
    return image.getvalue()

def field(elements, label):
    return next(item for item in elements if item.label == label)

at = AppTest.from_file('pasta_weight_app_v2/app.py', default_timeout=20).run()
at.button(key='home_meal').click().run()
sections = ['料理の写真（任意）', '料理名とレシピ', '材料と栄養', '食べた日時']
assert [heading.value for heading in at.subheader if heading.value in sections] == sections
assert at.button(key='meal_save').disabled
at.file_uploader[0].upload('first.png', photo('red'), 'image/png').run()
field(at.selectbox, '標準レシピ（任意）').set_value('ジェノベーゼ').run()
field(at.number_input, '乾麺の参考重量（g）').set_value(95).run()
field(at.checkbox, '実際に使った材料と分量を確認しました').check().run()
field(at.text_input, '料理名').set_value('夕食のパスタ').run()
day = field(at.date_input, '食べた日').value
field(at.date_input, '食べた日').set_value(None).run()
assert at.button(key='meal_save').disabled
assert any('日付を入力してください' in notice.value for notice in at.caption)
field(at.date_input, '食べた日').set_value(day).run()
at.radio(key='main_nav').set_value('ホーム').run()
at.button(key='home_calendar').click().run()
assert at.radio(key='diary_view').value == 'カレンダー'
assert at.button(key='diary_add_selected_day')
resume = next(button for button in at.button if button.key and button.key.startswith('resume_'))
resume.click().run()
assert field(at.selectbox, '標準レシピ（任意）').value == 'ジェノベーゼ'
assert field(at.text_input, '料理名').value == '夕食のパスタ'
assert at.button(key='meal_remove_photo')
at.file_uploader[0].upload('replacement.png', photo('firebrick'), 'image/png').run()
field(at.selectbox, '標準レシピ（任意）').set_value('トマトパスタ').run()
assert at.button(key='meal_use_recipe')
assert field(at.number_input, '乾麺の参考重量（g）').value == 95
assert field(at.checkbox, '実際に使った材料と分量を確認しました').value
assert field(at.text_input, '料理名').value == '夕食のパスタ'
at.button(key='meal_save').click().run()
assert not at.exception
assert any('日記に保存しました' in notice.value for notice in at.success)
row, = entries()
recipe = row['nutrition_snapshot']['calculation']['recipe_input']
assert recipe['dish'] == 'ジェノベーゼ' and recipe['ingredients_confirmed']
with Image.open(photo_path(row['photo'])) as saved_photo:
    assert saved_photo.getpixel((0, 0)) == (178, 34, 34)

at.button(key='meal_detail_back').click().run()
assert at.radio(key='diary_view').value == 'カレンダー'
fresh = AppTest.from_file('pasta_weight_app_v2/app.py', default_timeout=20).run()
fresh.button(key='home_history').click().run()
assert fresh.radio(key='diary_view').value == '写真付き一覧'
assert any(heading.value == '夕食のパスタ' for heading in fresh.subheader)
assert len(entries()) == 1
'''
    env = dict(os.environ, PASTA_DATA_DIR=str(tmp_path/'data'))
    env.pop('PASTA_OPENCLIP_CHECKPOINT', None)
    result = subprocess.run([sys.executable, '-c', script], cwd=Path(__file__).resolve().parents[2],
                            env=env, capture_output=True, text=True, timeout=60)
    assert result.returncode == 0, result.stdout + result.stderr
