"""乾麺の履歴と利用者が確認した材料から料理の栄養を計算する。"""
from __future__ import annotations

from dataclasses import asdict, dataclass
import math
from typing import Mapping, Sequence

if __package__:
    from .operation_logs import NUTRITION, logged_operation
    from .nutrition_state import STANDARD_NUTRITION_NOTE, standard_nutrition_used
else:
    from operation_logs import NUTRITION, logged_operation
    from nutrition_state import STANDARD_NUTRITION_NOTE, standard_nutrition_used


NUTRIENT_KEYS = ('kcal', 'protein_g', 'fat_g', 'carb_g')
NUTRIENT_LABELS = ('カロリー', 'たんぱく質', '脂質', '炭水化物')


def nonnegative(value, label: str) -> float:
    if isinstance(value, bool):
        raise ValueError(f'{label}には数値を入力してください。')
    try:
        number = float(value)
    except (TypeError, ValueError):
        raise ValueError(f'{label}に数値を入力してください。') from None
    if not math.isfinite(number) or number < 0:
        raise ValueError(f'{label}には0以上の数値を入力してください。')
    return number


@dataclass(frozen=True)
class Ingredient:
    name: str
    amount_g: float
    kcal_100: float
    protein_100: float
    fat_100: float
    carb_100: float

    def validated(self) -> 'Ingredient':
        if not isinstance(self.name, str) or not self.name.strip():
            raise ValueError('材料名を入力してください。')
        return Ingredient(self.name.strip(), **{
            key: nonnegative(getattr(self, key), f'「{self.name}」の{label}')
            for key, label in zip(('amount_g', 'kcal_100', 'protein_100', 'fat_100', 'carb_100'),
                                  ('使った量', *NUTRIENT_LABELS))
        })

    def nutrition(self) -> dict[str, float]:
        item = self.validated()
        scale = item.amount_g / 100
        return dict(zip(NUTRIENT_KEYS, (item.kcal_100 * scale, item.protein_100 * scale,
                                       item.fat_100 * scale, item.carb_100 * scale)))


def dry_snapshot(record: Mapping) -> dict:
    """保存済みの栄養値を固定し、実測がある場合は重量比で補正する。"""
    actual = record.get('actual_g')
    manual = record.get('estimator') == 'manual_weight' and record.get('estimated_g') is None
    estimated = None if manual else nonnegative(record.get('estimated_g'), '保存された推定重量')
    if not manual and estimated <= 0:
        raise ValueError('乾麺の推定重量が0 gのため計算できません。別の乾麺の記録を選んでください。')
    weight = estimated if actual is None else nonnegative(actual, '保存された実測重量')
    if weight is None or weight <= 0:
        raise ValueError('乾麺の重さが0 gより大きい記録を選んでください。')
    product_keys = ('kcal_100', 'protein_100', 'fat_100', 'carb_100')
    if all(record.get(key) is not None for key in product_keys):
        nutrition = {key: nonnegative(record[source], f'乾麺の{label}') * weight / 100
                     for key, source, label in zip(NUTRIENT_KEYS, product_keys, NUTRIENT_LABELS)}
        nutrition_source = (STANDARD_NUTRITION_NOTE if standard_nutrition_used(record)
                            else '計測時に保存した製品の100g栄養値')
    else:
        if any(record.get(key) is None for key in NUTRIENT_KEYS):
            raise ValueError('この乾麺は栄養未計算です。栄養を計算するには別の記録を選んでください。重さだけでも日記に残せます。')
        nutrition = {key: nonnegative(record.get(key), f'乾麺の{label}') * weight / (weight if manual else estimated)
                     for key, label in zip(NUTRIENT_KEYS, NUTRIENT_LABELS)}
        nutrition_source = '旧履歴の保存済み乾麺栄養値を重量比で補正（丸め誤差あり）'
    if not all(math.isfinite(v) for v in nutrition.values()):
        raise ValueError('乾麺の栄養を計算できませんでした。乾麺の重さと栄養表示を確認してください。')
    return {'measurement_id': record['id'], 'product_name': record['product_name'],
            'dry_weight_g': weight, 'weight_source': 'actual' if actual is not None else 'estimated',
            'nutrition': nutrition, 'source_kind': record.get('source_kind', 'unknown'),
            'nutrition_source': nutrition_source}


@logged_operation(NUTRITION, '材料と取り分けの栄養計算')
def calculate_meal(snapshot: Mapping, ingredients: Sequence[Ingredient], *,
                   servings: int | None = None, consumed_fraction: float | None = None,
                   nutrition_basis: str = 'confirmed_amounts') -> dict:
    if nutrition_basis not in ('confirmed_amounts', 'template_estimate'):
        raise ValueError('栄養計算の根拠が不正です。')
    if (servings is None) == (consumed_fraction is None):
        raise ValueError('等分人数か食べる割合のどちらか一方を指定してください。')
    if servings is not None:
        if isinstance(servings, bool) or not isinstance(servings, int) or servings < 1:
            raise ValueError('人数は1以上の整数で指定してください。')
        fraction = 1 / servings
    else:
        fraction = nonnegative(consumed_fraction, '食べる割合')
        if fraction <= 0 or fraction > 1:
            raise ValueError('食べる割合は0より大きく1以下にしてください。')
    dry = {key: nonnegative(snapshot['nutrition'].get(key), f'乾麺の{label}')
           for key, label in zip(NUTRIENT_KEYS, NUTRIENT_LABELS)}
    validated = [item.validated() for item in ingredients]
    try:
        additional = {key: math.fsum(item.nutrition()[key] for item in validated)
                      for key in NUTRIENT_KEYS}
    except OverflowError:
        raise ValueError('材料の栄養を計算できませんでした。使った量と栄養表示を確認してください。') from None
    total = {key: dry[key] + additional[key] for key in NUTRIENT_KEYS}
    if not all(math.isfinite(v) for v in total.values()):
        raise ValueError('合計を計算できませんでした。分量と栄養表示を確認してください。')
    return {'dry': dry, 'additional': additional, 'total': total,
            'portion': {key: value * fraction for key, value in total.items()},
            'servings': servings, 'consumed_fraction': fraction,
            'nutrition_basis': nutrition_basis,
            'ingredients': [asdict(item) for item in validated],
            'assumptions': '利用者が入力・確認した全材料と使用量に基づく計算。写真から材料量は分かりません。'}


def template_ingredients(template: Mapping, dry_weight_g: float) -> list[Ingredient]:
    """利用者のレシピを乾麺重量比で仮入力する。実際の使用量ではない。"""
    reference = nonnegative(template['reference_dry_g'], 'レシピの乾麺の重さ')
    weight = nonnegative(dry_weight_g, '今回使った乾麺の重さ')
    if reference <= 0 or weight <= 0:
        raise ValueError('乾麺の重さは0 gより大きい値を入力してください。')
    result = []
    for row in template['ingredients']:
        item = Ingredient(**row).validated()
        values = asdict(item)
        values['amount_g'] *= weight / reference
        result.append(Ingredient(**values).validated())
    return result
