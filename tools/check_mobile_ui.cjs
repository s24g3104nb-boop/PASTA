/* Isolated CG-only Chromium acceptance test. No private database/photos are read. */
const {chromium}=require('playwright');
const {randomBytes}=require('node:crypto');
const {spawn,execFileSync}=require('child_process');
const fs=require('fs'),path=require('path'),os=require('os');
const root=path.resolve(__dirname,'..');
const work=process.env.PASTA_UI_ARTIFACTS||fs.mkdtempSync(path.join(os.tmpdir(),'pasta-diary-ui-'));
fs.mkdirSync(work,{recursive:true});
const python=process.env.PASTA_PYTHON||path.join(root,'.venv/bin/python');
const db=path.join(work,'data/measurements.sqlite3');
const port=process.env.PASTA_UI_PORT||'8523';
const adminPassword=randomBytes(18).toString('hex');
execFileSync(python,['-c','from storage import init_db, save_product\ninit_db()\nsave_product("未校正の合成テスト用製品", 0, 350, 12, 2, 70)'],
  {cwd:path.join(root,'pasta_weight_app_v2'),env:{...process.env,PASTA_DATA_DIR:path.join(work,'data')}});
const proc=spawn(python,['-m','streamlit','run','pasta_weight_app_v2/admin_app.py','--server.address','127.0.0.1','--server.port',port,'--server.headless','true','--browser.gatherUsageStats','false','--server.fileWatcherType','none'],{cwd:root,env:{...process.env,PASTA_DATA_DIR:path.join(work,'unused-public'),PASTA_RESEARCH_DATA_DIR:path.join(work,'unused-research'),
PASTA_ADMIN_DATA_DIR:path.join(work,'data'),PASTA_ADMIN_PASSWORD:adminPassword},stdio:['ignore',fs.openSync(path.join(work,'server.log'),'a'),fs.openSync(path.join(work,'server.log'),'a')]});
let browser;const results=[];
const pause=ms=>new Promise(r=>setTimeout(r,ms));
async function ready(p){await pause(450);await p.waitForFunction(()=>!document.querySelector('[data-stale="true"]'));if(await p.locator('[data-testid=stException]').count())throw Error(await p.locator('[data-testid=stException]').innerText());}
async function inspect(p,label){await ready(p);const d=await p.evaluate(()=>({width:innerWidth,scroll:document.documentElement.scrollWidth,main:document.querySelector('[data-testid=stMain]')?.scrollWidth}));if(d.scroll>d.width+1||d.main>d.width+1)throw Error(label+' overflow '+JSON.stringify(d));results.push(label);console.log('PASS '+label);await p.screenshot({path:path.join(work,label+'.png'),fullPage:true});}
async function click(p,name){await p.getByRole('button',{name,exact:true}).click();await ready(p);}
async function clickKey(p,key){await p.locator('.st-key-'+key+' button').click();await ready(p);}
async function nav(p,name){await p.locator('.st-key-main_nav [data-testid=stRadioOption]').filter({hasText:name}).click();await ready(p);}
async function select(p,name,value){const combo=p.getByRole('combobox',{name,exact:true});await combo.click();await combo.press('ArrowDown');await p.getByRole('option',{name:value,exact:true}).click();await ready(p);}
function sql(statement){execFileSync(python,['-c','import sqlite3,sys\nwith sqlite3.connect(sys.argv[1]) as c:c.executescript(sys.argv[2])',db,statement]);}
(async()=>{
for(let i=0;i<100;i++){try{if((await fetch('http://127.0.0.1:'+port+'/_stcore/health')).ok)break;}catch{}await pause(200);}
browser=await chromium.launch({executablePath:process.env.CHROMIUM_PATH||'/usr/bin/chromium',headless:true,args:['--no-sandbox']});
const p=await browser.newPage({viewport:{width:390,height:844},isMobile:true,hasTouch:true,colorScheme:'light'});
await p.goto('http://127.0.0.1:'+port);
await p.getByRole('textbox',{name:'管理用パスワード'}).fill(adminPassword);
await p.getByRole('button',{name:'ログイン',exact:true}).click();
await p.locator('.st-key-home_camera button').waitFor();await inspect(p,'01-home-light');
await p.getByText('その他の測り方',{exact:true}).click();
await click(p,'カメラで撮る');await inspect(p,'02-camera');
await click(p,'カメラが開かない場合は写真から選ぶ');
await p.locator('input[type=file]').setInputFiles({name:'broken.png',mimeType:'image/png',buffer:Buffer.from('broken')});await ready(p);await p.getByText('写真を読み込めませんでした。',{exact:false}).waitFor();await inspect(p,'03-upload-error');
await click(p,'写真を選び直す');await p.locator('input[type=file]').setInputFiles(path.join(root,'pasta_weight_app_v2/sample_images/demo_spread_12.png'));await ready(p);await inspect(p,'04-upload-preview');
await click(p,'この写真で解析する');await p.getByText(/^重量を計算できません。.*1本重量が未校正/).waitFor();await inspect(p,'05-calibration-rejection');
await nav(p,'設定');await select(p,'設定メニュー','開発・検証ツール');await click(p,'サンプルで試す');await inspect(p,'06-cg-preview');
await click(p,'この写真で解析する');await inspect(p,'07-weight-result');
await p.getByText('はかりで測った重さも記録する',{exact:true}).click();await p.getByRole('spinbutton',{name:'はかりで測った重さ（g）',exact:true}).fill('40');await p.getByRole('spinbutton',{name:'はかりで測った重さ（g）',exact:true}).press('Tab');await ready(p);
await click(p,'測定結果を保存する');await p.getByRole('button',{name:'この乾麺で食事を記録する',exact:true}).waitFor();if(!await p.getByRole('button',{name:'測定結果を保存する',exact:true}).isDisabled())throw Error('save not disabled');
await click(p,'この乾麺で食事を記録する');await p.getByRole('textbox',{name:'料理名',exact:true}).fill('テストのトマトパスタ');await p.getByText('食事の区分とメモ（任意）',{exact:true}).click();await p.getByRole('textbox',{name:'メモ',exact:true}).fill('CGによる授業用テスト');await p.getByRole('textbox',{name:'メモ',exact:true}).press('Tab');await ready(p);
await p.locator('input[type=file]').setInputFiles(path.join(root,'pasta_weight_app_v2/sample_images/demo_spread_12.png'));await ready(p);await inspect(p,'08-meal-editor-photo');
await nav(p,'ホーム');await clickKey(p,'home_meal');if(await p.getByRole('textbox',{name:'料理名',exact:true}).inputValue()!=='テストのトマトパスタ')throw Error('draft lost');await inspect(p,'09-draft-restored');
sql("CREATE TRIGGER reject_test BEFORE INSERT ON meal_entries BEGIN SELECT RAISE(ABORT,'simulated disk failure'); END;");
await click(p,'日記に保存する');await p.getByText('日記に保存できませんでした。下書きは残っています。',{exact:false}).waitFor();await inspect(p,'10-save-failure-retained');
sql('DROP TRIGGER reject_test;');await click(p,'日記に保存する');await p.getByRole('button',{name:'記録を編集する',exact:true}).waitFor();await inspect(p,'11-meal-detail');
await click(p,'記録を編集する');await p.getByRole('textbox',{name:'料理名',exact:true}).fill('編集後のパスタ');await p.getByRole('textbox',{name:'料理名',exact:true}).press('Tab');await click(p,'日記に保存する');await p.getByRole('heading',{name:'編集後のパスタ',exact:true}).waitFor();await inspect(p,'12-edited-detail');
await click(p,'栄養計算を追加・変更する');
await p.getByText('この記録の乾麺を今回の料理に使いました',{exact:true}).click();await ready(p);
await p.getByText('ソース・油・調味料を含め、使った材料をすべて入力しました',{exact:true}).click();await ready(p);
await click(p,'料理の計算結果を保存する');await inspect(p,'12b-cooking-calculation');
await p.getByRole('button',{name:'この料理を日記に記録する',exact:true}).first().click();await ready(p);await click(p,'日記に保存する');await inspect(p,'12c-linked-nutrition');
await click(p,'日記の一覧に戻る');await inspect(p,'13-photo-list');await p.getByRole('textbox',{name:'料理名で検索',exact:true}).fill('見つからない');await p.getByRole('textbox',{name:'料理名で検索',exact:true}).press('Tab');await ready(p);await p.getByText(/該当する記録は0件です/).waitFor();
await p.getByRole('textbox',{name:'料理名で検索',exact:true}).fill('');await p.getByRole('textbox',{name:'料理名で検索',exact:true}).press('Tab');await ready(p);
await p.getByText('カレンダー',{exact:true}).click();await ready(p);await inspect(p,'14-calendar');
await click(p,'この日に食事を記録する');await p.getByRole('textbox',{name:'料理名',exact:true}).fill('写真なしのパスタ');await p.getByRole('textbox',{name:'料理名',exact:true}).press('Tab');await click(p,'日記に保存する');await p.getByText('栄養：未計算',{exact:true}).waitFor();await inspect(p,'15-photo-free-unknown');
await click(p,'日記の一覧に戻る');await inspect(p,'16-same-day-calendar');
await p.getByRole('button',{name:'この食事を見る',exact:true}).first().click();await ready(p);await p.getByText('この記録を削除する',{exact:true}).click();await p.getByText('この食事記録を一覧から削除する',{exact:true}).click();await click(p,'日記から削除する');await p.getByText('日記から削除しました。',{exact:true}).waitFor();await inspect(p,'17-after-delete');
for(const width of [375,430,768,1440]){
  await p.setViewportSize({width,height:900});
  await inspect(p,'18-calendar-'+width);
  // 日付と記録の印がボタンの内側で省略されても、画面全体の幅は変わらない。
  const days=p.locator('.st-key-diary_calendar [class*="st-key-diary_day_"] button:visible');
  const labels=await days.locator('[data-testid="stMarkdownContainer"]').evaluateAll(nodes=>
    nodes.map(node=>({text:node.textContent,clipped:node.scrollWidth>node.clientWidth+1})));
  if(!labels.some(day=>day.text.includes('•'))||labels.some(day=>day.clipped)){
    throw Error('日付または食事の印を表示できません '+width+'px '+JSON.stringify(labels.filter(day=>day.clipped)));
  }
  await days.filter({hasText:'•'}).first().click();
  await ready(p);
  await p.locator('.st-key-diary_list').getByRole('button',{name:'この食事を見る'}).first().waitFor();
}
await nav(p,'設定');await select(p,'設定メニュー','表示・使い方');await select(p,'カラーテーマ','ダーク');await inspect(p,'19-settings-dark');await nav(p,'ホーム');await inspect(p,'20-home-dark');await nav(p,'記録');await inspect(p,'21-records-dark');
console.log(JSON.stringify({passed:results.length,results,artifacts:work},null,2));fs.writeFileSync(path.join(work,'results.json'),JSON.stringify({passed:results.length,results},null,2));
})().catch(e=>{console.error(e);process.exitCode=1;}).finally(async()=>{if(browser)await browser.close();proc.kill('SIGTERM');});
