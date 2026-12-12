/* Chromium emulation with synthetic photos and isolated data. */
const assert = require('node:assert/strict');
const {spawn} = require('node:child_process');
const fs = require('node:fs');
const os = require('node:os');
const path = require('node:path');
const {chromium, devices} = require('playwright');

const root = path.resolve(__dirname, '..');
const isolated = fs.mkdtempSync(path.join(os.tmpdir(), 'pasta-final-ui-'));
const port = process.env.PASTA_UI_PORT || '8530';
const host = process.env.PASTA_UI_HOST || '127.0.0.1';
const url = 'http://' + host + ':' + port;
const photo = path.join(root, 'pasta_weight_app_v2/sample_images/demo_spread_12.png');
const python = process.env.PASTA_PYTHON || path.join(root, '.venv/bin/python');
const server = spawn(python, ['-m', 'streamlit', 'run', 'pasta_weight_app_v2/app.py',
  '--server.address', host, '--server.port', port,
  '--server.headless', 'true', '--browser.gatherUsageStats', 'false', '--server.fileWatcherType','none'], {
  cwd: root, env: {...process.env, PASTA_DATA_DIR: isolated},
  stdio: ['ignore', fs.openSync(path.join(isolated, 'server.log'), 'a'), 'inherit'],
});

const exact = text => ({name: text, exact: true});
const nav = (page, label) => page.locator('.st-key-main_nav label').filter({hasText: label}).click();
const photoFrame = page => page.frameLocator('iframe[title$=".pasta_browser_control"]').last();

async function waitForApp() {
  for (let attempt = 0; attempt < 100; attempt++) {
    try {
      if ((await fetch(url + '/_stcore/health')).ok) return;
    } catch {}
    await new Promise(resolve => setTimeout(resolve, 100));
  }
  throw new Error('Streamlit did not start');
}

async function validatePhotoPaths(page, label) {
  await page.goto(url);
  if (host !== '127.0.0.1') assert.equal(await page.evaluate(() => isSecureContext), false);
  await page.getByRole('button', exact('パスタの重さを測る')).click();
  await page.getByRole('heading', exact('パスタは真上から撮る')).waitFor();
  if (label === 'iPhone-sized') {
    await photoFrame(page).getByRole('button', {name: '写真を撮る'}).waitFor();
    await page.screenshot({path:path.join(isolated, 'phone-capture.png'), fullPage:true});
  }
  assert.equal(await photoFrame(page).locator('#photo').getAttribute('capture'), 'environment');
  await photoFrame(page).getByRole('button', {name: '写真を撮る'}).waitFor();
  const chooserReady = page.waitForEvent('filechooser');
  await photoFrame(page).getByRole('button', {name: '写真を撮る'}).click();
  const chooser = await chooserReady;
  await chooser.setFiles(photo);
  await page.getByText(/暫定補正として20 gを加え/).waitFor();
  const estimate = await page.getByRole('spinbutton', exact('栄養計算に使う重さ（g）')).inputValue();
  assert.ok(Number(estimate) > 20);
  await page.getByRole('button', exact('別の写真で測る')).click();
  const uploadReady = page.waitForEvent('filechooser');
  await photoFrame(page).getByRole('button', exact('写真をアップロード')).click();
  await (await uploadReady).setFiles(photo);
  await page.getByText(/暫定補正として20 gを加え/).waitFor();
  assert.equal(await page.getByRole('spinbutton', exact('栄養計算に使う重さ（g）')).inputValue(), estimate);

  await nav(page, '記録');
  await page.locator('.st-key-records_diary').waitFor();
  await nav(page, 'ホーム');
  await page.locator('.st-key-home_meal').getByRole('button', exact('食事を記録する')).click();
  await photoFrame(page).getByRole('button', {name: '写真を撮る'}).waitFor();
  const mealChooser = page.waitForEvent('filechooser');
  await photoFrame(page).getByRole('button', {name: '写真を撮る'}).click();
  await (await mealChooser).setFiles(photo);
  await page.getByText(/写真の色から見ると、.+に近そうです/).waitFor();
  await page.getByText('カメラや写真の選択画面が開かないとき', {exact:true}).click();
  await page.locator('[data-testid="stFileUploader"] input').setInputFiles({
    name: 'invalid.png', mimeType: 'image/png', buffer: Buffer.from('invalid'),
  });
  await page.getByText(/写真を読み込めませんでした/).waitFor();
  await page.locator('[data-testid="stFileUploader"] input').setInputFiles(photo);
  await page.getByText(/写真の色から見ると、.+に近そうです/).waitFor();

  assert.equal(await page.locator('[data-testid=stException]').count(), 0);
  for (const menu of ['#MainMenu', '[data-testid="stToolbar"]', '[data-testid="stMainMenuPopover"]']) {
    assert.ok(!await page.locator(menu).first().isVisible(), 'visible Streamlit menu: ' + menu);
  }
  assert.ok(await page.evaluate(() => document.documentElement.scrollWidth <= innerWidth + 1));
  console.log('PASS camera, upload, replacement, guide and automatic results: ' + label);
}

async function validateThemes(page, browser) {
  await nav(page, '設定');
  const theme = page.getByRole('combobox', exact('カラーテーマ'));
  const options = {
    ライト:'#F7F6EF', ダーク:'#191D23', セージグリーン:'#E3EBDF', オーシャンブルー:'#E1EFFB',
    ラベンダー:'#EEE5FA', ピーチピンク:'#FBE5E3', レモンイエロー:'#FFF1C8', トマトレッド:'#F6DFD8',
    カラフル:'#F1E9FC',
  };
  for (const [name, background] of Object.entries(options)) {
    await theme.click();
    await page.getByRole('option', exact(name)).click();
    await page.waitForFunction(expected => getComputedStyle(document.documentElement)
      .getPropertyValue('--pl-bg').trim().toLowerCase() === expected.toLowerCase(), background);
    const ratios = await page.evaluate(() => {
      const css = getComputedStyle(document.documentElement);
      const light = (key) => {
        const hex = css.getPropertyValue('--pl-' + key).trim().slice(1);
        return [0,2,4].map((i) => parseInt(hex.slice(i,i+2),16)/255)
          .map((v) => v <= 0.04045 ? v/12.92 : ((v+0.055)/1.055)**2.4)
          .reduce((sum,v,i) => sum+[0.2126,0.7152,0.0722][i]*v,0);
      };
      const contrast = (a,b) => (Math.max(a,b)+0.05)/(Math.min(a,b)+0.05);
      return [contrast(light('bg'),light('text')), contrast(light('card'),light('text')),
              contrast(light('orange'),light('on-accent'))];
    });
    assert.ok(ratios.every(ratio => ratio >= 4.5), name + ' contrast ' + ratios.join(','));
  }
  await page.locator('.pl-theme-colorful').waitFor();
  await page.waitForFunction(() => localStorage.getItem('pasta-lens.appearance.v1') === 'カラフル');
  await page.reload();
  await page.locator('.pl-theme-colorful').waitFor();
  const other = await browser.newPage();
  try {
    await other.goto(url);
    await other.locator('.pl-theme-auto').waitFor();
  } finally {
    await other.context().close();
  }
  console.log('PASS nine themes, contrast, reload persistence and browser isolation');
}

(async () => {
  let browser;
  try {
    await waitForApp();
    browser = await chromium.launch({executablePath: process.env.CHROMIUM_PATH || '/usr/bin/chromium',
      args: ['--no-sandbox']});
    for (const [label, device] of [['iPhone-sized', devices['iPhone 13']],
      ['Android-sized', devices['Pixel 7']], ['desktop', {viewport:{width:1440,height:900}}]]) {
      const page = await browser.newPage(device);
      try {
        await validatePhotoPaths(page, label);
        if (label === 'iPhone-sized') await validateThemes(page, browser);
      } finally {
        await page.context().close();
      }
    }
  } finally {
    if (browser) await browser.close();
    server.kill('SIGTERM');
    console.log('Screenshots and server log: ' + isolated);
  }
})().catch(error => { console.error(error); process.exitCode = 1; });
