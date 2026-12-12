// Run with Playwright and Chrome against an isolated VSS_DATA_DIR on the test ports.
const { chromium } = require('playwright')
const assert = require('node:assert/strict')
const fs = require('node:fs')
const path = require('node:path')
const http = require('node:http')
const { once } = require('node:events')
const root = path.resolve('benchmarks/corpus')
const base = path.join(root, 'base/base_00.mp4')
const clip = path.join(root, 'variants/b0_clip_6_15.mp4')
const speed = path.join(root, 'variants/b0_speed_125x_60fps.mp4')

async function run() {
  const browser = await chromium.launch({ channel: 'chrome', headless: true })
  let available = false
  const origin = http.createServer((req, res) => {
    if (!available || req.url !== '/excerpt.mp4') return res.writeHead(404).end()
    res.writeHead(200, { 'Content-Type': 'video/mp4', 'Content-Length': fs.statSync(clip).size })
    fs.createReadStream(clip).pipe(res)
  })
  origin.listen(0, '127.0.0.1')
  await once(origin, 'listening')
  const page = await browser.newPage({ viewport: { width: 1440, height: 900 } })
  const errors = []
  page.on('pageerror', (error) => errors.push(error.message))
  page.setDefaultTimeout(12000)
  const loc = (s) => page.locator(s)
  const button = (name) => page.getByRole('button', { name }).first()
  const capture = (name) =>
    process.env.SHOTS && page.screenshot({ path: path.join(process.env.SHOTS, name + '.png') })
  const complete = async () => {
    await loc('.inspector').waitFor({ timeout: 120000 })
    await loc('.inspector video').nth(1).waitFor()
  }
  const batchComplete = async () => {
    await loc('.job-summary').getByText('已完成', { exact: true }).waitFor({ timeout: 120000 })
    await loc('.result-row').first().waitFor()
  }
  const add = async (paths) => {
    const picker = page.waitForEvent('filechooser')
    await loc('.dropzone').first().click()
    await (await picker).setFiles(paths)
    await loc('.tgt-row').first().waitFor()
  }
  const play = async () => {
    await page.waitForFunction(
      () =>
        [...document.querySelectorAll('.inspector video')].filter((v) => v.readyState >= 2 && !v.seeking)
          .length === 2
    )
    const state = () =>
      loc('.inspector video').evaluateAll((els) => els.map((v) => [v.currentTime, v.playbackRate]))
    const before = await state()
    await loc('.play-btn').click()
    await page.waitForTimeout(1700)
    await loc('.play-btn').click()
    const after = await state()
    const seconds = after.map((v, i) => v[0] - before[i][0])
    const drift = Math.abs(seconds[1] - seconds[0] * after[1][1])
    assert(seconds.every((n) => n > 0.6))
    assert(drift < 0.22)
    console.log('Playback', { seconds, drift, targetRate: after[1][1] })
  }
  try {
    await page.goto('http://127.0.0.1:15173/', { waitUntil: 'networkidle' })
    for (const width of [320, 768, 1024, 1440]) {
      await page.setViewportSize({ width, height: 900 })
      await capture('home' + width)
      assert(
        await loc('.b-scroll').evaluate((e) => e.scrollWidth <= e.clientWidth + 1),
        'builder overflow ' + width
      )
    }
    await add([base, speed])
    await loc('.adv-toggle').click()
    await page.getByLabel('文本相對權重').fill('0')
    assert(await button(/開始比對/).isDisabled())
    await page.getByLabel('文本相對權重').fill('0.25')
    await loc('.b-params input[type=range]').fill('75')
    await button(/開始比對/).click()
    await complete()
    assert.match(await loc('.job-summary').innerText(), /75%/)
    await play()
    assert(
      Math.abs(
        (await loc('.inspector video')
          .nth(1)
          .evaluate((v) => v.playbackRate)) - 0.8
      ) < 0.01
    )
    await button('詳細資訊').click()
    await loc('.detail').first().waitFor()
    await button('比對證據').click()
    await loc('.sync-btn').click()
    await loc('.scrub').first().fill('5')
    await page.waitForFunction(() => Math.abs(document.querySelector('video').currentTime - 5) < 0.2)
    await loc('.sync-btn').click()
    await loc('.seg-tab').nth(1).click()
    await loc('.seg-tr').first().click()
    await loc('.seg-tab').nth(2).click()
    await loc('.seg-tab').nth(3).click()
    await loc('.transcript').waitFor()
    assert((await loc('.tr-block').allInnerTexts()).every((t) => t.length > 15))
    await loc('.seg-tab').first().click()
    await loc('[title*="劇院模式"]').click()
    await loc('.theater video').nth(1).waitFor()
    await page.waitForFunction(
      () => [...document.querySelectorAll('.theater video')].filter((v) => v.readyState >= 2).length === 2
    )
    await page.keyboard.press('Space')
    await page.waitForFunction(() => [...document.querySelectorAll('.theater video')].every((v) => !v.paused))
    await page.keyboard.press('Space')
    await loc('.theater').waitFor()
    await capture('theater')
    await page.keyboard.press('Escape')
    await loc('.theater').waitFor({ state: 'hidden' })
    await loc('.insp-footer input').fill('時間軸已核對')
    await loc('.rv-confirm').click()
    await loc('.rv-confirm.current').waitFor()
    const download = page.waitForEvent('download')
    await page.getByText('CSV', { exact: true }).first().click()
    assert(fs.readFileSync(await (await download).path(), 'utf8').includes('時間軸已核對'))
    await page.reload()
    await complete()
    assert.equal(await loc('.insp-footer input').inputValue(), '時間軸已核對')
    await button('任務紀錄').click()
    await loc('.tools input').fill('base_00')
    await loc('.row')
      .filter({ hasText: /1 \/ 1/ })
      .first()
      .getByRole('button', { name: '開啟' })
      .click()
    await complete()
    for (const width of [1440, 1024, 768, 320]) {
      await page.setViewportSize({ width, height: 900 })
      await capture('pair' + width)
      assert(
        await loc('.insp-body').evaluate((e) => e.scrollWidth <= e.clientWidth + 1),
        'inspector overflow ' + width
      )
    }
    await page.setViewportSize({ width: 1440, height: 900 })
    await button('媒體庫').click()
    await loc('.preview:enabled').first().click()
    await loc('dialog video').waitFor()
    await page.keyboard.press('Escape')
    await page.getByRole('searchbox').fill('not-a-real-title')
    await page.getByText('沒有符合條件的影片').waitFor()
    await button('清除篩選').click()
    for (const title of ['base_00', 'b0_speed_125x_60fps']) {
      await page.getByLabel('選取 ' + title, { exact: true }).check()
    }
    await button('批次比對').click()
    await button('貼上網址').click()
    await loc('.form-row textarea').fill('http://127.0.0.1:' + origin.address().port + '/excerpt.mp4')
    await loc('dialog .btn-primary').click()
    await loc('.tgt-row').nth(2).waitFor()
    await button(/開始比對/).click()
    await loc('.failed-panel').waitFor({ timeout: 60000 })
    await loc('.job-summary').getByText(/部分/).waitFor()
    await capture('partial')
    available = true
    await button(/重試失敗/).click()
    await batchComplete()
    assert.equal(await loc('.result-row').count(), 3)
    await loc('.result-row').filter({ hasText: 'excerpt' }).first().click()
    await complete()
    await page.goBack()
    await batchComplete()
    await page.goForward()
    await complete()
    await page.waitForFunction(() => document.querySelector('video')?.readyState >= 2)
    const lane = await loc('.lane-ref').boundingBox()
    await page.mouse.move(lane.x + lane.width * 0.2, lane.y + 8)
    await page.mouse.down()
    await page.mouse.move(lane.x + lane.width * 0.4, lane.y + 8, { steps: 10 })
    await page.mouse.up()
    await page.waitForFunction(() => {
      const video = document.querySelector('video')
      return !video.seeking && Math.abs(video.currentTime / video.duration - 0.4) < 0.01
    })
    await loc('.seg-tr').first().click()
    await play()
    console.log('Batch, HTTP failure, retry, media selection, review, CSV, history OK')
    await button('建立比對任務').click()
    await button('本機路徑').click()
    await loc('dialog .form-row input.input').fill(path.join(root, 'base'))
    await loc('dialog .btn-primary').click()
    await loc('.tgt-row').nth(7).waitFor()
    await button(/開始比對/).click()
    await button(/停止任務/).click()
    await button(/繼續任務/).waitFor()
    for (let i = 0; i < 20 && (await button(/繼續任務/).isVisible()); i++) {
      await page.waitForTimeout(600)
      await button(/繼續任務/).click()
      await page.waitForTimeout(200)
    }
    await batchComplete()
    assert.match(await loc('.job-summary').innerText(), /28 \/ 28/)
    await loc('.results-scroll').evaluate((el) => {
      el.scrollTop = el.scrollHeight
    })
    await loc('.result-row').last().click()
    await loc('.inspector').waitFor()
    await button('返回結果列表').click()
    await loc('.result-row.selected').waitFor()
    await capture('batch')
    console.log('Directory import, cancellation and resume, 28/28 OK')
    for (const [theme, id] of [
      ['深色', 'dark'],
      ['淺色', 'light'],
    ]) {
      await page.getByRole('button', { name: theme, exact: true }).click()
      await capture('results-' + id)
      for (const [name, file] of [
        ['任務紀錄', 'history'],
        ['媒體庫', 'library'],
        ['來源與設定', 'settings'],
        ['建立比對任務', 'new'],
      ]) {
        await loc('nav').getByRole('button', { name, exact: true }).click()
        await loc('.page, .builder').first().waitFor()
        await page.mouse.move(0, 0)
        if (file === 'library') await loc('article .preview').first().waitFor()
        if (file === 'history') await loc('.row').first().waitFor()
        if (file === 'settings') await loc('input[type=range]').first().waitFor()
        if (process.env.SHOTS) await page.waitForTimeout(350)
        await capture(file + '-' + id)
        assert(
          await loc('.page, .builder')
            .first()
            .evaluate((el) => el.scrollWidth <= el.clientWidth + 1)
        )
      }
      await loc('nav').getByRole('button', { name: '比對工作台', exact: true }).click()
      await batchComplete()
    }
    assert.deepEqual(errors, [])
  } catch (e) {
    await capture('failure')
    console.error((await loc('body').innerText()).slice(0, 470))
    throw e
  } finally {
    origin.close()
    await browser.close()
  }
}

run().catch((e) => {
  console.error(e)
  process.exitCode = 1
})
