<script setup lang="ts">
import { onMounted, ref } from 'vue'
import { CheckCircle2, Cpu, KeyRound, ShieldCheck, Trash2 } from 'lucide-vue-next'
import { useTelemetry } from '@/composables/useTelemetry'
import { useWorkspace } from '@/composables/useWorkspace'
import { useTheme } from '@/composables/useTheme'
import { api } from '@/services/api'
import type { AppSettings, SiteAuthStatus } from '@/types/api'

const ws = useWorkspace()
const { telemetry, refreshTelemetry } = useTelemetry()
const { themeMode, setTheme } = useTheme()

const sources = ref<SiteAuthStatus[]>([])
const settings = ref<AppSettings | null>(null)
const authModalSite = ref<string | null>(null)
const authType = ref<'cookies_txt' | 'browser'>('browser')
const browserName = ref('firefox')
const cookieText = ref('')
const authFeedback = ref<string | null>(null)
const testUrl = ref('')
const testResult = ref<string | null>(null)
const msg = ref<string | null>(null)

async function loadAll() {
  const [srcs, st] = await Promise.all([api.getSourcesStatus(), api.getSettings()])
  sources.value = srcs
  settings.value = st
}

onMounted(loadAll)

async function saveSettings() {
  if (!settings.value) return
  try {
    settings.value = await api.patchSettings(settings.value)
    ws.applyConfig({ ...settings.value })
  } catch {
    msg.value = '無法儲存設定'
    return
  }
  msg.value = '設定已儲存'
  setTimeout(() => (msg.value = null), 2000)
}

async function clearCache() {
  const r = await api.clearCache()
  msg.value = `已清除 ${r.removed_files} 個特徵快取檔`
  await refreshTelemetry()
}

async function unloadModels() {
  await api.unloadModels()
  msg.value = '已釋放 GPU 模型顯存'
  await refreshTelemetry()
}

async function submitSiteAuth() {
  if (!authModalSite.value) return
  authFeedback.value = null
  try {
    const res = await api.saveSiteAuth(authModalSite.value, {
      auth_type: authType.value,
      browser_name: authType.value === 'browser' ? browserName.value : undefined,
      secret_value: authType.value === 'cookies_txt' ? cookieText.value : undefined,
    })
    authFeedback.value = res.warning || '授權設定已透過 Windows DPAPI 加密儲存'
    cookieText.value = ''
    await loadAll()
  } catch (e: any) {
    authFeedback.value = e?.response?.data?.detail || '儲存失敗'
  }
}

async function removeSiteAuth(site: string) {
  await api.deleteSiteAuth(site)
  await loadAll()
}

async function runSiteTest(site: string) {
  if (!testUrl.value.trim()) return
  testResult.value = '測試中...'
  const r = await api.testSiteSource(site, testUrl.value.trim())
  testResult.value = r.ok ? `連線成功：${(r.metadata as any)?.title || 'OK'}` : `失敗：${r.error}`
}

function statusPillClass(st: string) {
  if (st === 'cookie_free_ready' || st === 'valid') return 'pill-success'
  if (st === 'expiring_soon') return 'pill-warning'
  if (st === 'expired' || st === 'auth_failed') return 'pill-danger'
  return 'pill-neutral'
}

function statusLabel(st: string) {
  const m: Record<string, string> = {
    cookie_free_ready: '免登入就緒',
    valid: '工作階段有效',
    expiring_soon: '即將過期',
    expired: '已過期',
    auth_failed: '授權失效',
    not_configured: '未設定',
  }
  return m[st] || st
}
</script>

<template>
  <div class="view-page">
    <header class="view-header">
      <div>
        <h2>來源授權與系統設定</h2>
        <p>各影音平台採獨立免 Cookie 優先策略；敏感憑證使用 Windows DPAPI 本機加密保存。</p>
      </div>
      <span v-if="msg" class="pill pill-success"><CheckCircle2 :size="12" /> {{ msg }}</span>
    </header>

    <div class="settings-grid">
      <!-- Site Data Sources -->
      <section class="panel">
        <div class="panel-title"><ShieldCheck :size="15" /> 網站資料來源與工作階段</div>
        <div class="source-list">
          <div v-for="s in sources" :key="s.site" class="source-card">
            <div class="src-top">
              <strong>{{ s.site.toUpperCase() }}</strong>
              <span class="pill" :class="statusPillClass(s.status)">
                {{ statusLabel(s.status) }}
                <template v-if="s.days_remaining != null"> ({{ s.days_remaining }} 天)</template>
              </span>
            </div>
            <p class="src-notes">{{ s.notes }}</p>
            <div v-if="s.last_error" class="src-err">{{ s.last_error }}</div>
            <div v-if="s.site !== 'local'" class="src-actions">
              <button class="btn btn-sm" @click="authModalSite = s.site; authFeedback = null">
                <KeyRound :size="12" /> {{ s.configured ? '更新授權備援' : '設定授權備援' }}
              </button>
              <button v-if="s.configured" class="btn btn-ghost btn-sm" @click="removeSiteAuth(s.site)">
                <Trash2 :size="12" /> 清除
              </button>
            </div>
          </div>
        </div>

        <!-- Inline Auth Config Drawer -->
        <div v-if="authModalSite" class="auth-drawer">
          <div class="auth-head">
            <strong>設定 {{ authModalSite.toUpperCase() }} 授權備援（DPAPI 加密）</strong>
            <button class="btn btn-ghost btn-sm" @click="authModalSite = null">關閉</button>
          </div>
          <div class="auth-row">
            <label><input v-model="authType" type="radio" value="browser" /> 沿用本機瀏覽器登入狀態</label>
            <label><input v-model="authType" type="radio" value="cookies_txt" /> 匯入 cookies.txt（加密保存後立即刪除明文）</label>
          </div>
          <div v-if="authType === 'browser'" class="auth-field">
            <select v-model="browserName" class="select">
              <option value="firefox">Firefox（建議：Windows 上支援穩定解密）</option>
              <option value="edge">Microsoft Edge</option>
              <option value="chrome">Google Chrome</option>
            </select>
          </div>
          <div v-else class="auth-field">
            <textarea v-model="cookieText" class="textarea" rows="3" placeholder="貼上 Netscape cookies.txt 內容..." />
          </div>
          <div class="auth-actions">
            <button class="btn btn-primary btn-sm" @click="submitSiteAuth">加密儲存</button>
            <span v-if="authFeedback" class="feedback-txt">{{ authFeedback }}</span>
          </div>
        </div>

        <!-- Quick URL Probe Tester -->
        <div class="probe-tester">
          <input v-model="testUrl" class="input" placeholder="測試公開網址解析（例如 YouTube / Bilibili URL）..." />
          <button class="btn btn-sm" @click="runSiteTest('youtube')">測試解析</button>
        </div>
        <div v-if="testResult" class="feedback-txt">{{ testResult }}</div>
      </section>

      <!-- Engine, Theme & Hardware -->
      <section class="panel">
        <div class="panel-title"><Cpu :size="15" /> 外觀、引擎與硬體資源</div>

        <div class="form-row">
          <label>介面主題</label>
          <div class="theme-btns">
            <button class="btn btn-sm" :class="{ 'btn-primary': themeMode === 'dark' }" @click="setTheme('dark')">深色</button>
            <button class="btn btn-sm" :class="{ 'btn-primary': themeMode === 'light' }" @click="setTheme('light')">淺色</button>
            <button class="btn btn-sm" :class="{ 'btn-primary': themeMode === 'system' }" @click="setTheme('system')">跟隨系統</button>
          </div>
        </div>

        <template v-if="settings">
          <div class="form-row">
            <label>預設網站下載解析度</label>
            <select v-model="settings.resolution" class="select" @change="saveSettings">
              <option value="360p">360p</option>
              <option value="480p">480p (建議)</option>
              <option value="720p">720p</option>
              <option value="1080p">1080p</option>
            </select>
          </div>
          <label class="form-row">預設判定門檻 {{ settings.match_threshold }}%
            <input type="range" min="40" max="90" step="5" v-model.number="settings.match_threshold" @change="saveSettings" />
          </label>
          <label class="form-row">無字幕時的語音辨識
            <select class="select" v-model="settings.whisper_model" @change="saveSettings">
              <option value="small">Whisper small</option>
              <option value="medium">Whisper medium</option>
            </select>
          </label>
        </template>

        <div v-if="telemetry" class="hw-box">
          <div class="hw-row"><span>GPU</span><span class="mono">{{ telemetry.gpu_name || 'CPU 模式' }}</span></div>
          <div class="hw-row"><span>VRAM 使用</span><span class="mono">{{ telemetry.vram_allocated_mb }} / {{ telemetry.vram_total_mb }} MB</span></div>
          <div class="hw-row"><span>後端 RAM</span><span class="mono">{{ telemetry.ram_process_mb }} MB</span></div>
          <div class="hw-row"><span>已載入模型</span><span class="mono">{{ telemetry.loaded_models.join(', ') || '閒置' }}</span></div>
          <div class="hw-row"><span>特徵快取空間</span><span class="mono">{{ telemetry.cache_size_mb }} MB</span></div>
        </div>

        <div class="hw-actions">
          <button class="btn btn-sm" @click="unloadModels">釋放模型顯存</button>
          <button class="btn btn-danger btn-sm" @click="clearCache">清除特徵快取</button>
        </div>
      </section>
    </div>
  </div>
</template>

<style scoped>
.view-page {
  height: 100%;
  display: flex;
  flex-direction: column;
  padding: 16px 20px;
  gap: 14px;
  overflow-y: auto;
}

.view-header {
  display: flex;
  justify-content: space-between;
  align-items: flex-start;
}

.view-header h2 {
  margin: 0;
  font-size: 16px;
}

.view-header p {
  margin: 2px 0 0;
  font-size: 12.5px;
  color: var(--text-muted);
}

.settings-grid {
  display: grid;
  grid-template-columns: 1.2fr 1fr;
  gap: 16px;
  align-items: start;
}

.panel {
  background: var(--bg-surface);
  border: 1px solid var(--border-subtle);
  border-radius: var(--radius-md);
  padding: 14px 16px;
  display: flex;
  flex-direction: column;
  gap: 12px;
}

.panel-title {
  display: flex;
  align-items: center;
  gap: 6px;
  font-weight: 600;
  font-size: 13.5px;
}

.source-list {
  display: flex;
  flex-direction: column;
  gap: 10px;
}

.source-card {
  background: var(--bg-elevated);
  border: 1px solid var(--border-subtle);
  border-radius: var(--radius-sm);
  padding: 10px 12px;
  display: flex;
  flex-direction: column;
  gap: 6px;
}

.src-top {
  display: flex;
  justify-content: space-between;
  align-items: center;
}

.src-notes {
  margin: 0;
  font-size: 12px;
  color: var(--text-secondary);
}

.src-err {
  font-size: 11.5px;
  color: var(--status-danger);
}

.src-actions {
  display: flex;
  gap: 6px;
}

.auth-drawer {
  background: var(--bg-app);
  border: 1px solid var(--border-strong);
  border-radius: var(--radius-sm);
  padding: 12px;
  display: flex;
  flex-direction: column;
  gap: 8px;
}

.auth-head {
  display: flex;
  justify-content: space-between;
  align-items: center;
}

.auth-row {
  display: flex;
  flex-direction: column;
  gap: 4px;
  font-size: 12.5px;
}

.auth-actions,
.probe-tester {
  display: flex;
  align-items: center;
  gap: 8px;
}

.feedback-txt {
  font-size: 12px;
  color: var(--accent);
}

.form-row {
  display: flex;
  flex-direction: column;
  gap: 5px;
}

.form-row label {
  font-size: 12px;
  color: var(--text-secondary);
}

.theme-btns,
.hw-actions {
  display: flex;
  gap: 8px;
}

.hw-box {
  background: var(--bg-elevated);
  border: 1px solid var(--border-subtle);
  border-radius: var(--radius-sm);
  padding: 10px 12px;
  display: flex;
  flex-direction: column;
  gap: 6px;
  font-size: 12px;
}

.hw-row {
  display: flex;
  justify-content: space-between;
}
@media(max-width: 960px) {
  .settings-grid { grid-template-columns: minmax(0,1fr); }
  .hw-row, .view-header, .form-row, .probe-tester { flex-wrap:wrap; }
  .panel { min-width:0; }
  .hw-row span { overflow-wrap:anywhere; }
}
</style>
